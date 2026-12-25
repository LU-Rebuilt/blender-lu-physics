# Import HKX — read a Havok packfile or tagged file and create Blender objects
# representing the collision shapes.
#
# Shape mapping:
#   BoxShape         -> Cube mesh scaled to halfExtents
#   SphereShape      -> UV Sphere of the shape's radius
#   CapsuleShape     -> Cylinder turned and moved to its end points
#   CylinderShape    -> Cylinder turned and moved to its end points
#   ConvexVertices   -> Mesh from decoded FourTransposedPoints
#   SimpleMeshShape  -> Mesh from vertices + triangles
#   ListShape        -> Empty parent with child shapes
#   MoppBvTreeShape  -> Empty parent (transparent wrapper)
#   TransformShape   -> Empty with transform, child underneath
#   ConvexTranslate  -> Empty with translation offset
#   ConvexTransform  -> Empty with full transform
#
# Each object also keeps the shape it was made from (hkx/stored.py), so the
# exporter can write back what Blender cannot show.

from __future__ import annotations

import bpy
import bmesh
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector

from ..hkx import read_hkx
from ..hkx.stored import pack
from ..hkx.types import ShapeInfo, ShapeType, RigidBodyInfo, PhysicsSystemInfo, MotionType, Transform
from .placement import FROM_GAME, flat, own_local, mesh_digest


def _hk_transform_to_matrix(t: Transform) -> Matrix:
    """Convert a Havok hkTransform (column-major 3x3 + translation) to a Blender Matrix."""
    return Matrix((
        (t.col0.x, t.col1.x, t.col2.x, t.translation.x),
        (t.col0.y, t.col1.y, t.col2.y, t.translation.y),
        (t.col0.z, t.col1.z, t.col2.z, t.translation.z),
        (0, 0, 0, 1),
    ))


def _decode_convex_vertices(shape: ShapeInfo) -> tuple[list[tuple], list[tuple]]:
    """Decode FourTransposedPoints into (vertices, faces) for a convex hull."""
    verts = []
    for ftp in shape.rotated_vertices:
        xs = (ftp.xs.x, ftp.xs.y, ftp.xs.z, ftp.xs.w)
        ys = (ftp.ys.x, ftp.ys.y, ftp.ys.z, ftp.ys.w)
        zs = (ftp.zs.x, ftp.zs.y, ftp.zs.z, ftp.zs.w)
        for i in range(4):
            if len(verts) < shape.num_vertices:
                verts.append((xs[i], ys[i], zs[i]))

    # Build convex hull faces via bmesh
    if len(verts) < 4:
        return verts, []

    bm = bmesh.new()
    for v in verts:
        bm.verts.new(v)
    bm.verts.index_update()

    try:
        bmesh.ops.convex_hull(bm, input=bm.verts)
    except Exception:
        bm.free()
        return verts, []

    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces


def _axis_matrix(shape: ShapeInfo) -> tuple[Matrix, float]:
    """Where a capsule or cylinder stands: local Z runs from vertexA to
    vertexB, the origin is halfway. Also returns the distance between them."""
    a, b = Vector(shape.vertex_a.xyz()), Vector(shape.vertex_b.xyz())
    axis = b - a
    rot = Vector((0, 0, 1)).rotation_difference(axis).to_matrix().to_4x4() if axis.length > 1e-6 else Matrix()
    return Matrix.Translation((a + b) / 2) @ rot, axis.length


def _bmesh_data(name: str, build) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    build(bm)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _cylinder_data(name: str, radius: float, depth: float) -> bpy.types.Mesh:
    return _bmesh_data(name, lambda bm: bmesh.ops.create_cone(
        bm, cap_ends=True, segments=32, radius1=radius, radius2=radius, depth=depth))


def _create_shape_object(shape: ShapeInfo, collection: bpy.types.Collection,
                         parent: bpy.types.Object | None = None,
                         name_prefix: str = "", order: int = 0,
                         child_filter: int = 0) -> bpy.types.Object:
    """Recursively create Blender objects for a shape hierarchy."""
    if shape.type == ShapeType.Triangle:  # read as a one-triangle mesh, and written as one
        shape.type, shape.class_name = ShapeType.SimpleContainer, "hkpSimpleMeshShape"
    name = name_prefix or shape.class_name or f"Shape_{shape.type.name}"
    place = Matrix()  # where the object stands in the frame of the shape above
    data = None
    display = "PLAIN_AXES"
    radius = shape.radius

    if shape.type == ShapeType.Box:
        h = shape.half_extents
        data = _bmesh_data(name, lambda bm: bmesh.ops.create_cube(bm, size=1))
        place = Matrix.Diagonal((max(h.x, 0.001) * 2, max(h.y, 0.001) * 2, max(h.z, 0.001) * 2, 1))
        kind = "BOX"

    elif shape.type == ShapeType.Sphere:
        data = _bmesh_data(name, lambda bm: bmesh.ops.create_uvsphere(
            bm, u_segments=32, v_segments=16, radius=max(shape.radius, 0.01)))
        kind = "SPHERE"

    elif shape.type in (ShapeType.Capsule, ShapeType.Cylinder):
        kind = "CAPSULE" if shape.type == ShapeType.Capsule else "CYLINDER"
        place, length = _axis_matrix(shape)
        drawn = shape.radius if kind == "CAPSULE" else shape.cyl_radius
        data = _cylinder_data(name, max(drawn, 0.01), max(length, 0.01))

    elif shape.type == ShapeType.ConvexVertices:
        verts, faces = _decode_convex_vertices(shape)
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, [], faces)
        data.update()
        kind = "CONVEX"

    elif shape.type in (ShapeType.SimpleContainer, ShapeType.ExtendedMesh):
        if shape.plane_equations:
            data = bpy.data.meshes.new(name)
            data.from_pydata([v.xyz() for v in shape.plane_equations], [],
                             [(t.a, t.b, t.c) for t in shape.triangles])
            data.update()
        kind = "MESH"
        radius = shape.mesh_radius

    elif shape.type in (ShapeType.List, ShapeType.Mopp):
        kind = "LIST" if shape.type == ShapeType.List else "MOPP"

    elif shape.type in (ShapeType.Transform, ShapeType.ConvexTransform):
        display = "ARROWS"
        place = _hk_transform_to_matrix(shape.child_transform)
        kind = "LIST"

    elif shape.type == ShapeType.ConvexTranslate:
        display = "ARROWS"
        place = Matrix.Translation(shape.translation.xyz())
        kind = "LIST"

    else:  # no shape, or one the add-on does not know: keeps its body in the scene
        kind = "NONE"

    obj = bpy.data.objects.new(name, data)
    if data is None:
        obj.empty_display_type = display
    collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    obj.matrix_basis = place

    hkx = obj.hkx
    hkx.shape_type = kind
    hkx.radius = radius
    hkx.order = order
    hkx.source = pack({
        "shape": shape, "kind": kind, "radius": hkx.radius, "children": len(shape.children),
        "filter": child_filter, "place": flat(place), "local": flat(own_local(obj)),
        "mesh": mesh_digest(obj), "upright": True})

    # Recurse into children
    filters = shape.child_collision_filter_infos
    for i, child_shape in enumerate(shape.children):
        _create_shape_object(child_shape, collection, parent=obj, name_prefix=f"{name}_child{i}", order=i,
                             child_filter=filters[i] if i < len(filters) else 0)
    return obj


def _import_rigid_body(rb: RigidBodyInfo, collection: bpy.types.Collection, order: int,
                       system: PhysicsSystemInfo, system_index: int) -> bpy.types.Object:
    """Create Blender objects for a rigid body and its shape hierarchy."""
    root = _create_shape_object(rb.shape, collection, name_prefix=rb.name or "RigidBody", order=order)

    # Tag root as rigid body and set properties
    hkx = root.hkx
    hkx.is_rigid_body_root = True
    hkx.rb_name = rb.name
    hkx.friction = rb.material.friction
    hkx.restitution = rb.material.restitution
    f = rb.collision_filter_info
    hkx.collision_filter = f - (1 << 32) if f > 0x7FFFFFFF else f  # the property is a signed int
    hkx.motion_type = MOTION_TYPE_IDS[rb.motion.type]
    hkx.mass = rb.mass

    # Apply rigid body transform, and stand the game's up axis upright. The
    # objects below stay in the game's axes, turned by this one.
    root.matrix_basis = FROM_GAME @ _hk_transform_to_matrix(rb.motion.motion_state.transform) @ root.matrix_basis
    hkx.body_source = pack({
        "body": rb, "mass": hkx.mass, "world": flat(own_local(root)),
        "system": {"index": system_index, "name": system.name, "user_data": system.user_data,
                   "active": system.active}})
    return root


MOTION_TYPE_IDS = {
    MotionType.Invalid: "INVALID", MotionType.Dynamic: "DYNAMIC", MotionType.SphereInertia: "SPHERE_INERTIA",
    MotionType.BoxInertia: "BOX_INERTIA", MotionType.Keyframed: "KEYFRAMED", MotionType.Fixed: "FIXED",
    MotionType.ThinBoxInertia: "THIN_BOX_INERTIA", MotionType.Character: "CHARACTER",
}


class HKX_OT_Import(bpy.types.Operator, ImportHelper):
    """Import a Havok HKX collision file"""
    bl_idname = "import_scene.hkx"
    bl_label = "Import HKX"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".hkx"
    filter_glob: StringProperty(default="*.hkx", options={"HIDDEN"})

    def execute(self, context):
        result = read_hkx(self.filepath)
        if not result.success:
            self.report({"ERROR"}, f"Failed to parse HKX: {result.error}")
            return {"CANCELLED"}

        # Create a collection for the imported collision
        import os
        base_name = os.path.splitext(os.path.basename(self.filepath))[0]
        coll = bpy.data.collections.new(f"HKX_{base_name}")
        context.scene.collection.children.link(coll)

        systems = [sys for pd in result.physics_data for sys in pd.systems]
        if result.rigid_bodies:
            systems.append(PhysicsSystemInfo(rigid_bodies=result.rigid_bodies))
        count = 0
        unknown = set()
        for i, sys in enumerate(systems):
            for rb in sys.rigid_bodies:
                obj = _import_rigid_body(rb, coll, count, sys, i)
                count += 1
                unknown.update(o.name for o in (obj, *obj.children_recursive) if o.hkx.shape_type == "NONE")
        if unknown:
            self.report({"WARNING"}, f"{len(unknown)} shapes are missing or of a kind that cannot be edited; "
                                     f"their bodies will not be exported: {', '.join(sorted(unknown)[:5])}")

        self.report({"INFO"}, f"Imported {count} rigid bodies from {base_name}")
        return {"FINISHED"}


CLASSES = [HKX_OT_Import]


def menu_func_import(self, context):
    self.layout.operator(HKX_OT_Import.bl_idname, text="Havok HKX (.hkx)")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
