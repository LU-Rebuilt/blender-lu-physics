# Import HKX — read a Havok packfile or tagged file and create Blender objects
# representing the collision shapes.
#
# Shape mapping:
#   BoxShape         -> Cube mesh scaled to halfExtents
#   SphereShape      -> UV Sphere scaled to radius
#   CapsuleShape     -> Cylinder + properties
#   CylinderShape    -> Cylinder + properties
#   ConvexVertices   -> Mesh from decoded FourTransposedPoints
#   SimpleMeshShape  -> Mesh from vertices + triangles
#   ListShape        -> Empty parent with child shapes
#   MoppBvTreeShape  -> Empty parent (transparent wrapper)
#   TransformShape   -> Empty with transform, child underneath
#   ConvexTranslate  -> Empty with translation offset
#   ConvexTransform  -> Empty with full transform

from __future__ import annotations

import math
import bpy
import bmesh
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector, Quaternion as BlQuat

from ..hkx import read_hkx
from ..hkx.types import ShapeInfo, ShapeType, RigidBodyInfo, Vec4, Transform, Quat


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
    bm.verts.ensure_lookup_table()

    try:
        result = bmesh.ops.convex_hull(bm, input=bm.verts)
    except Exception:
        bm.free()
        return verts, []

    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces


def _create_shape_object(shape: ShapeInfo, collection: bpy.types.Collection,
                         parent: bpy.types.Object | None = None,
                         name_prefix: str = "") -> bpy.types.Object | None:
    """Recursively create Blender objects for a shape hierarchy."""
    obj = None
    name = name_prefix or shape.class_name or f"Shape_{shape.type.name}"

    if shape.type == ShapeType.Box:
        hx = max(shape.half_extents.x, 0.001)
        hy = max(shape.half_extents.y, 0.001)
        hz = max(shape.half_extents.z, 0.001)
        bpy.ops.mesh.primitive_cube_add(size=1)
        obj = bpy.context.active_object
        obj.scale = (hx * 2, hy * 2, hz * 2)
        obj.name = name
        obj.hkx.shape_type = "BOX"
        obj.hkx.radius = shape.radius

    elif shape.type == ShapeType.Sphere:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=max(shape.radius, 0.01))
        obj = bpy.context.active_object
        obj.name = name
        obj.hkx.shape_type = "SPHERE"
        obj.hkx.radius = shape.radius

    elif shape.type == ShapeType.Capsule:
        length = math.sqrt(
            (shape.vertex_b.x - shape.vertex_a.x) ** 2 +
            (shape.vertex_b.y - shape.vertex_a.y) ** 2 +
            (shape.vertex_b.z - shape.vertex_a.z) ** 2)
        mid_x = (shape.vertex_a.x + shape.vertex_b.x) / 2
        mid_y = (shape.vertex_a.y + shape.vertex_b.y) / 2
        mid_z = (shape.vertex_a.z + shape.vertex_b.z) / 2
        bpy.ops.mesh.primitive_cylinder_add(
            radius=max(shape.radius, 0.01),
            depth=max(length, 0.01))
        obj = bpy.context.active_object
        obj.location = (mid_x, mid_y, mid_z)
        obj.name = name
        obj.hkx.shape_type = "CAPSULE"
        obj.hkx.radius = shape.radius

    elif shape.type == ShapeType.Cylinder:
        length = math.sqrt(
            (shape.vertex_b.x - shape.vertex_a.x) ** 2 +
            (shape.vertex_b.y - shape.vertex_a.y) ** 2 +
            (shape.vertex_b.z - shape.vertex_a.z) ** 2)
        mid_x = (shape.vertex_a.x + shape.vertex_b.x) / 2
        mid_y = (shape.vertex_a.y + shape.vertex_b.y) / 2
        mid_z = (shape.vertex_a.z + shape.vertex_b.z) / 2
        bpy.ops.mesh.primitive_cylinder_add(
            radius=max(shape.cyl_radius, 0.01),
            depth=max(length, 0.01))
        obj = bpy.context.active_object
        obj.location = (mid_x, mid_y, mid_z)
        obj.name = name
        obj.hkx.shape_type = "CYLINDER"
        obj.hkx.radius = shape.radius

    elif shape.type == ShapeType.ConvexVertices:
        verts, faces = _decode_convex_vertices(shape)
        if verts:
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            collection.objects.link(obj)
            obj.hkx.shape_type = "CONVEX"
            obj.hkx.radius = shape.radius

    elif shape.type in (ShapeType.SimpleContainer, ShapeType.ExtendedMesh, ShapeType.Triangle):
        verts = [(v.x, v.y, v.z) for v in shape.plane_equations]
        faces = [(t.a, t.b, t.c) for t in shape.triangles]
        if verts:
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            collection.objects.link(obj)
            obj.hkx.shape_type = "MESH"
            obj.hkx.radius = shape.mesh_radius

    elif shape.type in (ShapeType.List, ShapeType.Mopp):
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "PLAIN_AXES"
        collection.objects.link(obj)
        obj.hkx.shape_type = "LIST" if shape.type == ShapeType.List else "MOPP"

    elif shape.type == ShapeType.Transform:
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "ARROWS"
        collection.objects.link(obj)
        obj.matrix_local = _hk_transform_to_matrix(shape.child_transform)
        obj.hkx.shape_type = "LIST"

    elif shape.type == ShapeType.ConvexTransform:
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "ARROWS"
        collection.objects.link(obj)
        obj.matrix_local = _hk_transform_to_matrix(shape.child_transform)
        obj.hkx.shape_type = "LIST"
        obj.hkx.radius = shape.radius

    elif shape.type == ShapeType.ConvexTranslate:
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "ARROWS"
        collection.objects.link(obj)
        obj.location = (shape.translation.x, shape.translation.y, shape.translation.z)
        obj.hkx.shape_type = "LIST"
        obj.hkx.radius = shape.radius

    if obj is None:
        return None

    # Move to collection if not already linked (cube/sphere/etc are auto-linked)
    if obj.name not in collection.objects:
        # Remove from default collection
        for c in bpy.data.collections:
            if obj.name in c.objects:
                c.objects.unlink(obj)
        collection.objects.link(obj)

    if parent is not None:
        obj.parent = parent

    # Recurse into children
    for i, child_shape in enumerate(shape.children):
        child_name = f"{name}_child{i}"
        _create_shape_object(child_shape, collection, parent=obj, name_prefix=child_name)

    return obj


def _import_rigid_body(rb: RigidBodyInfo, collection: bpy.types.Collection) -> bpy.types.Object | None:
    """Create Blender objects for a rigid body and its shape hierarchy."""
    rb_name = rb.name or "RigidBody"

    root = _create_shape_object(rb.shape, collection, name_prefix=rb_name)
    if root is None:
        return None

    # Tag root as rigid body and set properties
    root.hkx.is_rigid_body_root = True
    root.hkx.rb_name = rb.name
    root.hkx.friction = rb.material.friction
    root.hkx.restitution = rb.material.restitution
    root.hkx.collision_filter = rb.collision_filter_info

    if rb.motion.type == MotionType.Fixed:
        root.hkx.motion_type = "FIXED"
    elif rb.motion.type == MotionType.Keyframed:
        root.hkx.motion_type = "KEYFRAMED"
    else:
        root.hkx.motion_type = "DYNAMIC"

    root.hkx.mass = rb.mass

    # Apply rigid body transform
    t = rb.motion.motion_state.transform
    root.matrix_world = root.matrix_world @ _hk_transform_to_matrix(t)

    return root


# Need this import here to avoid circular at module level
from ..hkx.types import MotionType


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

        count = 0
        for pd in result.physics_data:
            for sys in pd.systems:
                for rb in sys.rigid_bodies:
                    obj = _import_rigid_body(rb, coll)
                    if obj:
                        count += 1

        for rb in result.rigid_bodies:
            obj = _import_rigid_body(rb, coll)
            if obj:
                count += 1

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
