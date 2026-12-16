# Export HKX — convert tagged Blender objects to a Havok binary packfile.
#
# Workflow:
#   1. User creates/arranges meshes and empties in Blender
#   2. User tags objects with HKX shape type via the properties panel
#   3. User marks one or more objects as "Rigid Body Root"
#   4. Children of a rigid body root become child shapes (List/Mopp)
#   5. Export writes the full physics hierarchy to HKX
#
# Shape conversion:
#   BOX      -> hkpBoxShape from object bounding box dimensions
#   SPHERE   -> hkpSphereShape from max bounding box dimension
#   CAPSULE  -> hkpCapsuleShape from bounding box extents
#   CYLINDER -> hkpCylinderShape from bounding box extents
#   CONVEX   -> hkpConvexVerticesShape from mesh vertices (convex hull)
#   MESH     -> hkpSimpleMeshShape from mesh triangles
#   LIST     -> hkpListShape wrapping children
#   MOPP     -> hkpMoppBvTreeShape wrapping children

from __future__ import annotations

import math
import bpy
from bpy.props import StringProperty, EnumProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix, Vector

from ..hkx.types import (
    ShapeInfo, ShapeType, RigidBodyInfo, PhysicsSystemInfo, PhysicsDataInfo,
    ParseResult, Vec4, Quat, Transform, FourTransposedPoints, Triangle,
    MaterialInfo, MotionInfo, MotionState, MotionType,
)
from ..hkx.writer import write_hkx, HkxWriteError


def _matrix_to_hk_transform(m: Matrix) -> Transform:
    """Convert a Blender 4x4 matrix to a Havok Transform."""
    return Transform(
        col0=Vec4(m[0][0], m[1][0], m[2][0], 0),
        col1=Vec4(m[0][1], m[1][1], m[2][1], 0),
        col2=Vec4(m[0][2], m[1][2], m[2][2], 0),
        translation=Vec4(m[0][3], m[1][3], m[2][3], 0),
    )


def _object_bbox_half_extents(obj: bpy.types.Object) -> tuple[Vec4, Vec4]:
    """Get half-extents and center from object's local bounding box."""
    if obj.type == "MESH" and obj.data.vertices:
        coords = [obj.data.vertices[i].co for i in range(len(obj.data.vertices))]
    elif hasattr(obj, "bound_box"):
        coords = [Vector(c) for c in obj.bound_box]
    else:
        return Vec4(0.5, 0.5, 0.5, 0), Vec4()

    if not coords:
        return Vec4(0.5, 0.5, 0.5, 0), Vec4()

    min_x = min(c.x for c in coords)
    min_y = min(c.y for c in coords)
    min_z = min(c.z for c in coords)
    max_x = max(c.x for c in coords)
    max_y = max(c.y for c in coords)
    max_z = max(c.z for c in coords)

    hx = (max_x - min_x) / 2
    hy = (max_y - min_y) / 2
    hz = (max_z - min_z) / 2
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    cz = (min_z + max_z) / 2

    return Vec4(hx, hy, hz, 0), Vec4(cx, cy, cz, 0)


def _build_convex_shape(obj: bpy.types.Object, radius: float) -> ShapeInfo:
    """Build hkpConvexVerticesShape from mesh vertices."""
    shape = ShapeInfo(type=ShapeType.ConvexVertices, class_name="hkpConvexVerticesShape")
    shape.radius = radius

    if obj.type != "MESH" or not obj.data.vertices:
        return shape

    # Get vertices in local space
    mesh = obj.data
    verts = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    shape.num_vertices = len(verts)

    # Compute AABB
    min_x = min(v[0] for v in verts)
    min_y = min(v[1] for v in verts)
    min_z = min(v[2] for v in verts)
    max_x = max(v[0] for v in verts)
    max_y = max(v[1] for v in verts)
    max_z = max(v[2] for v in verts)

    hx = (max_x - min_x) / 2
    hy = (max_y - min_y) / 2
    hz = (max_z - min_z) / 2
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    cz = (min_z + max_z) / 2
    shape.aabb_half_extents = Vec4(hx, hy, hz, 0)
    shape.aabb_center = Vec4(cx, cy, cz, 0)

    # Pack vertices into FourTransposedPoints (groups of 4)
    for i in range(0, len(verts), 4):
        group = verts[i:i + 4]
        while len(group) < 4:
            group.append(group[-1])  # pad with last vertex
        ftp = FourTransposedPoints(
            xs=Vec4(group[0][0], group[1][0], group[2][0], group[3][0]),
            ys=Vec4(group[0][1], group[1][1], group[2][1], group[3][1]),
            zs=Vec4(group[0][2], group[1][2], group[2][2], group[3][2]),
        )
        shape.rotated_vertices.append(ftp)

    # Build plane equations from faces (face normal * vertex = distance)
    mesh.calc_normals()
    for poly in mesh.polygons:
        n = poly.normal
        v0 = mesh.vertices[poly.vertices[0]].co
        d = n.dot(v0)
        shape.plane_equations.append(Vec4(n.x, n.y, n.z, -d))

    return shape


def _build_mesh_shape(obj: bpy.types.Object, radius: float) -> ShapeInfo:
    """Build hkpSimpleMeshShape from mesh triangles."""
    shape = ShapeInfo(type=ShapeType.SimpleContainer, class_name="hkpSimpleMeshShape")
    shape.mesh_radius = radius

    if obj.type != "MESH" or not obj.data.vertices:
        return shape

    # Triangulate via bmesh to ensure all faces are tris
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)

    verts = [(v.co.x, v.co.y, v.co.z) for v in bm.verts]
    for v in verts:
        shape.plane_equations.append(Vec4(v[0], v[1], v[2], 0))

    for f in bm.faces:
        indices = [v.index for v in f.verts]
        if len(indices) == 3:
            shape.triangles.append(Triangle(indices[0], indices[1], indices[2]))

    bm.free()

    shape.num_vertices = len(shape.plane_equations)
    shape.num_triangles = len(shape.triangles)

    return shape


def _build_shape_from_object(obj: bpy.types.Object) -> ShapeInfo | None:
    """Build a ShapeInfo from a Blender object based on its hkx properties."""
    st = obj.hkx.shape_type
    if st == "NONE":
        return None

    radius = obj.hkx.radius

    if st == "BOX":
        shape = ShapeInfo(type=ShapeType.Box, class_name="hkpBoxShape")
        shape.radius = radius
        half, center = _object_bbox_half_extents(obj)
        # Apply object scale to half-extents
        half = Vec4(
            abs(half.x * obj.scale.x),
            abs(half.y * obj.scale.y),
            abs(half.z * obj.scale.z), 0)
        shape.half_extents = half
        return shape

    elif st == "SPHERE":
        shape = ShapeInfo(type=ShapeType.Sphere, class_name="hkpSphereShape")
        half, _ = _object_bbox_half_extents(obj)
        shape.radius = max(half.x, half.y, half.z) * max(obj.scale)
        return shape

    elif st == "CAPSULE":
        shape = ShapeInfo(type=ShapeType.Capsule, class_name="hkpCapsuleShape")
        shape.radius = radius
        half, center = _object_bbox_half_extents(obj)
        # Capsule along local Z
        shape.vertex_a = Vec4(0, 0, -half.z * obj.scale.z, 0)
        shape.vertex_b = Vec4(0, 0, half.z * obj.scale.z, 0)
        return shape

    elif st == "CYLINDER":
        shape = ShapeInfo(type=ShapeType.Cylinder, class_name="hkpCylinderShape")
        shape.radius = radius
        half, center = _object_bbox_half_extents(obj)
        shape.cyl_radius = max(half.x * obj.scale.x, half.y * obj.scale.y)
        shape.vertex_a = Vec4(0, 0, -half.z * obj.scale.z, 0)
        shape.vertex_b = Vec4(0, 0, half.z * obj.scale.z, 0)
        return shape

    elif st == "CONVEX":
        return _build_convex_shape(obj, radius)

    elif st == "MESH":
        return _build_mesh_shape(obj, radius)

    elif st in ("LIST", "MOPP"):
        # Container — children become child shapes
        children = []
        for child in obj.children:
            child_shape = _build_shape_from_object(child)
            if child_shape is not None:
                # If child has a non-identity local transform, wrap in ConvexTranslate/Transform
                loc = child.matrix_local.to_translation()
                if loc.length > 0.001:
                    wrapper = ShapeInfo(
                        type=ShapeType.ConvexTranslate,
                        class_name="hkpConvexTranslateShape",
                        radius=child_shape.radius,
                        translation=Vec4(loc.x, loc.y, loc.z, 0),
                    )
                    wrapper.children.append(child_shape)
                    children.append(wrapper)
                else:
                    children.append(child_shape)

        if not children:
            return None

        if len(children) == 1 and st != "MOPP":
            return children[0]

        if st == "MOPP":
            shape = ShapeInfo(type=ShapeType.Mopp, class_name="hkpMoppBvTreeShape")
            if len(children) == 1:
                shape.children = children
            else:
                list_shape = ShapeInfo(type=ShapeType.List, class_name="hkpListShape")
                list_shape.children = children
                shape.children.append(list_shape)
            return shape

        shape = ShapeInfo(type=ShapeType.List, class_name="hkpListShape")
        shape.children = children
        return shape

    return None


def _build_rigid_body(obj: bpy.types.Object) -> RigidBodyInfo | None:
    """Build a RigidBodyInfo from an object marked as rigid body root."""
    shape = _build_shape_from_object(obj)
    if shape is None:
        return None

    rb = RigidBodyInfo()
    rb.name = obj.hkx.rb_name or obj.name
    rb.shape = shape
    rb.shape_key = 0xFFFFFFFF
    rb.collision_filter_info = obj.hkx.collision_filter
    rb.uid = 0xFFFFFFFF
    rb.contact_point_callback_delay = 0xFFFF

    # Material
    rb.material.friction = obj.hkx.friction
    rb.material.restitution = obj.hkx.restitution
    rb.friction = obj.hkx.friction
    rb.restitution = obj.hkx.restitution

    # Motion type
    mt = obj.hkx.motion_type
    if mt == "FIXED":
        rb.motion.type = MotionType.Fixed
    elif mt == "KEYFRAMED":
        rb.motion.type = MotionType.Keyframed
    elif mt == "DYNAMIC":
        rb.motion.type = MotionType.Dynamic
    rb.mass = obj.hkx.mass

    if rb.mass > 0:
        rb.motion.inertia_and_mass_inv = Vec4(0, 0, 0, 1.0 / rb.mass)

    # Transform from world matrix
    rb.motion.motion_state.transform = _matrix_to_hk_transform(obj.matrix_world)
    rb.position = Vec4(obj.matrix_world[0][3], obj.matrix_world[1][3], obj.matrix_world[2][3], 0)

    # Swept transform — set rotation from world matrix
    rot = obj.matrix_world.to_quaternion()
    rb.motion.motion_state.rotation_0 = Quat(rot.x, rot.y, rot.z, rot.w)
    rb.motion.motion_state.rotation_1 = Quat(rot.x, rot.y, rot.z, rot.w)
    rb.rotation = Quat(rot.x, rot.y, rot.z, rot.w)

    # Center of mass at position
    rb.motion.motion_state.center_of_mass_0 = rb.position
    rb.motion.motion_state.center_of_mass_1 = rb.position
    rb.motion.motion_state.center_of_mass_local = Vec4()

    # Velocity limits (m/s, rad/s) and gravity factor as every LU body has
    # them: 200 is saved as hkUFloat8 code 127 (202.8).
    rb.motion.motion_state.max_linear_velocity = 200.0
    rb.motion.motion_state.max_angular_velocity = 200.0
    rb.motion.gravity_factor = 1.0

    rb.damage_multiplier = 1.0

    return rb


def _has_mopp(rigid_bodies) -> bool:
    def walk(shape):
        return shape.type == ShapeType.Mopp or any(walk(c) for c in shape.children)
    return any(walk(rb.shape) for rb in rigid_bodies)


class HKX_OT_Export(bpy.types.Operator, ExportHelper):
    """Export tagged Blender objects to a Havok HKX collision file"""
    bl_idname = "export_scene.hkx"
    bl_label = "Export HKX"
    bl_options = {"REGISTER"}

    filename_ext = ".hkx"
    filter_glob: StringProperty(default="*.hkx", options={"HIDDEN"})

    export_scope: EnumProperty(
        name="Scope",
        items=[
            ("SELECTED", "Selected", "Export only selected rigid body roots"),
            ("SCENE", "Scene", "Export all rigid body roots in the scene"),
            ("COLLECTION", "Active Collection", "Export rigid body roots in the active collection"),
        ],
        default="SCENE",
    )

    def execute(self, context):
        # Gather rigid body root objects
        if self.export_scope == "SELECTED":
            candidates = context.selected_objects
        elif self.export_scope == "COLLECTION":
            candidates = context.collection.all_objects if context.collection else []
        else:
            candidates = context.scene.objects

        roots = [obj for obj in candidates
                 if obj.hkx.shape_type != "NONE" and obj.hkx.is_rigid_body_root]

        if not roots:
            self.report({"WARNING"}, "No objects marked as HKX rigid body roots")
            return {"CANCELLED"}

        # Build rigid bodies
        rigid_bodies = []
        for obj in roots:
            rb = _build_rigid_body(obj)
            if rb:
                rigid_bodies.append(rb)

        if not rigid_bodies:
            self.report({"ERROR"}, "No valid shapes to export")
            return {"CANCELLED"}

        # Build ParseResult
        sys = PhysicsSystemInfo(active=True, rigid_bodies=rigid_bodies)
        pd = PhysicsDataInfo(systems=[sys])
        result = ParseResult(
            success=True,
            havok_version="Havok-7.1.0-r1",
            file_version=7,
            pointer_size=4,
            physics_data=[pd],
        )

        try:
            write_hkx(self.filepath, result)
        except (HkxWriteError, OSError) as e:
            self.report({"ERROR"}, f"Failed to write HKX file: {e}")
            return {"CANCELLED"}
        msg = f"Exported {len(rigid_bodies)} rigid bodies to HKX (Havok 7.1)"
        if _has_mopp(rigid_bodies):
            # MOPP code cannot be built here; the writer puts the child in the tree's place
            msg += "; MOPP containers were written as their child shapes"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


CLASSES = [HKX_OT_Export]


def menu_func_export(self, context):
    self.layout.operator(HKX_OT_Export.bl_idname, text="Havok HKX (.hkx)")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
