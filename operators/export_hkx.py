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
#
# Placement: a Havok transform is a rotation and a translation. A root's go to
# the body matrix, a child's to an hkpConvexTranslateShape,
# hkpConvexTransformShape or hkpTransformShape around it. Scale goes into the
# shape's own numbers.
#
# Axes: files are Y-up, the scene is Z-up. An imported object's own axes are the
# game's, and its root stands turned in the scene. The axes of an object made
# by hand are Blender's: its mesh and its place are both turned, so that one
# without a rotation has none in the file either.
#
# An imported object keeps the shape it was made from. As long as neither the
# object nor its mesh was edited, that shape is written back as it was.

from __future__ import annotations

from dataclasses import replace

import bpy
import bmesh
from bpy.props import StringProperty, EnumProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix, Vector

from ..hkx.stored import unpack
from ..hkx.types import (
    ShapeInfo, ShapeType, RigidBodyInfo, PhysicsSystemInfo, PhysicsDataInfo,
    ParseResult, Vec4, Quat, Transform, FourTransposedPoints, Triangle,
    MotionType,
)
from ..hkx.writer import write_hkx, HkxWriteError
from .import_hkx import MOTION_TYPE_IDS
from .placement import FROM_GAME, TO_GAME, is_rigid, mesh_digest, own_local, same, split, unflat

_TRANSFORM_TYPES = (ShapeType.Transform, ShapeType.ConvexTransform, ShapeType.ConvexTranslate)
# hkpConvexTranslateShape and hkpConvexTransformShape hold only these
_CONVEX_TYPES = (ShapeType.Box, ShapeType.Sphere, ShapeType.Capsule, ShapeType.Cylinder,
                 ShapeType.ConvexVertices, ShapeType.ConvexTransform, ShapeType.ConvexTranslate)


def _matrix_to_hk_transform(m: Matrix) -> Transform:
    """Convert a Blender 4x4 matrix to a Havok Transform."""
    return Transform(
        col0=Vec4(m[0][0], m[1][0], m[2][0], 0),
        col1=Vec4(m[0][1], m[1][1], m[2][1], 0),
        col2=Vec4(m[0][2], m[1][2], m[2][2], 0),
        translation=Vec4(m[0][3], m[1][3], m[2][3], 0),
    )


def _vec4(v, w: float = 0.0) -> Vec4:
    return Vec4(v[0], v[1], v[2], w)


def _bounds(points) -> tuple[Vector, Vector]:
    """Half extents and center of some points."""
    if not points:
        return Vector((0.5, 0.5, 0.5)), Vector()
    lo = Vector([min(p[i] for p in points) for i in range(3)])
    hi = Vector([max(p[i] for p in points) for i in range(3)])
    return (hi - lo) / 2, (hi + lo) / 2


# Whether the root being exported is from a scene that is Y-up like the game,
# as the add-on made them up to version 1.0
_y_up_scene = False


def _by_hand(obj: bpy.types.Object) -> bool:
    """Whether the object's own axes are Blender's and not the game's."""
    return not _y_up_scene and not obj.hkx.source


def _game_place(obj: bpy.types.Object, m: Matrix, parent: bpy.types.Object | None) -> Matrix:
    """m, the object's place under its parent or in the scene, in the game's axes."""
    if not _y_up_scene and (parent is None or _by_hand(parent)):
        m = TO_GAME @ m
    return m @ FROM_GAME if _by_hand(obj) else m


def _points(obj: bpy.types.Object) -> list[Vector]:
    """The mesh's vertices in the object's own space, in the game's axes."""
    if obj.type != "MESH":
        return []
    turn = TO_GAME if _by_hand(obj) else Matrix()
    return [turn @ v.co for v in obj.data.vertices]


def _object_bounds(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    """Half extents and center of _points."""
    return _bounds(_points(obj))


def _is_diagonal(m: Matrix) -> bool:
    size = max(abs(m[i][i]) for i in range(3))
    return all(abs(m[i][j]) <= 1e-5 * size for i in range(3) for j in range(3) if i != j)


def _wrap(place: Matrix, shape: ShapeInfo) -> ShapeInfo:
    """The shape moved by a rigid transform."""
    if same(place, Matrix()):
        return shape
    if shape.type not in _CONVEX_TYPES:
        return ShapeInfo(type=ShapeType.Transform, class_name="hkpTransformShape",
                         child_transform=_matrix_to_hk_transform(place), children=[shape])
    if same(place, Matrix.Translation(place.to_translation())):
        return ShapeInfo(type=ShapeType.ConvexTranslate, class_name="hkpConvexTranslateShape", radius=shape.radius,
                         translation=_vec4(place.to_translation()), children=[shape])
    return ShapeInfo(type=ShapeType.ConvexTransform, class_name="hkpConvexTransformShape", radius=shape.radius,
                     child_transform=_matrix_to_hk_transform(place), children=[shape])


def _build_convex_shape(points: list[Vector], radius: float) -> ShapeInfo:
    """Build hkpConvexVerticesShape: the convex hull of some points."""
    shape = ShapeInfo(type=ShapeType.ConvexVertices, class_name="hkpConvexVerticesShape", radius=radius)
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    if len(points) >= 4:
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.normal_update()
    if not bm.faces:
        bm.free()
        raise HkxWriteError("a convex hull needs at least four points that are not in one plane")
    verts = [v.co.copy() for v in bm.verts]
    half, center = _bounds(verts)
    shape.num_vertices = len(verts)
    shape.aabb_half_extents = _vec4(half)
    shape.aabb_center = _vec4(center)

    # Pack vertices into FourTransposedPoints (groups of 4)
    for i in range(0, len(verts), 4):
        group = verts[i:i + 4]
        while len(group) < 4:
            group.append(group[-1])  # pad with last vertex
        shape.rotated_vertices.append(FourTransposedPoints(*(Vec4(*(v[k] for v in group)) for k in range(3))))

    # One plane per flat side, pointing outwards: normal * point + w <= 0
    planes: list[Vector] = []
    for f in bm.faces:
        n = f.normal
        if n.length < 0.5 or any(n.dot(q) > 1 - 1e-6 for q in planes):
            continue
        planes.append(n.copy())
        shape.plane_equations.append(_vec4(n, -max(n.dot(v) for v in verts)))
    bm.free()
    return shape


def _build_mesh_shape(obj: bpy.types.Object, scale: Matrix, shape: ShapeInfo) -> ShapeInfo:
    """Fill a mesh shape with the object's vertices and triangles."""
    shape.plane_equations, shape.triangles = [], []
    if obj.type == "MESH":
        # Triangulate via bmesh to ensure all faces are tris
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        shape.plane_equations = [_vec4(scale @ p) for p in _points(obj)]
        for f in bm.faces:
            a, b, c = (v.index for v in f.verts)
            # A mirrored mesh needs the other winding to keep its outside out
            shape.triangles.append(Triangle(a, b, c) if scale.determinant() > 0 else Triangle(a, c, b))
        bm.free()
    shape.num_vertices = len(shape.plane_equations)
    shape.num_triangles = len(shape.triangles)
    return shape


def _source(obj: bpy.types.Object) -> dict | None:
    """The imported object's record, or None for one made by hand (or since
    given another shape type)."""
    src = unpack(obj.hkx.source)
    return src if src and src.get("kind") == obj.hkx.shape_type else None


def _child_shapes(obj: bpy.types.Object, scale: Matrix) -> tuple[list[ShapeInfo], list[int], bool]:
    """Child shapes in order, their collision filters, and whether every one
    of them is as it was imported. scale: what is left of the parent's scale."""
    shapes, filters, unedited = [], [], True
    for child in _tagged_children(obj):
        src = _source(child)
        local = _game_place(child, own_local(child), obj)
        shape, child_unedited = _build_shape(child, local if same(scale, Matrix()) else scale @ local, src)
        if shape is None:
            continue
        unedited = unedited and child_unedited and child.hkx.order == len(shapes)
        shapes.append(shape)
        filters.append(src["filter"] if src else 0)
    return shapes, filters, unedited


# Tagged objects by their parent's name, filled at the start of an export:
# Object.children goes through every object in the file on each call.
_children_of: dict[str, list[bpy.types.Object]] = {}


def _find_children(objects):
    _children_of.clear()
    for obj in objects:
        if obj.parent and obj.hkx.shape_type != "NONE":
            _children_of.setdefault(obj.parent.name_full, []).append(obj)
    for children in _children_of.values():
        # By name alone "child10" would go before "child2"
        children.sort(key=lambda c: (c.hkx.order, c.name))


def _tagged_children(obj: bpy.types.Object) -> list[bpy.types.Object]:
    return _children_of.get(obj.name_full, [])


def _build_shape(obj: bpy.types.Object, m: Matrix, src: dict | None) -> tuple[ShapeInfo | None, bool]:
    """A ShapeInfo from a Blender object based on its hkx properties, and
    whether it is exactly what was imported. m places the object in the frame
    of the shape above it, src is the object's _source."""
    if obj.hkx.shape_type in ("LIST", "MOPP"):
        return _build_container(obj, m, src)
    if src is None:
        return _build_leaf(obj, m, None), False
    shape = src["shape"]
    moved = m @ unflat(src["place"]).inverted()
    in_place = same(m, unflat(src["local"]))
    if mesh_digest(obj) != src["mesh"] or not (in_place or is_rigid(moved)):
        return _build_leaf(obj, m, shape), False

    # Convex shapes beside the triangles of an extended mesh
    shape.children, _, unedited = _child_shapes(obj, Matrix())
    unedited = unedited and len(shape.children) == src["children"]
    # A sphere's and a capsule's radius is their size, which comes from the mesh
    if obj.hkx.radius != src["radius"] and shape.type not in (ShapeType.Sphere, ShapeType.Capsule):
        unedited = False
        if obj.hkx.shape_type == "MESH":
            shape.mesh_radius = obj.hkx.radius
        else:
            shape.radius = obj.hkx.radius
    if in_place:
        return shape, unedited
    return _wrap(moved, shape), False


def _build_leaf(obj: bpy.types.Object, m: Matrix, old: ShapeInfo | None) -> ShapeInfo:
    """A shape without children from what Blender shows. `old` is the imported
    shape of an edited object."""
    st = obj.hkx.shape_type
    radius = obj.hkx.radius
    user_data = old.user_data if old else 0
    rigid, scale = split(m)
    half, center = _object_bounds(obj)

    if st == "BOX":
        if _is_diagonal(scale):
            shape = ShapeInfo(type=ShapeType.Box, class_name="hkpBoxShape", radius=radius, user_data=user_data,
                              half_extents=Vec4(*(abs(half[i] * scale[i][i]) for i in range(3)), 0))
            return _wrap(rigid @ Matrix.Translation(scale @ center), shape)
        # Skewed by a scaled parent: no longer a box
        corners = [scale @ (center + Vector((x * half.x, y * half.y, z * half.z)))
                   for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        return _wrap(rigid, replace(_build_convex_shape(corners, radius), user_data=user_data))

    if st == "SPHERE":
        size = max(half) * max(m.col[i].xyz.length for i in range(3))
        return _wrap(Matrix.Translation(m @ center),
                     ShapeInfo(type=ShapeType.Sphere, class_name="hkpSphereShape", radius=size, user_data=user_data))

    if st in ("CAPSULE", "CYLINDER"):
        # Along the object's Z axis. The end points hold the place, so no transform is needed.
        if _by_hand(obj):
            m = m @ TO_GAME
            half, center = _bounds([v.co for v in obj.data.vertices] if obj.type == "MESH" else [])
        size = max(half.x * m.col[0].xyz.length, half.y * m.col[1].xyz.length)
        ends = [m @ (center + Vector((0, 0, z))) for z in (-half.z, half.z)]
        if st == "CAPSULE":
            return ShapeInfo(type=ShapeType.Capsule, class_name="hkpCapsuleShape", radius=size, user_data=user_data,
                             vertex_a=_vec4(ends[0], size), vertex_b=_vec4(ends[1], size))
        axis = (ends[1] - ends[0]).normalized()
        side = axis.orthogonal().normalized()
        return ShapeInfo(type=ShapeType.Cylinder, class_name="hkpCylinderShape", radius=radius, user_data=user_data,
                         cyl_radius=size, cyl_base_radius_factor=0.8, vertex_a=_vec4(ends[0], size + radius),
                         vertex_b=_vec4(ends[1], size + radius),
                         perpendicular1=_vec4(side), perpendicular2=_vec4(axis.cross(side)))

    if st == "CONVEX":
        points = [scale @ p for p in _points(obj)]
        return _wrap(rigid, replace(_build_convex_shape(points, radius), user_data=user_data))

    # MESH
    shape = replace(old) if old else ShapeInfo(type=ShapeType.SimpleContainer, class_name="hkpSimpleMeshShape")
    shape.mesh_radius = radius
    shape.children, _, _ = _child_shapes(obj, scale)
    if shape.children:  # only an extended mesh can hold other shapes
        shape.type, shape.class_name = ShapeType.ExtendedMesh, "hkpStorageExtendedMeshShape"
    return _wrap(rigid, _build_mesh_shape(obj, scale, shape))


def _build_container(obj: bpy.types.Object, m: Matrix, src: dict | None) -> tuple[ShapeInfo | None, bool]:
    """A list, a MOPP tree or a transform: an empty with child shapes."""
    in_place = src is not None and same(m, unflat(src["local"]))
    old = src["shape"] if src else None
    rigid, scale = (unflat(src["place"]), Matrix()) if in_place else split(m)
    tagged = _tagged_children(obj)

    if (old is None or old.type in _TRANSFORM_TYPES) and len(tagged) == 1 and obj.hkx.shape_type == "LIST":
        # Nothing to list
        if in_place or (old is not None and same(scale, Matrix())):
            children, _, unedited = _child_shapes(obj, scale)
            if not children:
                return None, False
            shape = old if in_place else _wrap(rigid, children[0])
            if shape is not children[0]:
                shape.children = children
                shape.user_data = old.user_data
            if not unedited and shape.type in _CONVEX_TYPES:
                shape.radius = children[0].radius
            return shape, in_place and unedited
        return _build_shape(tagged[0], m @ _game_place(tagged[0], own_local(tagged[0]), obj), _source(tagged[0]))[0], False

    if old is not None and old.type in _TRANSFORM_TYPES:  # given more children since
        old, in_place = None, False  # a new list, which needs the place put around it
    children, filters, unedited = _child_shapes(obj, scale)
    if not children:
        return None, False
    unedited = unedited and old is not None and len(children) == src["children"]

    if obj.hkx.shape_type == "MOPP":
        shape = old or ShapeInfo(type=ShapeType.Mopp, class_name="hkpMoppBvTreeShape")
        if not unedited:
            shape.mopp_code = None  # made for the imported child; without it the writer leaves the tree out
        if len(children) > 1:
            children = [ShapeInfo(type=ShapeType.List, class_name="hkpListShape", children=children,
                                  child_collision_filter_infos=filters)]
        shape.children = children
    else:
        shape = old or ShapeInfo(type=ShapeType.List, class_name="hkpListShape")
        shape.children = children
        shape.child_collision_filter_infos = filters
        if not unedited:
            # Zero bounds: the client works them out from the children (0x012133c0)
            shape.list_aabb_half_extents, shape.list_aabb_center = Vec4(), Vec4()
            shape.num_disabled_children = 0
    if in_place:
        return shape, unedited
    return _wrap(rigid, shape), False


def _shape_bounds(shape: ShapeInfo, m: Matrix) -> list[Vector]:
    """Points whose bounding box is that of the shape placed by m."""
    t = shape.type
    if t in _TRANSFORM_TYPES:
        if t == ShapeType.ConvexTranslate:
            inner = Matrix.Translation(shape.translation.xyz())
        else:
            c = shape.child_transform
            inner = Matrix([[*v, 0] for v in (c.col0.xyz(), c.col1.xyz(), c.col2.xyz())] + [[0, 0, 0, 1]]).transposed()
            inner.translation = c.translation.xyz()
        m = m @ inner
    points = [p for child in shape.children for p in _shape_bounds(child, m)]
    if t in _TRANSFORM_TYPES or t in (ShapeType.List, ShapeType.Mopp):
        return points

    grow = shape.radius
    if t == ShapeType.Box:
        h = shape.half_extents
        points += [m @ Vector((x * h.x, y * h.y, z * h.z)) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    elif t == ShapeType.Sphere:
        points.append(m.to_translation())
    elif t in (ShapeType.Capsule, ShapeType.Cylinder):
        points += [m @ Vector(v.xyz()) for v in (shape.vertex_a, shape.vertex_b)]
        grow += shape.cyl_radius
    elif t == ShapeType.ConvexVertices:
        points += [m @ Vector(v) for f in shape.rotated_vertices
                   for v in zip(f.xs.as_tuple(), f.ys.as_tuple(), f.zs.as_tuple())]
    else:
        points += [m @ Vector(v.xyz()) for v in shape.plane_equations]
        grow = shape.mesh_radius
    half, center = _bounds(points)
    half += Vector((grow, grow, grow))
    return [center - half, center + half]


def _set_defaults(rb: RigidBodyInfo, mass: float):
    """What the client gives a body it makes itself (constructor 0x00a89d30)."""
    motion = rb.motion
    half, _ = _bounds(_shape_bounds(rb.shape, Matrix()))
    if motion.type in (MotionType.Fixed, MotionType.Keyframed):
        motion.inertia_and_mass_inv = Vec4()
    else:
        mass = mass or 1.0
        inertia = [max(mass / 3 * (half[(i + 1) % 3] ** 2 + half[(i + 2) % 3] ** 2), 1e-6) for i in range(3)]
        motion.inertia_and_mass_inv = Vec4(*(1 / i for i in inertia), 1 / mass)
        if motion.type == MotionType.Dynamic:  # only a request: files hold the kind of inertia (0x00a89ae0)
            motion.type = (MotionType.SphereInertia if min(inertia) > 0.8 * max(inertia) else MotionType.BoxInertia)
    rb.mass = 1 / motion.inertia_and_mass_inv.w if motion.inertia_and_mass_inv.w else 0.0
    rb.quality_type = {MotionType.Fixed: 0, MotionType.Keyframed: 1}.get(motion.type, 2)
    if motion.type == MotionType.Fixed:
        rb.allowed_penetration_depth = 3.40282e+38
    else:
        rb.allowed_penetration_depth = min(0.2 * 2 * min(half), 0.1)


def _build_rigid_body(obj: bpy.types.Object, y_up: bool) -> tuple[RigidBodyInfo | None, dict | None]:
    """Build a RigidBodyInfo from an object marked as rigid body root. Also
    returns the physics system it was imported from, if any. y_up: the scene
    of an object made by hand is Y-up. Imported ones know it themselves."""
    global _y_up_scene
    hkx = obj.hkx
    src = _source(obj)
    kept = unpack(hkx.source)
    _y_up_scene = not kept.get("upright") if kept else y_up
    body_src = unpack(hkx.body_source)  # also when the shape was given another type
    world = obj.matrix_world
    place = unflat(src["place"]) if src else Matrix()
    in_place = src is not None and body_src is not None and same(world, unflat(body_src["world"]))
    world = _game_place(obj, world, None)
    moved = world @ place.inverted()
    if in_place or (src and is_rigid(moved)):
        shape, unedited = _build_shape(obj, unflat(src["local"]), src)
    else:
        # The body takes the rotation and position, the shape the scale
        moved = split(world)[0] @ split(place)[0].inverted()
        rest = moved.inverted() @ world
        if not src:
            rest.translation = (0, 0, 0)  # all of it is in the body; drop the rounding
        shape, unedited = _build_shape(obj, rest, src)
    if shape is None:
        return None, None

    if body_src:
        rb = body_src["body"]
    else:
        rb = RigidBodyInfo()
        # As every LU body has them
        rb.motion.deactivation_integrate_counter = 15
        rb.motion.deactivation_num_inactive_frames = (0xC000, 0xC000)
        rb.motion.motion_state.deactivation_class = 1
    rb.shape = shape
    rb.name = hkx.rb_name if body_src else hkx.rb_name or obj.name
    rb.collision_filter_info = hkx.collision_filter & 0xFFFFFFFF
    rb.material.friction = rb.friction = hkx.friction
    rb.material.restitution = rb.restitution = hkx.restitution

    motion = rb.motion
    ms = motion.motion_state
    old_type = motion.type
    motion.type = next(t for t, name in MOTION_TYPE_IDS.items() if name == hkx.motion_type)
    if not body_src or motion.type != old_type:
        _set_defaults(rb, hkx.mass)
    elif hkx.mass != body_src["mass"]:
        inv, old = motion.inertia_and_mass_inv, body_src["mass"]
        if hkx.mass and old:
            motion.inertia_and_mass_inv = Vec4(*(v * old / hkx.mass for v in inv.xyz()), 1 / hkx.mass)
            rb.mass = hkx.mass
        else:
            _set_defaults(rb, hkx.mass)
    if not unedited:
        com = Vector(ms.center_of_mass_local.xyz())
        half, center = _bounds(_shape_bounds(shape, Matrix()))
        ms.object_radius = max((center + half - com).length, (center - half - com).length)

    if not in_place:
        rot = moved.to_quaternion()
        rot = Quat(rot.x, rot.y, rot.z, rot.w)
        t = _matrix_to_hk_transform(moved)
        t.translation.w = ms.transform.translation.w
        com = moved @ Vector(ms.center_of_mass_local.xyz())
        ms.transform = t
        ms.center_of_mass_0 = _vec4(com, ms.center_of_mass_0.w)
        ms.center_of_mass_1 = _vec4(com, ms.center_of_mass_1.w)
        ms.rotation_0, ms.rotation_1, rb.rotation, rb.position = rot, rot, rot, t.translation
    return rb, body_src["system"] if body_src else None


def _share_equal_shapes(rigid_bodies):
    """Equal shapes get the same data_offset, which makes the writer store
    them once, as LU's files do."""
    ids = {}

    def walk(shape):
        key = (repr(replace(shape, children=[], data_offset=0)), tuple(walk(c) for c in shape.children))
        shape.data_offset = ids.setdefault(key, len(ids) + 1)
        return shape.data_offset
    for rb in rigid_bodies:
        walk(rb.shape)


def _has_bare_mopp(rigid_bodies) -> bool:
    def walk(shape):
        return (shape.type == ShapeType.Mopp and not shape.mopp_code) or any(walk(c) for c in shape.children)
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

    up_axis: EnumProperty(
        name="Up Axis",
        description="Which way is up in the scene. Imported objects know it themselves",
        items=[
            ("Z", "Z (Blender)", "Up is Blender's up. The file gets the game's axes"),
            ("Y", "Y (made with 1.0)", "For collision made by hand in a Y-up scene, as version 1.0 of the add-on needed"),
        ],
        default="Z",
    )

    def execute(self, context):
        # Gather rigid body root objects
        if self.export_scope == "SELECTED":
            candidates = context.selected_objects
        elif self.export_scope == "COLLECTION":
            candidates = context.collection.all_objects if context.collection else []
        else:
            candidates = context.scene.objects

        context.view_layer.update()  # matrix_world may be out of date
        roots = [obj for obj in candidates
                 if obj.hkx.shape_type != "NONE" and obj.hkx.is_rigid_body_root]
        roots.sort(key=lambda obj: obj.hkx.order)  # imported bodies keep their order

        if not roots:
            self.report({"WARNING"}, "No objects marked as HKX rigid body roots")
            return {"CANCELLED"}

        _find_children(context.scene.objects)  # not ones that were unlinked from the scene

        # Build rigid bodies, in the physics systems they came from
        rigid_bodies = []
        systems = {}
        skipped = []
        try:
            for obj in roots:
                rb, system = _build_rigid_body(obj, self.up_axis == "Y")
                if not rb:
                    skipped.append(obj.name)
                else:
                    rigid_bodies.append(rb)
                    systems.setdefault(system["index"] if system else 0, (system, []))[1].append(rb)
        except HkxWriteError as e:
            self.report({"ERROR"}, f"{obj.name}: {e}")
            return {"CANCELLED"}

        if not rigid_bodies:
            self.report({"ERROR"}, "No valid shapes to export: " + ", ".join(skipped))
            return {"CANCELLED"}
        _share_equal_shapes(rigid_bodies)

        # Build ParseResult
        pd = PhysicsDataInfo(systems=[
            PhysicsSystemInfo(name=system["name"] if system else "", user_data=system["user_data"] if system else 0,
                              active=system["active"] if system else True, rigid_bodies=bodies)
            for _, (system, bodies) in sorted(systems.items(), key=lambda x: x[0])])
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
        if _has_bare_mopp(rigid_bodies):
            # MOPP code cannot be built here; the writer puts the child in the tree's place
            msg += "; new or edited MOPP trees were written as their child shapes"
        if skipped:
            self.report({"WARNING"}, "Not exported, because they have no shape: " + ", ".join(skipped))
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
