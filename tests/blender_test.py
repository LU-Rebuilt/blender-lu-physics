"""Import and export tests that need Blender. From the repository folder:

    blender -b --factory-startup --python tests/blender_test.py
    blender -b --factory-startup --python tests/blender_test.py -- FOLDER [FOLDER ...]

With folders, every .hkx below them is also imported and exported unedited,
and every field of the written file is compared with the original."""

import dataclasses
import importlib.util
import math
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("lu_physics", ROOT / "__init__.py",
                                               submodule_search_locations=[str(ROOT)])
_addon = importlib.util.module_from_spec(_spec)
sys.modules["lu_physics"] = _addon
_spec.loader.exec_module(_addon)
_addon.register()

from lu_physics.hkx import read_hkx  # noqa: E402
from lu_physics.hkx.types import *  # noqa: E402,F403
from lu_physics.hkx.writer import write_hkx  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="lu_physics_test_"))
FOLDERS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def bodies_of(result):
    return [b for pd in result.physics_data for s in pd.systems for b in s.rigid_bodies]


def export(name="out", **kw):
    path = TMP / f"{name}.hkx"
    assert bpy.ops.export_scene.hkx(filepath=str(path), export_scope="SCENE", **kw) == {"FINISHED"}
    r = read_hkx(path)
    assert r.success, r.error
    return r


def load(*bodies):
    """Write bodies, import the file into an empty scene; returns what was read."""
    path = TMP / "in.hkx"
    write_hkx(path, ParseResult(rigid_bodies=list(bodies)))
    clear()
    assert bpy.ops.import_scene.hkx(filepath=str(path)) == {"FINISHED"}
    return read_hkx(path)


def cube(shape_type, scale=(1, 1, 1), root=True, **kw):
    bpy.ops.mesh.primitive_cube_add(size=2, **kw)
    o = bpy.context.active_object
    o.scale = scale
    o.hkx.shape_type = shape_type
    o.hkx.is_rigid_body_root = root
    return o


# Differ between any two files, or say where something was in the file
IGNORED = {"data_offset", "shape_offset", "mopp_code_offset", "world_cinfo_offset", "object_offset"}


def differences(a, b, path=""):
    """Every field that differs, as (field path without indices, a, b)."""
    if dataclasses.is_dataclass(a) and type(a) is type(b):
        for f in dataclasses.fields(a):
            if f.name not in IGNORED:
                yield from differences(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            yield path + " count", len(a), len(b)
        for x, y in zip(a, b):
            yield from differences(x, y, path)
    elif a != b and not (a != a and b != b):
        yield path, a, b


class Shapes(unittest.TestCase):
    def setUp(self):
        clear()

    def vec(self, v, expected, places=4):
        for got, want in zip(v.xyz(), expected):
            self.assertAlmostEqual(got, want, places=places)

    def rotation(self, t, m):
        for col, c in zip((t.col0, t.col1, t.col2), m.col):
            self.vec(col, c)

    def test_unedited(self):
        box = lambda: ShapeInfo(type=ShapeType.Box, half_extents=Vec4(1, 2, 3, 0), radius=0.05)
        turned = Transform(Vec4(0, 1, 0, 0), Vec4(-1, 0, 0, 0), Vec4(0, 0, 1, 0), Vec4(10, 20, 30, 0))
        shapes = [
            box(),
            ShapeInfo(type=ShapeType.Sphere, radius=0.75),
            ShapeInfo(type=ShapeType.Capsule, radius=0.5, vertex_a=Vec4(0, 0, 0, 0.5), vertex_b=Vec4(0, 4, 0, 0.5)),
            ShapeInfo(type=ShapeType.Cylinder, radius=0.05, cyl_radius=2, vertex_a=Vec4(1, 0, 0, 0),
                      vertex_b=Vec4(1, 4, 0, 0), perpendicular1=Vec4(1, 0, 0, 0), perpendicular2=Vec4(0, 0, 1, 0)),
            ShapeInfo(type=ShapeType.ConvexTransform, radius=0.05, child_transform=turned, children=[box()]),
            ShapeInfo(type=ShapeType.Transform, child_transform=turned, children=[
                ShapeInfo(type=ShapeType.List, children=[box()], child_collision_filter_infos=[9])]),
            ShapeInfo(type=ShapeType.List, child_collision_filter_infos=list(range(12)), children=[
                ShapeInfo(type=ShapeType.ConvexTranslate, radius=0.05, translation=Vec4(i, 0, 0, 0), children=[box()])
                for i in range(12)]),
            ShapeInfo(type=ShapeType.Mopp, mopp_code=MoppCode(Vec4(1, 2, 3, 4), b"\x26\0\x10", 1), children=[
                ShapeInfo(type=ShapeType.ExtendedMesh, mesh_radius=0.05, triangles=[Triangle(0, 1, 2)],
                          plane_equations=[Vec4(), Vec4(1, 0, 0, 0), Vec4(0, 1, 0, 0)], children=[box()])]),
        ]
        bodies = []
        for i, s in enumerate(shapes):
            b = RigidBodyInfo(name=f"body{i}" if i else "", shape=s, quality_type=4, allowed_penetration_depth=0.1 * i,
                              collision_filter_info=0x90000001)
            b.material.friction, b.material.restitution = 1.5, 1.25
            b.motion.type = list(MotionType)[i]
            b.motion.inertia_and_mass_inv = Vec4(0.1, 0.2, 0.3, 0.7)
            ms = b.motion.motion_state
            ms.linear_damping, ms.angular_damping, ms.object_radius = 0.1, 0.05, 3.5
            ms.transform = dataclasses.replace(turned)
            bodies.append(b)
        original = load(*bodies)
        self.assertEqual(list(differences(original, export())), [])

    def test_scaled_cube(self):
        o = cube("BOX", (2, 4, 6), location=(1, 2, 3), rotation=(0.3, 0.2, 0.1))
        b, = bodies_of(export())
        self.assertEqual(b.shape.type, ShapeType.Box)
        self.vec(b.shape.half_extents, (2, 6, 4))
        t = b.motion.motion_state.transform
        turn = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))  # Blender's axes to the game's
        self.rotation(t, turn @ Euler((0.3, 0.2, 0.1)).to_matrix() @ turn.transposed())
        self.vec(t.translation, (1, 3, -2))
        self.assertEqual((b.material.response_type, b.motion.type, b.quality_type), (1, MotionType.Fixed, 0))

    def test_box_off_its_origin(self):
        o = cube("BOX", (2, 1, 1))
        for v in o.data.vertices:
            v.co.x += 3
        b, = bodies_of(export())
        self.assertEqual(b.shape.type, ShapeType.ConvexTranslate)
        self.vec(b.shape.translation, (6, 0, 0))
        self.vec(b.shape.children[0].half_extents, (2, 1, 1))

    def test_scaled_convex(self):
        cube("CONVEX", (3, 3, 3))
        b, = bodies_of(export())
        s = b.shape
        self.rotation(b.motion.motion_state.transform, Matrix.Identity(3))
        self.vec(s.aabb_half_extents, (3, 3, 3))
        self.assertEqual((s.num_vertices, len(s.plane_equations)), (8, 6))
        for p in s.plane_equations:
            self.assertAlmostEqual(p.w, -3, places=4)

    def test_scaled_and_mirrored_mesh(self):
        cube("MESH", (-1, 2, 3))
        s = bodies_of(export())[0].shape
        verts = [Vector(v.xyz()) for v in s.plane_equations]
        self.assertAlmostEqual(max(v.y for v in verts), 3, places=4)
        for t in s.triangles:
            a, b, c = verts[t.a], verts[t.b], verts[t.c]
            self.assertGreater((b - a).cross(c - a).dot(a + b + c), 0)

    def test_capsule_and_sphere(self):
        bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=2, rotation=(math.pi / 2, 0, 0))
        o = bpy.context.active_object
        o.scale = (0.5, 0.5, 3)
        o.hkx.shape_type, o.hkx.is_rigid_body_root = "CAPSULE", True
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1)
        o = bpy.context.active_object
        o.scale = (2, 2, 2)
        o.hkx.shape_type, o.hkx.is_rigid_body_root = "SPHERE", True
        shapes = {b.shape.type: b.shape for b in bodies_of(export())}
        self.vec(shapes[ShapeType.Capsule].vertex_a, (0, -3, 0))
        self.vec(shapes[ShapeType.Capsule].vertex_b, (0, 3, 0))
        self.assertAlmostEqual(shapes[ShapeType.Capsule].radius, 0.5, places=4)
        self.assertAlmostEqual(shapes[ShapeType.Sphere].radius, 2, places=4)

    def test_children(self):
        bpy.ops.object.empty_add()
        parent = bpy.context.active_object
        parent.hkx.shape_type, parent.hkx.is_rigid_body_root = "LIST", True
        kids = [cube("BOX", (1, 1, 3), False, location=(5, 0, 0), rotation=(math.pi / 4, 0, 0)),
                cube("BOX", (1, 2, 1), False, location=(-5, 0, 0)),
                cube("CONVEX", (2, 1, 1), False, rotation=(0, 0, 0.5)),
                cube("MESH", (2, 1, 1), False, location=(0, 0, 9))]
        for i, k in enumerate(kids):
            k.parent, k.name = parent, f"kid{i}"
        turned, moved, convex, mesh = bodies_of(export())[0].shape.children
        self.assertEqual([s.type.name for s in (turned, moved, convex, mesh)],
                         ["ConvexTransform", "ConvexTranslate", "ConvexTransform", "Transform"])
        self.rotation(turned.child_transform, Euler((math.pi / 4, 0, 0)).to_matrix())  # X is the same axis
        self.vec(turned.child_transform.translation, (5, 0, 0))
        self.vec(turned.children[0].half_extents, (1, 3, 1))
        self.vec(moved.translation, (-5, 0, 0))
        self.vec(moved.children[0].half_extents, (1, 1, 2))
        self.vec(convex.children[0].aabb_half_extents, (2, 1, 1))
        self.assertAlmostEqual(max(v.x for v in mesh.children[0].plane_equations), 2, places=4)

        # A scaled parent: its scale goes into every child, and no matrix holds any
        parent.scale = (2, 2, 2)
        b, = bodies_of(export())
        self.rotation(b.motion.motion_state.transform, Matrix.Identity(3))
        self.vec(b.shape.children[1].translation, (-10, 0, 0))
        self.vec(b.shape.children[0].children[0].half_extents, (2, 6, 2))
        parent.scale = (1, 1, 2)  # skews the turned box
        self.assertEqual(bodies_of(export())[0].shape.children[0].children[0].type, ShapeType.ConvexVertices)

    def test_edits_after_import(self):
        turned = Transform(Vec4(0, 1, 0, 0), Vec4(-1, 0, 0, 0), Vec4(0, 0, 1, 0), Vec4(1, 0, 0, 0))
        body = RigidBodyInfo(name="b", shape=ShapeInfo(
            type=ShapeType.ConvexTransform, radius=0.05, child_transform=turned,
            children=[ShapeInfo(type=ShapeType.Box, radius=0.05, half_extents=Vec4(1, 2, 3, 0))]))
        body.motion.type = MotionType.BoxInertia
        body.motion.inertia_and_mass_inv = Vec4(1, 2, 3, 0.5)
        body.motion.motion_state.transform.translation = Vec4(0, 5, 0, 0)
        load(body)
        root = next(o for o in bpy.data.objects if o.hkx.is_rigid_body_root)
        root.location.x += 7
        root.hkx.mass = 4
        b, = bodies_of(export())
        ms = b.motion.motion_state
        self.vec(ms.transform.translation, (7, 5, 0))
        self.vec(ms.center_of_mass_1, (7, 5, 0))
        self.rotation(ms.transform, Matrix.Identity(3))
        self.vec(b.shape.child_transform.translation, (1, 0, 0))
        self.vec(b.shape.child_transform.col0, (0, 1, 0))
        self.vec(b.motion.inertia_and_mass_inv, (0.5, 1, 1.5))
        self.assertAlmostEqual(b.motion.inertia_and_mass_inv.w, 0.25)
        root.children[0].scale.z *= 2
        self.vec(bodies_of(export())[0].shape.children[0].half_extents, (1, 2, 6))

    def test_other_shape_type_keeps_the_body(self):
        body = RigidBodyInfo(name="b", shape=ShapeInfo(type=ShapeType.Box, radius=0.05, half_extents=Vec4(1, 2, 3, 0)),
                             quality_type=4, allowed_penetration_depth=0.33)
        body.motion.type = MotionType.BoxInertia
        body.motion.inertia_and_mass_inv = Vec4(1, 2, 3, 0.5)
        body.motion.motion_state.linear_damping = 0.7
        body.motion.motion_state.transform.translation = Vec4(0, 5, 0, 0)
        load(body)
        root = next(o for o in bpy.data.objects if o.hkx.is_rigid_body_root)
        root.hkx.shape_type = "CONVEX"
        b, = bodies_of(export())
        self.assertEqual(b.shape.type, ShapeType.ConvexVertices)
        self.assertAlmostEqual(b.motion.motion_state.linear_damping, 0.7, places=5)
        self.assertEqual(b.quality_type, 4)
        self.assertAlmostEqual(b.allowed_penetration_depth, 0.33, places=5)
        self.vec(b.motion.inertia_and_mass_inv, (1, 2, 3))
        self.vec(b.motion.motion_state.transform.translation, (0, 5, 0))

    def test_objects_outside_the_scene_are_left_out(self):
        bpy.ops.object.empty_add()
        parent = bpy.context.active_object
        parent.hkx.shape_type, parent.hkx.is_rigid_body_root = "LIST", True
        kids = [cube("BOX", (1, 1, 1), False), cube("BOX", (2, 2, 2), False), cube("BOX", (3, 3, 3), False)]
        for k in kids:
            k.parent = parent
        for collection in list(kids[1].users_collection):
            collection.objects.unlink(kids[1])
        shapes = bodies_of(export())[0].shape.children
        self.assertEqual([round(s.half_extents.x) for s in shapes], [1, 3])

    def test_edited_mopp_drops_its_code(self):
        mesh = ShapeInfo(type=ShapeType.SimpleContainer, triangles=[Triangle(0, 1, 2)],
                         plane_equations=[Vec4(), Vec4(1, 0, 0, 0), Vec4(0, 1, 0, 0)])
        load(RigidBodyInfo(name="m", shape=ShapeInfo(
            type=ShapeType.Mopp, mopp_code=MoppCode(data=b"\x26"), children=[mesh])))
        next(o for o in bpy.data.objects if o.type == "MESH").data.vertices[1].co.x = 5
        s = bodies_of(export())[0].shape
        self.assertEqual(s.type, ShapeType.SimpleContainer)
        self.assertEqual(s.plane_equations[1].x, 5)

    def test_saved_blend(self):
        body = RigidBodyInfo(name="b", shape=ShapeInfo(type=ShapeType.Capsule, radius=0.5, vertex_b=Vec4(3, 4, 0, 0)))
        original = load(body)
        path = str(TMP / "saved.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        self.assertEqual(list(differences(original, export())), [])

    def test_up_is_up(self):
        """A tall box that stands on the ground of the game stands on Blender's."""
        body = RigidBodyInfo(name="b", shape=ShapeInfo(
            type=ShapeType.ConvexTranslate, radius=0.05, translation=Vec4(0, 5, 0, 0),
            children=[ShapeInfo(type=ShapeType.Box, half_extents=Vec4(1, 5, 2, 0))]))
        body.motion.motion_state.transform.translation = Vec4(10, 20, 30, 0)
        load(body)
        o = next(o for o in bpy.data.objects if o.type == "MESH")
        bpy.context.view_layer.update()
        points = [o.matrix_world @ v.co for v in o.data.vertices]
        for axis, (low, high) in enumerate(((9, 11), (-32, -28), (20, 30))):
            self.assertAlmostEqual(min(p[axis] for p in points), low, places=4)
            self.assertAlmostEqual(max(p[axis] for p in points), high, places=4)

        # An upright box made by hand below the imported body comes out upright too
        root = next(o for o in bpy.data.objects if o.hkx.is_rigid_body_root)
        new = cube("BOX", (1, 2, 4), False, location=(10, -30, 34))
        new.parent, new.matrix_parent_inverse = root, root.matrix_world.inverted()
        placed = bodies_of(export())[0].shape
        self.vec(placed.child_transform.translation, (0, 5, 0))
        s = placed.children[0]
        self.assertEqual(s.type, ShapeType.List)
        self.vec(s.children[0].half_extents, (1, 5, 2))
        self.vec(s.children[1].translation, (0, 9, 0))  # from the box's center, where the root stands
        self.vec(s.children[1].children[0].half_extents, (1, 4, 2))

        # Raised in Blender is raised in the game
        root.location.z += 3
        self.vec(bodies_of(export())[0].motion.motion_state.transform.translation, (10, 23, 30))

    def test_scene_of_version_1_0(self):
        """Its scenes are Y-up, and its imported objects lack the mark."""
        o = cube("BOX", (2, 4, 6), location=(1, 2, 3))
        b, = bodies_of(export(up_axis="Y"))
        self.vec(b.shape.half_extents, (2, 4, 6))
        self.vec(b.motion.motion_state.transform.translation, (1, 2, 3))

        from lu_physics.hkx.stored import pack, unpack
        from lu_physics.operators.placement import TO_GAME, flat, own_local
        body = RigidBodyInfo(name="b", shape=ShapeInfo(type=ShapeType.Box, radius=0.05, half_extents=Vec4(1, 2, 3, 0)))
        body.motion.motion_state.transform.translation = Vec4(4, 5, 6, 0)
        original = load(body)
        o = next(o for o in bpy.data.objects if o.hkx.is_rigid_body_root)
        o.matrix_basis = TO_GAME @ o.matrix_basis
        src, body_src = unpack(o.hkx.source), unpack(o.hkx.body_source)
        del src["upright"]
        body_src["world"] = flat(own_local(o))
        o.hkx.source, o.hkx.body_source = pack(src), pack(body_src)
        self.assertEqual(list(differences(original, export())), [])
        o.location.y += 1
        self.vec(bodies_of(export())[0].motion.motion_state.transform.translation, (4, 6, 6))


def drop_copied_bounds(shape):
    """The tagged reader also puts a convex shape's bounds in half_extents,
    which only boxes have."""
    if shape.type == ShapeType.ConvexVertices:
        shape.half_extents = Vec4()
    for child in shape.children:
        drop_copied_bounds(child)


def compare_folders():
    """Import and export every file unedited; print which fields differ."""
    counts, fields, examples = Counter(), Counter(), {}
    for path in sorted(p for f in FOLDERS for p in Path(f).rglob("*") if p.suffix.lower() == ".hkx"):
        a = read_hkx(path)
        if not a.success or not bodies_of(a):
            counts["no rigid bodies" if a.success else "unreadable"] += 1
            continue
        clear()
        try:
            bpy.ops.import_scene.hkx(filepath=str(path))
            b = export("corpus")
        except Exception as e:
            counts["failed"] += 1
            print("FAILED", path, str(e).strip().splitlines()[-1])
            continue
        # Always written as a 7.1 packfile; tagged files have no pointer size
        a.havok_version, a.file_version, a.pointer_size = b.havok_version, b.file_version, b.pointer_size
        for body in bodies_of(a):
            drop_copied_bounds(body.shape)
        diffs = list(differences(a, b))
        counts["bodies"] += len(bodies_of(a))
        counts["differ" if diffs else "identical"] += 1
        for field in {d[0] for d in diffs}:
            fields[field] += 1
            examples.setdefault(field, (path.name, next(d[1:] for d in diffs if d[0] == field)))
    print("FILES", dict(counts))
    for field, n in fields.most_common():
        print(f"  {field}: {n} files, e.g. {examples[field]}")


ok = unittest.main(module=__name__, argv=["blender_test"], exit=False).result.wasSuccessful()
if FOLDERS:
    compare_folders()
sys.stdout.flush()
os._exit(0 if ok else 1)
