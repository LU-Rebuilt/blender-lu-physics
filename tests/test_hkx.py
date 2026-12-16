"""Tests for the hkx package (no Blender needed): python -m unittest discover tests

Set LU_HKX_CORPUS to an hkx-corpus.tsv (md5, container, havok_version,
file_version, size, sd0, example_client_path, abs_path) to also read every
LU packfile in it and write its physics back."""

import csv
import os
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hkx import read_hkx  # noqa: E402
from hkx.types import *  # noqa: E402,F403
from hkx.writer import build_hkx, HkxWriteError  # noqa: E402
from hkx.hk_classes import (  # noqa: E402
    registry, float_to_ufloat8, ufloat8_to_float, half_to_float, float_to_half)


def _body(shape, name="body"):
    rb = RigidBodyInfo(name=name, shape=shape)
    rb.motion.type = MotionType.Fixed
    rb.material.friction = 0.25
    rb.motion.gravity_factor = 0.5
    rb.motion.motion_state.transform.translation = Vec4(4, 5, 6, 1)
    return rb


def _round_trip(*bodies):
    data = build_hkx(ParseResult(rigid_bodies=list(bodies)))
    r = read_hkx(data)
    assert r.success, r.error
    return data, r


class Layouts(unittest.TestCase):
    def test_versions(self):
        for v in ("Havok-4.5.0-r1", "Havok-5.1.0-r1", "Havok-6.5.0-r1", "Havok-7.0.0-r1", "Havok-7.1.0-r1"):
            self.assertIsNotNone(registry(v), v)
        self.assertIsNone(registry("Havok-2010.2.0-r1"))

    def test_offsets_differ_by_version(self):
        def off(v, path):
            reg = registry(v)
            return reg.member(reg.find("hkpRigidBody"), path).offset
        self.assertEqual([off(v, "material") for v in ("Havok-4.5.0-r1", "Havok-5.1.0-r1", "Havok-6.5.0-r1",
                                                       "Havok-7.1.0-r1")], [88, 128, 136, 140])
        self.assertEqual(off("Havok-7.1.0-r1", "motion.gravityFactor"), 0x1FE)
        # 4.5 names physics classes without the "p"
        self.assertEqual(registry("Havok-4.5.0-r1").find("hkpRigidBody").name, "hkRigidBody")
        self.assertEqual(registry("Havok-7.1.0-r1").find("hkpRigidBody").signature, 0xAA8C3B19)

    def test_encodings(self):
        self.assertEqual(float_to_half(1.0), 0x3F80)
        self.assertEqual(half_to_float(0x3F80), 1.0)
        self.assertAlmostEqual(ufloat8_to_float(127), 202.8, places=3)
        self.assertEqual(float_to_ufloat8(200.0), 127)
        self.assertEqual(float_to_ufloat8(0.001), 0)
        self.assertEqual(float_to_ufloat8(1e9), 255)
        for i in range(1, 256):
            self.assertEqual(float_to_ufloat8(ufloat8_to_float(i)), i)


class Writer(unittest.TestCase):
    def test_header_names_root_container(self):
        data, r = _round_trip(_body(ShapeInfo(type=ShapeType.Sphere, radius=1.0)))
        self.assertEqual(r.havok_version, "Havok-7.1.0-r1")
        contents_sec, contents_off, name_sec, name_off = struct.unpack_from("<4I", data, 0x18)
        self.assertEqual((contents_sec, contents_off, name_sec), (2, 0, 0))
        cn_start = struct.unpack_from("<I", data, 64 + 20)[0]
        self.assertEqual(data[cn_start + name_off:].split(b"\0")[0], b"hkRootLevelContainer")
        self.assertEqual(data[64 + 19], 0xFF)

    def test_rigid_body_round_trip(self):
        _, r = _round_trip(_body(ShapeInfo(type=ShapeType.Box, radius=0.05, half_extents=Vec4(1, 2, 3, 0)),
                                 name="crate\xe9"))
        rb = r.physics_data[0].systems[0].rigid_bodies[0]
        self.assertEqual(rb.name, "crate\xe9")
        self.assertEqual(rb.motion.type, MotionType.Fixed)
        self.assertAlmostEqual(rb.material.friction, 0.25)
        self.assertEqual(rb.motion.gravity_factor, 0.5)
        self.assertAlmostEqual(rb.motion.motion_state.max_linear_velocity, 202.8, places=3)
        self.assertEqual(rb.position.z, 6)
        self.assertEqual(rb.shape.type, ShapeType.Box)
        self.assertEqual(rb.shape.half_extents.y, 2)

    def test_collections_round_trip(self):
        box = ShapeInfo(type=ShapeType.Box, half_extents=Vec4(1, 1, 1, 0))
        mesh = ShapeInfo(type=ShapeType.SimpleContainer,
                         plane_equations=[Vec4(0, 0, 0, 0), Vec4(1, 0, 0, 0), Vec4(0, 1, 0, 0), Vec4(0, 0, 1, 0)],
                         triangles=[Triangle(0, 1, 2), Triangle(0, 2, 3)])
        cvs = ShapeInfo(type=ShapeType.ConvexVertices, radius=0.05, aabb_half_extents=Vec4(1, 1, 1, 0),
                        num_vertices=4, rotated_vertices=[FourTransposedPoints()], plane_equations=[Vec4(1, 0, 0, -1)])
        ems = ShapeInfo(type=ShapeType.ExtendedMesh, disable_welding=True, mesh_radius=0.05,
                        plane_equations=[Vec4(0, 0, 0, 0), Vec4(2, 0, 0, 0), Vec4(0, 2, 0, 0)],
                        triangles=[Triangle(0, 1, 2)], children=[cvs])
        rot = Transform(Vec4(0, 1, 0, 0), Vec4(-1, 0, 0, 0), Vec4(0, 0, 1, 0), Vec4(1, 2, 3, 0))
        tr = ShapeInfo(type=ShapeType.Transform, child_transform=rot, children=[box])
        lst = ShapeInfo(type=ShapeType.List, children=[box, mesh, ems, tr], child_collision_filter_infos=[7, 8, 9, 10])
        data, r = _round_trip(_body(lst))
        s = r.physics_data[0].systems[0].rigid_bodies[0].shape
        self.assertEqual(s.type, ShapeType.List)
        self.assertEqual(s.child_collision_filter_infos, [7, 8, 9, 10])
        self.assertEqual([c.class_name for c in s.children],
                         ["hkpBoxShape", "hkpSimpleMeshShape", "hkpStorageExtendedMeshShape", "hkpTransformShape"])
        self.assertEqual(len(s.children[1].triangles), 2)
        e = s.children[2]
        self.assertTrue(e.disable_welding)
        self.assertEqual(e.collection_type, 1)
        self.assertEqual((e.triangles[0].a, e.triangles[0].c), (0, 2))
        self.assertAlmostEqual(e.mesh_radius, 0.05)
        self.assertEqual([c.class_name for c in e.children], ["hkpConvexVerticesShape"])
        self.assertEqual(s.children[3].child_transform.translation.z, 3)

    def test_mopp(self):
        mesh = ShapeInfo(type=ShapeType.ExtendedMesh, plane_equations=[Vec4(), Vec4(1, 0, 0, 0), Vec4(0, 1, 0, 0)],
                         triangles=[Triangle(0, 1, 2)])
        bare = ShapeInfo(type=ShapeType.Mopp, children=[mesh])
        _, r = _round_trip(_body(bare))
        self.assertEqual(r.physics_data[0].systems[0].rigid_bodies[0].shape.class_name, "hkpStorageExtendedMeshShape")
        bare.mopp_code = MoppCode(offset=Vec4(-1, -2, -3, 4096), data=bytes([0x26, 0, 0x10, 0x20]), build_type=1)
        _, r = _round_trip(_body(bare))
        s = r.physics_data[0].systems[0].rigid_bodies[0].shape
        self.assertEqual(s.class_name, "hkpMoppBvTreeShape")
        self.assertEqual(s.mopp_code.data, bytes([0x26, 0, 0x10, 0x20]))
        self.assertEqual(s.mopp_code.offset.w, 4096)
        self.assertEqual(s.mopp_code.build_type, 1)

    def test_rejections(self):
        with self.assertRaises(HkxWriteError):
            build_hkx(ParseResult(rigid_bodies=[_body(ShapeInfo(type=ShapeType.Sphere))]), "Havok-6.5.0-r1")
        data = bytearray(build_hkx(ParseResult(rigid_bodies=[_body(ShapeInfo(type=ShapeType.Sphere))])))
        data[40:56] = b"Havok-2010.2.0-r1"[:16]
        r = read_hkx(bytes(data))
        self.assertFalse(r.success)
        self.assertIn("Unsupported Havok version", r.error)
        r = read_hkx(struct.pack("<II", 0xCAB00D1E, 0xD011FACE) + b"\0" * 64)
        self.assertFalse(r.success)
        self.assertIn("Tagged", r.error)


@unittest.skipUnless(os.environ.get("LU_HKX_CORPUS"), "set LU_HKX_CORPUS to an hkx-corpus.tsv")
class Corpus(unittest.TestCase):
    def test_every_packfile(self):
        failures = []
        for row in csv.DictReader(open(os.environ["LU_HKX_CORPUS"]), delimiter="\t"):
            if row["container"] != "packfile" or row["sd0"] == "1":
                continue
            r = read_hkx(Path(row["abs_path"]))
            if not r.success:
                failures.append((row["md5"], r.error))
                continue
            if r.physics_data or r.rigid_bodies:
                back = read_hkx(build_hkx(r))
                if not back.success:
                    failures.append((row["md5"], back.error))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
