# HKX binary packfile reader for every Havok version LEGO Universe uses
# (4.5.0-r1, 5.1.0-r1, 6.5.0-r1, 7.0.0-r1 and 7.1.0-r1; 32-bit, little-endian).
#
# Python port of the physics part of lu-assets
# src/havok/reader/hkx_binary_reader.cpp. Every member is looked up by name in
# the class layouts of the file's own Havok version (hk_classes.py), so the
# same code reads all five versions; members a version lacks keep their
# defaults. Other versions and other layout rules are rejected with an error.
# Tagged binary files are read by tagged.py.

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

from .types import *
from .tagged import read_tagged
from .hk_classes import (
    Field, Registry, registry, SUPPORTED_VERSIONS,
    T_ZERO, T_ARRAY, T_SIMPLEARRAY, T_HOMOGENEOUSARRAY, T_STRUCT, T_REAL, T_HALF,
    T_UINT8, SIGNED, half_to_float, ufloat8_to_float,
)

TAGGED_MAGIC_0 = 0xCAB00D1E
_MAX_SHAPE_DEPTH = 32


class _Array:
    __slots__ = ("data", "count", "stride", "element_class")

    def __init__(self, data=None, count=0, stride=0, element_class=None):
        self.data, self.count, self.stride, self.element_class = data, count, stride, element_class


class _HkxReader:
    """Reader state for one binary packfile."""

    def __init__(self, data: bytes):
        self.raw = data
        self.d: bytes = b""
        self.size = 0
        self.reg: Optional[Registry] = None
        self.local: dict[int, int] = {}
        self.glob: dict[int, int] = {}
        self.classes: dict[int, str] = {}  # object offset -> canonical class name
        self.class_defs: dict = {}          # object offset -> HkClass

    # --- container ---------------------------------------------------------

    def parse(self) -> ParseResult:
        result = ParseResult()
        raw = self.raw
        if len(raw) >= 4 and struct.unpack_from("<I", raw, 0)[0] == TAGGED_MAGIC_0:
            return read_tagged(raw)
        if len(raw) < 64:
            result.error = "File too small"
            return result
        magic0, magic1 = struct.unpack_from("<II", raw, 0)
        if (magic0, magic1) != (BINARY_MAGIC_0, BINARY_MAGIC_1):
            result.error = f"Not a binary packfile (magic: 0x{magic0:08X} 0x{magic1:08X})"
            return result

        file_version = struct.unpack_from("<I", raw, 12)[0]
        ptr_size, little, reuse_pad, empty_base = raw[16], raw[17], raw[18], raw[19]
        num_sections = struct.unpack_from("<I", raw, 20)[0]
        version = raw[40:56].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        result.havok_version = version
        result.file_version = file_version
        result.pointer_size = ptr_size

        if not 4 <= file_version <= 11:
            result.error = f"Unsupported packfile version: {file_version}"
            return result
        self.reg = registry(version)
        if self.reg is None:
            result.error = (f"Unsupported Havok version '{version}': class layouts are known for "
                            + ", ".join(v[6:] for v in SUPPORTED_VERSIONS))
            return result
        if (ptr_size, little, reuse_pad, empty_base) != (4, 1, 0, 1):
            result.error = (f"Unsupported packfile layout rules ({ptr_size}/{little}/{reuse_pad}/{empty_base}); "
                            "LU files use 4/1/0/1")
            return result

        sections = []
        for i in range(num_sections):
            b = 64 + i * 48
            if b + 48 > len(raw):
                break
            tag = raw[b:b + 19].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            sections.append((tag,) + struct.unpack_from("<6I", raw, b + 20))
        cn = next((s for s in sections if s[0] == "__classnames__"), None)
        ds = next((s for s in sections if s[0] == "__data__"), None)
        if cn is None or ds is None:
            result.error = "Missing __classnames__ or __data__ section"
            return result

        # __classnames__: [u32 signature][0x09][name\0]...
        names: dict[int, str] = {}
        start, end = cn[1], cn[1] + cn[2]
        p = start
        while p + 5 <= end and raw[p + 4] == 0x09 and struct.unpack_from("<I", raw, p)[0] != 0xFFFFFFFF:
            n_end = raw.index(b"\x00", p + 5)
            names[p + 5 - start] = raw[p + 5:n_end].decode("ascii", errors="replace")
            p = n_end + 1

        _, d_start, lf, gf, vf, ex, _imp = ds
        self.d = raw[d_start:d_start + ex]
        self.size = lf  # objects end where the local fixups start
        d = self.d
        for p in range(lf, gf - 7, 8):
            src, dst = struct.unpack_from("<II", d, p)
            if src != 0xFFFFFFFF:
                self.local[src] = dst
        for p in range(gf, vf - 11, 12):
            src, _sec, dst = struct.unpack_from("<III", d, p)
            if src != 0xFFFFFFFF:
                self.glob[src] = dst
        for p in range(vf, ex - 11, 12):
            off, _sec, name_off = struct.unpack_from("<III", d, p)
            if off == 0xFFFFFFFF or name_off not in names:
                continue
            cls = self.reg.find(names[name_off])
            # 4.5 names its physics classes without "p"; list them under the hkp name
            self.classes[off] = cls.canonical if cls else names[name_off]
            if cls:
                self.class_defs[off] = cls

        for off, name in sorted(self.classes.items()):
            if name == "hkpPhysicsData":
                result.physics_data.append(self._read_physics_data(off))
        if not result.physics_data:
            for off, name in sorted(self.classes.items()):
                if name == "hkpRigidBody":
                    result.rigid_bodies.append(self._read_rigid_body(off))
        result.success = True
        return result

    # --- member access -----------------------------------------------------

    def _field(self, obj: int, path: str) -> Optional[Field]:
        cls = self.class_defs.get(obj)
        return self._field_of(cls, obj, path) if cls else None

    def _field_of(self, cls, base: int, path: str) -> Optional[Field]:
        if cls is None:
            return None
        m = self.reg.member(cls, path)
        return Field(base + m.offset, m) if m else None

    def _fits(self, f: Optional[Field]) -> bool:
        return f is not None and f.at + f.member.size <= self.size

    def _ptr(self, at: int) -> Optional[int]:
        if at in self.glob:
            return self.glob[at]
        return self.local.get(at)

    def _int(self, f: Optional[Field], default: int = 0) -> int:
        if not self._fits(f):
            return default
        m = f.member
        t = m.subtype if m.type == T_ZERO else m.type
        width = m.size // max(1, m.c_array_size)
        fmt = {1: "b", 2: "h", 4: "i", 8: "q"}.get(width)
        if fmt is None:
            return default
        if t not in SIGNED:
            fmt = fmt.upper()
        return struct.unpack_from("<" + fmt, self.d, f.at)[0]

    def _real(self, f: Optional[Field], default: float = 0.0) -> float:
        if not self._fits(f):
            return default
        m = f.member
        if m.type == T_REAL:
            return struct.unpack_from("<f", self.d, f.at)[0]
        if m.type in (T_HALF, T_STRUCT):
            # hkHalf: a Half member from 7.0, a struct of one int16 in 6.5
            if m.size != 2:
                return default
            return half_to_float(struct.unpack_from("<H", self.d, f.at)[0])
        return float(self._int(f, int(default)))

    def _vec(self, f: Optional[Field], index: int = 0) -> Vec4:
        if f is None or f.member.size < (index + 1) * 16 or f.at + index * 16 + 16 > self.size:
            return Vec4()
        return Vec4(*struct.unpack_from("<4f", self.d, f.at + index * 16))

    def _quat(self, f: Optional[Field]) -> Quat:
        if not self._fits(f) or f.member.size < 16:
            return Quat()
        return Quat(*struct.unpack_from("<4f", self.d, f.at))

    def _transform_at(self, at: int) -> Transform:
        v = [Vec4(*struct.unpack_from("<4f", self.d, at + i * 16)) for i in range(4)]
        return Transform(v[0], v[1], v[2], v[3])

    def _transform(self, f: Optional[Field]) -> Transform:
        if not self._fits(f) or f.member.size < 64:
            return Transform()
        return self._transform_at(f.at)

    def _pointer(self, f: Optional[Field]) -> Optional[int]:
        return self._ptr(f.at) if self._fits(f) else None

    def _string(self, f: Optional[Field]) -> str:
        p = self._pointer(f)
        if p is None or p >= len(self.d):
            return ""
        end = self.d.find(b"\x00", p)
        # latin-1 keeps every byte, so names write back unchanged
        return self.d[p:end if end >= 0 else len(self.d)].decode("latin-1")

    def _array(self, f: Optional[Field]) -> _Array:
        a = _Array()
        if not self._fits(f):
            return a
        m = f.member
        if m.type in (T_ARRAY, T_SIMPLEARRAY):  # {data, size[, capacityAndFlags]}
            a.count = struct.unpack_from("<I", self.d, f.at + 4)[0]
            a.data = self.local.get(f.at) if a.count else None
            a.stride = self.reg.element_size(m)
            if m.subtype == T_STRUCT:
                a.element_class = self.reg.member_class(m)
        elif m.type == T_HOMOGENEOUSARRAY:  # {class, data, size}
            a.count = struct.unpack_from("<I", self.d, f.at + 8)[0]
            a.data = self.local.get(f.at + 4) if a.count else None
        if a.data is None or (a.stride and a.data + a.count * a.stride > self.size):
            a.count, a.data = 0, None
        return a

    def _pointers(self, a: _Array) -> list[int]:
        out = []
        if a.stride == 4:
            for i in range(a.count):
                p = self._ptr(a.data + i * 4)
                if p is not None:
                    out.append(p)
        return out

    def _vec_array(self, a: _Array) -> list[Vec4]:
        if a.stride != 16:
            return []
        return [Vec4(*struct.unpack_from("<4f", self.d, a.data + i * 16)) for i in range(a.count)]

    # --- shapes ------------------------------------------------------------

    def _read_shape(self, offset: int, depth: int = 0) -> ShapeInfo:
        info = ShapeInfo(data_offset=offset)
        if depth > _MAX_SHAPE_DEPTH:
            return info
        name = self.classes.get(offset)
        if name is None:
            return info
        info.class_name = name
        info.type = SHAPE_CLASS_MAP.get(name, ShapeType.Unknown)
        if info.type == ShapeType.Unknown or offset not in self.class_defs:
            return info
        F = lambda path: self._field(offset, path)

        info.user_data = self._int(F("userData"))
        info.shape_type_enum = self._int(F("type"))
        info.radius = self._real(F("radius"))
        # hkpShapeCollection (4.5/5.1 have no collectionType)
        if F("disableWelding"):
            info.disable_welding = self._int(F("disableWelding")) != 0
        if F("collectionType"):
            info.collection_type = self._int(F("collectionType"))

        def child(path):
            p = self._pointer(F(path))
            if p is not None:
                info.children.append(self._read_shape(p, depth + 1))

        t = info.type
        if t == ShapeType.Box:
            info.half_extents = self._vec(F("halfExtents"))
        elif t == ShapeType.Capsule:
            info.vertex_a = self._vec(F("vertexA"))
            info.vertex_b = self._vec(F("vertexB"))
        elif t == ShapeType.Cylinder:
            info.cyl_radius = self._real(F("cylRadius"))
            info.cyl_base_radius_factor = self._real(F("cylBaseRadiusFactorForHeightFieldCollisions"))
            info.vertex_a = self._vec(F("vertexA"))
            info.vertex_b = self._vec(F("vertexB"))
            info.perpendicular1 = self._vec(F("perpendicular1"))
            info.perpendicular2 = self._vec(F("perpendicular2"))
        elif t == ShapeType.Triangle:
            # hkpTriangleShape: exposed as a one-triangle mesh
            info.plane_equations = [self._vec(F("vertexA")), self._vec(F("vertexB")), self._vec(F("vertexC"))]
            info.triangles = [Triangle(0, 1, 2)]
            info.num_vertices, info.num_triangles = 3, 1
        elif t == ShapeType.ConvexVertices:
            info.aabb_half_extents = self._vec(F("aabbHalfExtents"))
            info.aabb_center = self._vec(F("aabbCenter"))
            info.num_vertices = self._int(F("numVertices"))
            rv = self._array(F("rotatedVertices"))  # FourVectors {x, y, z}, 48 bytes
            if rv.stride >= 48:
                for i in range(rv.count):
                    p = rv.data + i * rv.stride
                    info.rotated_vertices.append(FourTransposedPoints(
                        Vec4(*struct.unpack_from("<4f", self.d, p)),
                        Vec4(*struct.unpack_from("<4f", self.d, p + 16)),
                        Vec4(*struct.unpack_from("<4f", self.d, p + 32))))
            info.plane_equations = self._vec_array(self._array(F("planeEquations")))
        elif t in (ShapeType.ConvexTransform, ShapeType.Transform):
            # childShape is an embedded hkpSingleShapeContainer {vtable, childShape*}
            child("childShape.childShape")
            info.child_transform = self._transform(F("transform"))
        elif t == ShapeType.ConvexTranslate:
            child("childShape.childShape")
            info.translation = self._vec(F("translation"))
        elif t == ShapeType.Mopp:
            code = self._pointer(F("code"))
            info.mopp_code_offset = code or 0
            if code is not None and code in self.class_defs:
                # hkpMoppCode: info.offset at +16 and data at +32 in every version
                data = self._array(self._field(code, "data"))
                info.mopp_code = MoppCode(
                    offset=self._vec(self._field(code, "info.offset")),
                    data=bytes(self.d[data.data:data.data + data.count]) if data.stride == 1 else b"",
                    build_type=self._int(self._field(code, "buildType"), 2))
            child("child.childShape")
        elif t == ShapeType.List:
            info.list_flags = self._int(F("flags"))
            info.num_disabled_children = self._int(F("numDisabledChildren"))
            info.list_aabb_half_extents = self._vec(F("aabbHalfExtents"))
            info.list_aabb_center = self._vec(F("aabbCenter"))
            ci = self._array(F("childInfo"))
            for i in range(ci.count if ci.element_class else 0):
                e = ci.data + i * ci.stride
                p = self._pointer(self._field_of(ci.element_class, e, "shape"))
                if p is not None:
                    info.children.append(self._read_shape(p, depth + 1))
                info.child_collision_filter_infos.append(
                    self._int(self._field_of(ci.element_class, e, "collisionFilterInfo")))
        elif t == ShapeType.SimpleContainer:  # hkpSimpleMeshShape
            info.mesh_radius = info.radius
            info.welding_type = self._int(F("weldingType"))
            info.plane_equations = self._vec_array(self._array(F("vertices")))
            info.num_vertices = len(info.plane_equations)
            tr = self._array(F("triangles"))
            info.num_triangles = tr.count
            for i in range(tr.count if tr.element_class else 0):
                e = tr.data + i * tr.stride
                info.triangles.append(Triangle(*(self._int(self._field_of(tr.element_class, e, k)) for k in "abc")))
        elif t == ShapeType.ExtendedMesh:
            self._read_extended_mesh(info, offset)
        return info

    def _read_extended_mesh(self, info: ShapeInfo, offset: int):
        """hkpStorageExtendedMeshShape: triangles subpart i takes its vertices
        and indices from meshstorage[i]; stridingType (by item name, the values
        differ by version) picks the index array and indexStriding is the byte
        distance between triangles."""
        F = lambda path: self._field(offset, path)
        storage = self._array(F("meshstorage"))
        subs = self._array(F("trianglesSubparts"))
        sub_cls = subs.element_class
        if subs.count and not sub_cls:
            subs.count = 0
        if not subs.count:
            # From 6.5 a single subpart is kept in embeddedTrianglesSubpart
            emb = F("embeddedTrianglesSubpart")
            if emb and storage.count == 1:
                sub_cls = self.reg.member_class(emb.member)
                subs = _Array(emb.at, 1, sub_cls.size if sub_cls else 0, sub_cls)

        for s, st in enumerate(self._pointers(storage)):
            if st not in self.class_defs:
                continue
            base = len(info.plane_equations)
            info.plane_equations += self._vec_array(self._array(self._field(st, "vertices")))
            num_tris, index_striding, striding = -1, 0, None
            if s < subs.count and sub_cls:
                e = subs.data + s * subs.stride
                num_tris = self._int(self._field_of(sub_cls, e, "numTriangleShapes"), -1)
                index_striding = self._int(self._field_of(sub_cls, e, "indexStriding"))
                f = self._field_of(sub_cls, e, "stridingType")
                if f and f.member.enum:
                    striding = f.member.enum.get(self._int(f))
            for name, width, item in (("indices16", 2, "INDICES_INT16"), ("indices32", 4, "INDICES_INT32"),
                                      ("indices8", 1, "INDICES_INT8")):
                if striding and striding != item:
                    continue
                idx = self._array(self._field(st, name))
                if not idx.count or idx.stride != width:
                    continue
                step = index_striding // width if index_striding > 0 else (4 if width == 4 else 3)
                step = max(step, 3)
                n = idx.count // step
                if num_tris >= 0:
                    n = min(n, num_tris)
                fmt = "<" + {1: "B", 2: "H", 4: "I"}[width]
                at = lambda k: struct.unpack_from(fmt, self.d, idx.data + k * width)[0]
                for t in range(n):
                    info.triangles.append(Triangle(at(t * step) + base, at(t * step + 1) + base,
                                                   at(t * step + 2) + base))
                break

        info.num_vertices = len(info.plane_equations)
        info.num_triangles = len(info.triangles)
        info.mesh_radius = self._real(F("triangleRadius"))
        # Convex children: shapesSubparts[i].childShapes in every version; 6.5
        # also lists them in shapestorage[i].shapes (gone from 7.0). LU's shape
        # subparts all have the identity rotation and a zero translation.
        shape_subs = self._array(F("shapesSubparts"))
        for i in range(shape_subs.count if shape_subs.element_class else 0):
            e = shape_subs.data + i * shape_subs.stride
            for p in self._pointers(self._array(self._field_of(shape_subs.element_class, e, "childShapes"))):
                info.children.append(self._read_shape(p, 1))
        if not shape_subs.count:
            for st in self._pointers(self._array(F("shapestorage"))):
                for p in self._pointers(self._array(self._field(st, "shapes"))):
                    info.children.append(self._read_shape(p, 1))
        # Exposed as vertices + triangles, like an hkpSimpleMeshShape
        if info.plane_equations:
            info.type = ShapeType.SimpleContainer

    # --- rigid bodies and physics systems ----------------------------------

    def _read_rigid_body(self, offset: int) -> RigidBodyInfo:
        rb = RigidBodyInfo(data_offset=offset)
        if offset not in self.class_defs:
            return rb
        F = lambda path: self._field(offset, path)

        shape_off = self._pointer(F("collidable.shape"))
        if shape_off is not None and SHAPE_CLASS_MAP.get(self.classes.get(shape_off, "")):
            rb.shape_offset = shape_off
            rb.shape = self._read_shape(shape_off)
        rb.shape_key = self._int(F("collidable.shapeKey"), 0xFFFFFFFF)
        rb.user_data = self._int(F("userData"))
        rb.collision_filter_info = self._int(F("collidable.broadPhaseHandle.collisionFilterInfo"))
        rb.quality_type = self._int(F("collidable.broadPhaseHandle.objectQualityType"))
        rb.allowed_penetration_depth = self._real(F("collidable.allowedPenetrationDepth"))

        rb.material.response_type = self._int(F("material.responseType"))
        rb.material.friction = self._real(F("material.friction"), rb.material.friction)
        rb.material.restitution = self._real(F("material.restitution"), rb.material.restitution)
        rb.friction, rb.restitution = rb.material.friction, rb.material.restitution

        rb.damage_multiplier = self._real(F("damageMultiplier"), rb.damage_multiplier)
        # 7.1 renamed processContactCallbackDelay / numUserDatasInContactPointProperties
        f = F("contactPointCallbackDelay") or F("processContactCallbackDelay")
        if f:
            rb.contact_point_callback_delay = self._int(f)
        rb.auto_remove_level = self._int(F("autoRemoveLevel"))
        f = F("numShapeKeysInContactPointProperties") or F("numUserDatasInContactPointProperties")
        if f:
            rb.num_shape_keys_in_cpp = self._int(f)
        rb.response_modifier_flags = self._int(F("responseModifierFlags"))
        rb.uid = self._int(F("uid"), 0xFFFFFFFF)

        m = rb.motion
        try:
            m.type = MotionType(self._int(F("motion.type")))
        except ValueError:
            m.type = MotionType.Invalid
        m.deactivation_integrate_counter = self._int(F("motion.deactivationIntegrateCounter"))
        f = F("motion.deactivationNumInactiveFrames")
        if self._fits(f):
            a = struct.unpack_from("<H", self.d, f.at)[0]
            b = struct.unpack_from("<H", self.d, f.at + 2)[0] if f.member.size >= 4 else 0
            m.deactivation_num_inactive_frames = (a, b)

        ms = m.motion_state
        ms.transform = self._transform(F("motion.motionState.transform"))
        ms.center_of_mass_0 = self._vec(F("motion.motionState.sweptTransform.centerOfMass0"))
        ms.center_of_mass_1 = self._vec(F("motion.motionState.sweptTransform.centerOfMass1"))
        ms.rotation_0 = self._quat(F("motion.motionState.sweptTransform.rotation0"))
        ms.rotation_1 = self._quat(F("motion.motionState.sweptTransform.rotation1"))
        ms.center_of_mass_local = self._vec(F("motion.motionState.sweptTransform.centerOfMassLocal"))
        ms.delta_angle = self._vec(F("motion.motionState.deltaAngle"))
        ms.object_radius = self._real(F("motion.motionState.objectRadius"))
        ms.linear_damping = self._real(F("motion.motionState.linearDamping"))
        ms.angular_damping = self._real(F("motion.motionState.angularDamping"))

        def velocity(path):
            # a float in 4.5; from 5.1 an hkUFloat8 (uint8 member)
            f = F(path)
            if f and f.member.type == T_UINT8:
                return ufloat8_to_float(self._int(f))
            return self._real(f, 200.0)
        ms.max_linear_velocity = velocity("motion.motionState.maxLinearVelocity")
        ms.max_angular_velocity = velocity("motion.motionState.maxAngularVelocity")
        ms.deactivation_class = self._int(F("motion.motionState.deactivationClass"))
        rb.position = ms.transform.translation
        rb.rotation = ms.rotation_1

        m.inertia_and_mass_inv = self._vec(F("motion.inertiaAndMassInv"))
        m.linear_velocity = self._vec(F("motion.linearVelocity"))
        m.angular_velocity = self._vec(F("motion.angularVelocity"))
        f = F("motion.deactivationRefPosition")
        m.deactivation_ref_position = (self._vec(f, 0), self._vec(f, 1))
        if m.inertia_and_mass_inv.w != 0:
            rb.mass = 1.0 / m.inertia_and_mass_inv.w
        m.gravity_factor = self._real(F("motion.gravityFactor"), 1.0)  # 6.5+

        rb.name = self._string(F("name"))
        return rb

    def _read_physics_system(self, offset: int) -> PhysicsSystemInfo:
        sys = PhysicsSystemInfo()
        if offset not in self.class_defs:
            return sys
        for p in self._pointers(self._array(self._field(offset, "rigidBodies"))):
            sys.rigid_bodies.append(self._read_rigid_body(p))
        sys.name = self._string(self._field(offset, "name"))
        sys.user_data = self._int(self._field(offset, "userData"))
        sys.active = self._int(self._field(offset, "active"), 1) != 0
        return sys

    def _read_physics_data(self, offset: int) -> PhysicsDataInfo:
        pd = PhysicsDataInfo()
        if offset not in self.class_defs:
            return pd
        pd.world_cinfo_offset = self._pointer(self._field(offset, "worldCinfo")) or 0
        for p in self._pointers(self._array(self._field(offset, "systems"))):
            pd.systems.append(self._read_physics_system(p))
        return pd


def read_hkx(path_or_data) -> ParseResult:
    """Read an HKX binary packfile or tagged file from a file path or bytes."""
    if isinstance(path_or_data, (str, Path)):
        data = Path(path_or_data).read_bytes()
    else:
        data = bytes(path_or_data)
    return _HkxReader(data).parse()
