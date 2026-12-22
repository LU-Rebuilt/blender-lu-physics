# Havok tagged binary files (magic 0xCAB00D1E 0xD011FACE): physics only.
#
# Python port of lu-assets src/havok/reader/hkx_tagged_reader.cpp and
# hkx_tagged_convert.cpp. The stream is read with the rules of the LU
# client's own tagfile reader (legouniverse.exe 1.10.64: readClass 0x00620370,
# readBinaryValue 0x0061fdb0, _readArrayItems 0x0061f6b0):
#   - tag 1 file info (version 0), tag 2 class definitions, then one root
#     object (tag 3/4/6), after which the client stops reading;
#   - an object is a tag (3 object, 4 object that tag-5 back-references may
#     name, 5 back-reference into the tag-4 list, 6 null), a class index, a
#     bitfield of its members (parents' first) and the set members' values;
#   - struct members are nested objects (with a tag); arrays of structs are
#     stored member by member under one bitfield;
#   - vec4 arrays and tuples start with a component count (3 when every w is
#     0); single vec4/vec12/vec16 values are 4/12/16 floats;
#   - an array of structs with no class name starts with the class index.
# Members left out of the stream are zero: Havok writes only nonzero ones.
# Each LU tagged file's type table equals one client class table (7.1 for
# 1,103 of the 1,112 files, 7.0 for 8, 6.5 for one); that is the version
# reported. An object's "offset" fields hold its object id.

from __future__ import annotations

import struct
from typing import Optional

from .hk_classes import registry, SUPPORTED_VERSIONS, ufloat8_to_float, half_to_float
from .hk_layouts import LAYOUTS
from .types import (
    ParseResult, ShapeInfo, ShapeType, SHAPE_CLASS_MAP, RigidBodyInfo, MotionType,
    PhysicsSystemInfo, PhysicsDataInfo, Vec4, Quat, Transform, FourTransposedPoints,
    Triangle, MoppCode, motion_type,
)

_MAX_COUNT = 1 << 24
_MAX_DEPTH = 512


class TaggedError(Exception):
    pass


class _Obj:
    __slots__ = ("id", "type_name", "fields")

    def __init__(self, oid: int, type_name: str):
        self.id = oid
        self.type_name = type_name
        self.fields: dict = {}


class _Ref(int):
    """An object id (0 = null), told apart from int members."""


class _Bytes(bytes):
    pass


class _TaggedReader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0
        self.pool = ["", ""]
        self.types: list[dict] = []       # {name, parent, members, all}
        self.by_name: dict[str, int] = {}
        self.objects: list[_Obj] = []
        self.remembered: list[int] = []
        self.depth = 0

    # --- stream -------------------------------------------------------------

    def fail(self, msg: str):
        raise TaggedError(f"{msg} (at byte {self.p})")

    def need(self, n: int):
        if n > len(self.d) - self.p:
            self.fail("unexpected end of file")

    def byte(self) -> int:
        self.need(1)
        b = self.d[self.p]
        self.p += 1
        return b

    def varint(self) -> int:
        b = self.byte()
        neg = b & 1
        v = (b & 0x7E) >> 1
        shift = 6
        while b & 0x80:
            b = self.byte()
            v |= (b & 0x7F) << shift
            shift += 7
        if v > 0x7FFFFFFF:
            self.fail("varint out of range")
        return -v if neg else v

    def floats(self, n: int) -> list:
        self.need(4 * n)
        v = list(struct.unpack_from(f"<{n}f", self.d, self.p))
        self.p += 4 * n
        return v

    def string(self) -> str:
        n = self.varint()
        if n > 0:
            self.need(n)
            s = self.d[self.p:self.p + n].decode("latin-1")
            self.p += n
            self.pool.append(s)
            return s
        if -n >= len(self.pool):
            self.fail(f"string index {-n} not in the pool")
        return self.pool[-n]

    # --- classes ------------------------------------------------------------

    def read_class(self):
        name = self.string()
        self.varint()  # the class's version
        parent = self.varint()
        if not 0 <= parent <= len(self.types):
            self.fail(f"class {name} has parent index {parent}")
        count = self.varint()
        if not 0 <= count <= 4096:
            self.fail(f"class {name} has {count} members")
        members = []
        for _ in range(count):
            mname = self.string()
            mtype = self.varint() & 0xFF
            tup = self.varint() if mtype & 0x20 else 0
            cls = self.string() if (mtype & 0x0F) in (8, 9) else ""
            members.append((mname, mtype, tup, cls))
        all_members = (self.types[parent - 1]["all"] if parent else []) + members
        self.types.append({"name": name, "parent": parent, "members": members, "all": all_members})
        self.by_name[name] = len(self.types)

    # --- objects ------------------------------------------------------------

    def bitfield(self, n: int) -> list:
        nb = (n + 7) // 8
        self.need(nb)
        by = self.d[self.p:self.p + nb]
        self.p += nb
        return [(by[i >> 3] >> (i & 7)) & 1 for i in range(n)]

    def read_object(self, tag: Optional[int] = None) -> _Ref:
        if tag is None:
            tag = self.varint()
        if tag == 5:
            idx = self.varint()
            if not 0 <= idx < len(self.remembered):
                self.fail(f"back-reference {idx} to an object not yet read")
            return _Ref(self.remembered[idx])
        if tag == 6:
            return _Ref(0)
        if tag not in (3, 4):
            self.fail(f"object tag {tag} (expected 3, 4, 5 or 6)")
        ti = self.varint()
        if not 0 < ti <= len(self.types):
            self.fail(f"object of undefined class {ti}")
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            self.fail("objects nested too deeply")
        t = self.types[ti - 1]
        obj = _Obj(len(self.objects) + 1, t["name"])
        self.objects.append(obj)
        if tag == 4:
            self.remembered.append(obj.id)
        for m, bit in zip(t["all"], self.bitfield(len(t["all"]))):
            if bit:
                obj.fields[m[0]] = self.value(m)
        self.depth -= 1
        return _Ref(obj.id)

    def value(self, m):
        name, mtype, tup, cls = m
        base = mtype & 0x0F
        if mtype & 0x20:
            return self.items(base, cls, tup)
        if mtype & 0x10:
            n = self.varint()
            if not 0 <= n <= _MAX_COUNT:
                self.fail(f"array member {name} of {n} items")
            if base == 9 and not cls:
                ti = self.varint()
                if not 0 < ti <= len(self.types):
                    self.fail(f"struct array {name} of undefined class {ti}")
                cls = self.types[ti - 1]["name"]
            return self.items(base, cls, n)
        if base == 1:
            return self.byte()
        if base == 2:
            return self.varint()
        if base == 3:
            return self.floats(1)[0]
        if base in (4, 6, 7):
            return self.floats(base * 4 - 12)
        if base in (8, 9):
            return self.read_object()
        if base == 10:
            return self.string()
        if base == 0:
            return None
        self.fail(f"member {name} of type {mtype}, which the client cannot read")

    def items(self, base: int, cls: str, n: int):
        if base == 1:
            self.need(n)
            v = _Bytes(self.d[self.p:self.p + n])
            self.p += n
            return v
        if base == 2:
            return [self.varint() for _ in range(n)]
        if base == 3:
            return self.floats(n)
        if base == 4:
            comps = self.varint()
            if not 0 <= comps <= 4:
                self.fail(f"vector array with {comps} components")
            flat = self.floats(comps * n)
            return [flat[i * comps:(i + 1) * comps] + [0.0] * (4 - comps) for i in range(n)]
        if base in (6, 7):
            k = base * 4 - 12
            flat = self.floats(k * n)
            return [flat[i * k:(i + 1) * k] for i in range(n)]
        if base == 8:
            return [self.read_object() for _ in range(n)]
        if base == 9:
            ti = self.by_name.get(cls)
            if not ti:
                self.fail(f"struct array of undefined class '{cls}'")
            return self.struct_items(ti, n)
        if base == 10:
            return [self.string() for _ in range(n)]
        if base == 0:
            return []
        self.fail(f"array of type {base}, which the client cannot read")

    def struct_items(self, ti: int, n: int):
        t = self.types[ti - 1]
        bits = self.bitfield(len(t["all"]))
        first = len(self.objects) + 1
        elems = [_Obj(first + e, t["name"]) for e in range(n)]
        self.objects.extend(elems)
        for m, bit in zip(t["all"], bits):
            if not bit:
                continue
            name, mtype, tup, cls = m
            base = mtype & 0x0F
            if mtype & 0x20:
                for e in elems:
                    e.fields[name] = self.items(base, cls, tup)
                continue
            if mtype & 0x10:
                self.fail(f"array member {name} inside an array of structs, which the client cannot read")
            column = self.items(base, cls, n)
            for e, v in zip(elems, column):
                e.fields[name] = v
        return [_Ref(e.id) for e in elems]

    def parse(self):
        if len(self.d) < 8 or struct.unpack_from("<II", self.d, 0) != (0xCAB00D1E, 0xD011FACE):
            raise TaggedError("not a Havok tagged binary file (magic number mismatch)")
        self.p = 8
        while True:
            if self.p >= len(self.d):
                self.fail("file ends before its root object")
            tag = self.varint()
            if tag == 1:
                v = self.varint()
                if v != 0:
                    self.fail(f"unrecognised tagfile version {v}")
            elif tag == 2:
                self.read_class()
            elif tag in (3, 4, 6):
                self.read_object(tag)
                return
            else:
                self.fail(f"unexpected tag {tag} before the root object")

    def version(self) -> Optional[str]:
        """The client class table whose member lists equal this file's."""
        found = None
        for v in SUPPORTED_VERSIONS:
            layout = LAYOUTS[v]
            ok, any_known = True, False
            for t in self.types:
                c = layout.get(t["name"])
                if not c:
                    continue
                any_known = True
                parent = self.types[t["parent"] - 1]["name"] if t["parent"] else None
                if (c[0] or None) != parent or [m[0] for m in c[4]] != [m[0] for m in t["members"]]:
                    ok = False
                    break
            if ok and any_known:
                found = v
        return found


# --- conversion ----------------------------------------------------------------

class _Converter:
    def __init__(self, r: _TaggedReader, version: Optional[str]):
        self.objs = r.objects
        self.reg = registry(version) if version else None

    def obj(self, ref) -> Optional[_Obj]:
        if isinstance(ref, _Ref) and 0 < ref <= len(self.objs):
            return self.objs[ref - 1]
        return None

    def get(self, o: _Obj, path: str):
        cur = o
        parts = path.split(".")
        for i, p in enumerate(parts):
            if cur is None or p not in cur.fields:
                return None
            v = cur.fields[p]
            if i == len(parts) - 1:
                return v
            cur = self.obj(v)
        return None

    def int(self, o, path) -> int:
        v = self.get(o, path)
        return v if isinstance(v, int) and not isinstance(v, _Ref) else 0

    def real(self, o, path) -> float:
        v = self.get(o, path)
        if isinstance(v, float):
            return v
        if isinstance(v, int) and not isinstance(v, _Ref):
            return float(v)
        return 0.0

    def vec(self, o, path) -> Vec4:
        v = self.get(o, path)
        if isinstance(v, list) and v and isinstance(v[0], float):
            return Vec4(*(v[:4] + [0.0] * (4 - len(v[:4]))))
        return Vec4()

    def transform(self, o, path) -> Transform:
        v = self.get(o, path)
        if isinstance(v, list) and len(v) >= 16:
            return Transform(Vec4(*v[0:4]), Vec4(*v[4:8]), Vec4(*v[8:12]), Vec4(*v[12:16]))
        return Transform(Vec4(), Vec4(), Vec4(), Vec4())

    def ref(self, o, path) -> Optional[_Obj]:
        return self.obj(self.get(o, path))

    def refs(self, o, path) -> list:
        v = self.get(o, path)
        return [self.obj(x) for x in v] if isinstance(v, list) else []

    def ints(self, o, path) -> list:
        v = self.get(o, path)
        if isinstance(v, _Bytes):
            return list(v)
        return [x for x in v] if isinstance(v, list) else []

    def vecs(self, o, path) -> list:
        v = self.get(o, path)
        return [Vec4(*x[:4]) for x in v if isinstance(x, list)] if isinstance(v, list) else []

    def enum_name(self, o: _Obj, member: str, value: int) -> Optional[str]:
        if not self.reg:
            return None
        cls = self.reg.find(o.type_name)
        m = self.reg.member(cls, member) if cls else None
        return m.enum.get(value) if m and m.enum else None

    # shapes

    def shape(self, o: _Obj, depth: int = 0) -> ShapeInfo:
        info = ShapeInfo(class_name=o.type_name, data_offset=o.id)
        info.type = SHAPE_CLASS_MAP.get(o.type_name, ShapeType.Unknown)
        if info.type == ShapeType.Unknown or depth > 64:
            return info
        info.user_data = self.int(o, "userData") & 0xFFFFFFFF
        info.radius = self.real(o, "radius")
        info.disable_welding = self.int(o, "disableWelding") != 0
        info.collection_type = self.int(o, "collectionType")

        def child(c):
            if c is not None:
                info.children.append(self.shape(c, depth + 1))

        t = info.type
        if t == ShapeType.Box:
            info.half_extents = self.vec(o, "halfExtents")
        elif t == ShapeType.Capsule:
            info.vertex_a, info.vertex_b = self.vec(o, "vertexA"), self.vec(o, "vertexB")
        elif t == ShapeType.Cylinder:
            info.cyl_radius = self.real(o, "cylRadius")
            info.cyl_base_radius_factor = self.real(o, "cylBaseRadiusFactorForHeightFieldCollisions")
            info.vertex_a, info.vertex_b = self.vec(o, "vertexA"), self.vec(o, "vertexB")
            info.perpendicular1 = self.vec(o, "perpendicular1")
            info.perpendicular2 = self.vec(o, "perpendicular2")
        elif t == ShapeType.Triangle:
            info.plane_equations = [self.vec(o, "vertexA"), self.vec(o, "vertexB"), self.vec(o, "vertexC")]
            info.triangles = [Triangle(0, 1, 2)]
            info.num_vertices, info.num_triangles = 3, 1
        elif t == ShapeType.ConvexVertices:
            info.aabb_half_extents = self.vec(o, "aabbHalfExtents")
            info.aabb_center = self.vec(o, "aabbCenter")
            info.half_extents = info.aabb_half_extents
            info.num_vertices = self.int(o, "numVertices")
            for fv in self.refs(o, "rotatedVertices"):
                if fv is not None:
                    info.rotated_vertices.append(FourTransposedPoints(
                        self.vec(fv, "x"), self.vec(fv, "y"), self.vec(fv, "z")))
            info.plane_equations = self.vecs(o, "planeEquations")
        elif t in (ShapeType.ConvexTransform, ShapeType.Transform):
            child(self.ref(o, "childShape.childShape"))
            info.child_transform = self.transform(o, "transform")
        elif t == ShapeType.ConvexTranslate:
            child(self.ref(o, "childShape.childShape"))
            info.translation = self.vec(o, "translation")
        elif t == ShapeType.Mopp:
            code = self.ref(o, "code")
            if code is not None:
                info.mopp_code_offset = code.id
                data = self.get(code, "data")
                info.mopp_code = MoppCode(self.vec(code, "info.offset"),
                                          bytes(data) if isinstance(data, bytes) else b"",
                                          self.int(code, "buildType"))
            child(self.ref(o, "child.childShape"))
        elif t == ShapeType.List:
            info.list_flags = self.int(o, "flags")
            info.num_disabled_children = self.int(o, "numDisabledChildren")
            info.list_aabb_half_extents = self.vec(o, "aabbHalfExtents")
            info.list_aabb_center = self.vec(o, "aabbCenter")
            for ci in self.refs(o, "childInfo"):
                if ci is None:
                    continue
                child(self.ref(ci, "shape"))
                info.child_collision_filter_infos.append(self.int(ci, "collisionFilterInfo") & 0xFFFFFFFF)
        elif t == ShapeType.SimpleContainer:
            info.mesh_radius = self.real(o, "radius")
            info.welding_type = self.int(o, "weldingType")
            info.plane_equations = self.vecs(o, "vertices")
            info.num_vertices = len(info.plane_equations)
            for tr in self.refs(o, "triangles"):
                if tr is not None:
                    info.triangles.append(Triangle(self.int(tr, "a"), self.int(tr, "b"), self.int(tr, "c")))
            info.num_triangles = len(info.triangles)
        elif t == ShapeType.ExtendedMesh:
            self.extended_mesh(info, o)
        return info

    def extended_mesh(self, info: ShapeInfo, o: _Obj):
        storage = self.refs(o, "meshstorage")
        subparts = self.refs(o, "trianglesSubparts")
        if not subparts and len(storage) == 1:
            emb = self.ref(o, "embeddedTrianglesSubpart")
            if emb is not None:
                subparts = [emb]
        for s, st in enumerate(storage):
            if st is None:
                continue
            base = len(info.plane_equations)
            info.plane_equations.extend(self.vecs(st, "vertices"))
            num_tris, index_striding, striding = -1, 0, None
            if s < len(subparts) and subparts[s] is not None:
                sub = subparts[s]
                num_tris = self.int(sub, "numTriangleShapes")
                index_striding = self.int(sub, "indexStriding")
                striding = self.enum_name(sub, "stridingType", self.int(sub, "stridingType"))
            for name, width, item in (("indices16", 2, "INDICES_INT16"), ("indices32", 4, "INDICES_INT32"),
                                      ("indices8", 1, "INDICES_INT8")):
                if striding and striding != item:
                    continue
                idx = self.ints(st, name)
                if not idx:
                    continue
                step = index_striding // width if index_striding > 0 else (4 if width == 4 else 3)
                step = max(step, 3)
                n = len(idx) // step
                if num_tris >= 0:
                    n = min(n, num_tris)
                mask = (1 << (8 * width)) - 1
                for k in range(n):
                    info.triangles.append(Triangle((idx[k * step] & mask) + base, (idx[k * step + 1] & mask) + base,
                                                   (idx[k * step + 2] & mask) + base))
                break
        info.num_vertices = len(info.plane_equations)
        info.num_triangles = len(info.triangles)
        info.mesh_radius = self.real(o, "triangleRadius")
        shape_subs = self.refs(o, "shapesSubparts")
        for sp in shape_subs:
            if sp is not None:
                for c in self.refs(sp, "childShapes"):
                    if c is not None:
                        info.children.append(self.shape(c, 1))
        if not shape_subs:
            for st in self.refs(o, "shapestorage"):
                if st is not None:
                    for c in self.refs(st, "shapes"):
                        if c is not None:
                            info.children.append(self.shape(c, 1))
        if info.plane_equations:
            info.type = ShapeType.SimpleContainer

    # rigid bodies

    def rigid_body(self, o: _Obj) -> RigidBodyInfo:
        rb = RigidBodyInfo(data_offset=o.id)
        so = self.ref(o, "collidable.shape")
        if so is not None and SHAPE_CLASS_MAP.get(so.type_name):
            rb.shape_offset = so.id
            rb.shape = self.shape(so)
        rb.shape_key = self.int(o, "collidable.shapeKey") & 0xFFFFFFFF
        rb.user_data = self.int(o, "userData") & 0xFFFFFFFF
        rb.collision_filter_info = self.int(o, "collidable.broadPhaseHandle.collisionFilterInfo") & 0xFFFFFFFF
        rb.quality_type = self.int(o, "collidable.broadPhaseHandle.objectQualityType")
        rb.allowed_penetration_depth = self.real(o, "collidable.allowedPenetrationDepth")
        rb.material.response_type = self.int(o, "material.responseType")
        rb.material.friction = self.real(o, "material.friction")
        rb.material.restitution = self.real(o, "material.restitution")
        rb.friction, rb.restitution = rb.material.friction, rb.material.restitution
        rb.damage_multiplier = self.real(o, "damageMultiplier")
        rb.contact_point_callback_delay = self.int(
            o, "contactPointCallbackDelay" if "contactPointCallbackDelay" in o.fields else "processContactCallbackDelay")
        rb.auto_remove_level = self.int(o, "autoRemoveLevel")
        rb.num_shape_keys_in_cpp = self.int(
            o, "numShapeKeysInContactPointProperties" if "numShapeKeysInContactPointProperties" in o.fields
            else "numUserDatasInContactPointProperties")
        rb.response_modifier_flags = self.int(o, "responseModifierFlags")
        rb.uid = self.int(o, "uid") & 0xFFFFFFFF

        m = rb.motion
        cls = self.reg.find(o.type_name) if self.reg else None
        member = self.reg.member(cls, "motion.type") if cls else None
        m.type = motion_type(self.int(o, "motion.type"), member.enum if member else None)
        m.deactivation_integrate_counter = self.int(o, "motion.deactivationIntegrateCounter")
        frames = self.ints(o, "motion.deactivationNumInactiveFrames") + [0, 0]
        m.deactivation_num_inactive_frames = (frames[0] & 0xFFFF, frames[1] & 0xFFFF)
        ms = m.motion_state
        ms.transform = self.transform(o, "motion.motionState.transform")
        ms.center_of_mass_0 = self.vec(o, "motion.motionState.sweptTransform.centerOfMass0")
        ms.center_of_mass_1 = self.vec(o, "motion.motionState.sweptTransform.centerOfMass1")
        r0 = self.vec(o, "motion.motionState.sweptTransform.rotation0")
        r1 = self.vec(o, "motion.motionState.sweptTransform.rotation1")
        ms.rotation_0, ms.rotation_1 = Quat(r0.x, r0.y, r0.z, r0.w), Quat(r1.x, r1.y, r1.z, r1.w)
        ms.center_of_mass_local = self.vec(o, "motion.motionState.sweptTransform.centerOfMassLocal")
        ms.delta_angle = self.vec(o, "motion.motionState.deltaAngle")
        ms.object_radius = self.real(o, "motion.motionState.objectRadius")
        ms.linear_damping = self.real(o, "motion.motionState.linearDamping")
        ms.angular_damping = self.real(o, "motion.motionState.angularDamping")

        def velocity(path):
            v = self.get(o, path)
            if isinstance(v, int) and not isinstance(v, _Ref):
                return ufloat8_to_float(v & 0xFF)  # hkUFloat8
            return self.real(o, path)
        ms.max_linear_velocity = velocity("motion.motionState.maxLinearVelocity")
        ms.max_angular_velocity = velocity("motion.motionState.maxAngularVelocity")
        ms.deactivation_class = self.int(o, "motion.motionState.deactivationClass")
        rb.position = ms.transform.translation
        rb.rotation = ms.rotation_1
        m.inertia_and_mass_inv = self.vec(o, "motion.inertiaAndMassInv")
        m.linear_velocity = self.vec(o, "motion.linearVelocity")
        m.angular_velocity = self.vec(o, "motion.angularVelocity")
        refpos = self.vecs(o, "motion.deactivationRefPosition") + [Vec4(), Vec4()]
        m.deactivation_ref_position = (refpos[0], refpos[1])
        if m.inertia_and_mass_inv.w != 0:
            rb.mass = 1.0 / m.inertia_and_mass_inv.w
        half = self.ref(o, "motion.gravityFactor")
        if half is not None:  # an hkHalf struct (6.5)
            m.gravity_factor = half_to_float(self.int(half, "value") & 0xFFFF)
        else:
            m.gravity_factor = self.real(o, "motion.gravityFactor")
        name = self.get(o, "name")
        rb.name = name if isinstance(name, str) else ""
        return rb

    def physics_system(self, o: _Obj) -> PhysicsSystemInfo:
        sys = PhysicsSystemInfo()
        sys.rigid_bodies = [self.rigid_body(b) for b in self.refs(o, "rigidBodies") if b is not None]
        name = self.get(o, "name")
        sys.name = name if isinstance(name, str) else ""
        sys.user_data = self.int(o, "userData") & 0xFFFFFFFF
        sys.active = self.int(o, "active") != 0
        return sys

    def physics_data(self, o: _Obj) -> PhysicsDataInfo:
        pd = PhysicsDataInfo()
        wc = self.ref(o, "worldCinfo")
        pd.world_cinfo_offset = wc.id if wc else 0
        pd.systems = [self.physics_system(s) for s in self.refs(o, "systems") if s is not None]
        return pd


def read_tagged(data: bytes) -> ParseResult:
    result = ParseResult()
    r = _TaggedReader(data)
    try:
        r.parse()
    except TaggedError as e:
        result.error = f"Tagged HKX: {e}"
        return result
    version = r.version()
    result.havok_version = version or "(tagged binary format)"
    conv = _Converter(r, version)
    for o in r.objects:
        if o.type_name == "hkpPhysicsData":
            result.physics_data.append(conv.physics_data(o))
    if not result.physics_data:
        for o in r.objects:
            if o.type_name == "hkpRigidBody":
                result.rigid_bodies.append(conv.rigid_body(o))
    result.success = True
    return result
