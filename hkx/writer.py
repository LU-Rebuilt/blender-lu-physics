# HKX binary packfile writer: Havok-7.1.0-r1, file version 7, 32-bit,
# little-endian. Other versions are refused.
#
# Python port of lu-assets src/havok/writer/hkx_writer.cpp. Every object is
# laid out from the 1.10.64 client's 7.1 class table (hk_layouts.py) by member
# name, and filled the way LU's own 7.1 files are.

from __future__ import annotations

import math
import struct
from pathlib import Path

from .types import *
from .hk_classes import (
    registry, WRITE_VERSION, float_to_half, float_to_ufloat8,
    T_ARRAY, T_BOOL, T_CHAR, T_INT8, T_UINT8, T_INT16, T_UINT16, T_INT32, T_UINT32,
    T_ULONG, T_REAL, T_VECTOR4, T_QUATERNION, T_ENUM, T_FLAGS, T_ZERO, T_HALF, T_POINTER,
)

_DATA_SECTION = 2  # __classnames__, __types__, __data__
_INT_FMT = {T_BOOL: "B", T_CHAR: "b", T_INT8: "b", T_UINT8: "B", T_INT16: "h", T_UINT16: "H",
            T_INT32: "i", T_UINT32: "I", T_ULONG: "I", T_POINTER: "I"}


class HkxWriteError(ValueError):
    pass


def _quat_from_rotation(t: Transform) -> Quat:
    """The rotation of a Transform (columns col0..col2) as a quaternion, as
    LU's hkpTransformShape::rotation holds it."""
    m00, m10, m20 = t.col0.x, t.col0.y, t.col0.z
    m01, m11, m21 = t.col1.x, t.col1.y, t.col1.z
    m02, m12, m22 = t.col2.x, t.col2.y, t.col2.z
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        return Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1 + m00 - m11 - m22) * 2
        return Quat(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    if m11 > m22:
        s = math.sqrt(1 + m11 - m00 - m22) * 2
        return Quat((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    s = math.sqrt(1 + m22 - m00 - m11) * 2
    return Quat((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)


class _HkxWriter:
    def __init__(self):
        self.reg = registry(WRITE_VERSION)
        self.data = bytearray()
        self.classnames = bytearray()
        self.names: dict[str, int] = {}  # class -> offset of its name in __classnames__
        self.local: list[tuple[int, int]] = []
        self.glob: list[tuple[int, int]] = []
        self.virtual: list[tuple[int, str]] = []
        self.written_shapes: dict[int, int] = {}

    # --- data section --------------------------------------------------------

    def pos(self) -> int:
        return len(self.data)

    def pad(self, n: int = 16):
        self.data.extend(b"\x00" * (-len(self.data) % n))

    def _class_name(self, name: str) -> int:
        if name not in self.names:
            cls = self.reg.find(name)
            self.classnames += struct.pack("<I", cls.signature if cls else 0) + b"\x09"
            self.names[name] = len(self.classnames)
            self.classnames += name.encode("ascii") + b"\x00"
        return self.names[name]

    def new(self, class_name: str) -> int:
        """A zeroed object of the class, 16-byte aligned."""
        self.pad(16)
        at = self.pos()
        self._class_name(class_name)
        self.virtual.append((at, class_name))
        self.data.extend(b"\x00" * self.reg.find(class_name).size)
        return at

    def struct_at(self, class_name: str) -> int:
        """A zeroed struct (no virtual fixup), 16-byte aligned."""
        self.pad(16)
        at = self.pos()
        self.data.extend(b"\x00" * self.reg.find(class_name).size)
        return at

    def at(self, class_name: str, base: int, path: str) -> int:
        m = self.reg.member(self.reg.find(class_name), path)
        if m is None:
            raise HkxWriteError(f"{class_name} has no member {path} in {WRITE_VERSION}")
        return base + m.offset

    def set(self, class_name: str, base: int, path: str, value):
        """Write a member by its type in the 7.1 layout."""
        m = self.reg.member(self.reg.find(class_name), path)
        if m is None:
            raise HkxWriteError(f"{class_name} has no member {path} in {WRITE_VERSION}")
        at = base + m.offset
        t = m.subtype if m.type == T_ZERO else m.type
        if t in (T_ENUM, T_FLAGS):
            t = m.subtype
        if t == T_REAL:
            struct.pack_into("<f", self.data, at, value)
        elif t in (T_VECTOR4, T_QUATERNION):
            struct.pack_into("<4f", self.data, at, value.x, value.y, value.z, value.w)
        elif t == T_HALF:
            struct.pack_into("<H", self.data, at, float_to_half(value))
        elif m.size == 64:  # Transform
            for i, c in enumerate((value.col0, value.col1, value.col2, value.translation)):
                struct.pack_into("<4f", self.data, at + 16 * i, c.x, c.y, c.z, c.w)
        elif t in _INT_FMT:
            fmt = _INT_FMT[t]
            v = int(value)
            if fmt.islower():
                bits = struct.calcsize(fmt) * 8
                v = (v + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))
            else:
                v &= (1 << (struct.calcsize(fmt) * 8)) - 1
            struct.pack_into("<" + fmt, self.data, at, v)
        else:
            raise HkxWriteError(f"cannot write {class_name}.{path} (type {m.type})")

    def array(self, class_name: str, base: int, path: str, count: int) -> int:
        """Set an hkArray's size and capacity; returns the array's offset."""
        at = self.at(class_name, base, path)
        struct.pack_into("<III", self.data, at, 0, count, count | 0x80000000)
        return at

    def empty_arrays(self, class_name: str, base: int):
        """hkArrays LU's files leave empty still carry the DONT_DEALLOCATE flag."""
        for c in self.reg.chain(self.reg.find(class_name)):
            for m in c.members:
                if m.type == T_ARRAY:
                    struct.pack_into("<III", self.data, base + m.offset, 0, 0, 0x80000000)

    def string(self, slot: int, s: str):
        if s:
            self.local.append((slot, self.pos()))
            self.data += s.encode("latin-1", errors="replace") + b"\x00"

    def pointer_list(self, array_slot: int, targets: list[int]):
        """The data of an array of object pointers."""
        if targets:
            self.pad(16)
            self.local.append((array_slot, self.pos()))
            for t in targets:
                self.glob.append((self.pos(), t))
                self.data += b"\x00\x00\x00\x00"

    # --- shapes --------------------------------------------------------------

    def shape(self, s: ShapeInfo) -> int:
        if s.data_offset and s.data_offset in self.written_shapes:
            return self.written_shapes[s.data_offset]
        off = self._shape(s)
        if s.data_offset:
            self.written_shapes[s.data_offset] = off
        return off

    def _common(self, cn: str, at: int, s: ShapeInfo):
        self.set(cn, at, "userData", s.user_data)
        self.set(cn, at, "type", s.shape_type_enum)

    def _child_pointer(self, slot: int, s: ShapeInfo):
        if s.children:
            self.glob.append((slot, self.shape(s.children[0])))

    def _shape(self, s: ShapeInfo) -> int:
        t = s.type
        if t == ShapeType.SimpleContainer and s.class_name == "hkpStorageExtendedMeshShape":
            t = ShapeType.ExtendedMesh  # the reader hands these back as vertices + triangles

        if t == ShapeType.Mopp and (s.mopp_code is None or not s.mopp_code.data):
            # MOPP code cannot be built here: write the child in the tree's
            # place. Havok collides against the bare collection, only slower.
            if not s.children:
                raise HkxWriteError("hkpMoppBvTreeShape without MOPP code or child")
            return self.shape(s.children[0])

        if t == ShapeType.Box:
            cn = "hkpBoxShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
            self.set(cn, at, "halfExtents", s.half_extents)
        elif t == ShapeType.Sphere:
            cn = "hkpSphereShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
        elif t == ShapeType.Capsule:
            cn = "hkpCapsuleShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
            self.set(cn, at, "vertexA", s.vertex_a)
            self.set(cn, at, "vertexB", s.vertex_b)
        elif t == ShapeType.Cylinder:
            cn = "hkpCylinderShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
            self.set(cn, at, "cylRadius", s.cyl_radius)
            self.set(cn, at, "cylBaseRadiusFactorForHeightFieldCollisions", s.cyl_base_radius_factor)
            for k, v in (("vertexA", s.vertex_a), ("vertexB", s.vertex_b),
                         ("perpendicular1", s.perpendicular1), ("perpendicular2", s.perpendicular2)):
                self.set(cn, at, k, v)
        elif t == ShapeType.ConvexVertices:
            cn = "hkpConvexVerticesShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
            self.set(cn, at, "aabbHalfExtents", s.aabb_half_extents)
            self.set(cn, at, "aabbCenter", s.aabb_center)
            self.set(cn, at, "numVertices", s.num_vertices)
            rv = self.array(cn, at, "rotatedVertices", len(s.rotated_vertices))
            pe = self.array(cn, at, "planeEquations", len(s.plane_equations))
            if s.rotated_vertices:
                self.pad(16)
                self.local.append((rv, self.pos()))
                for f in s.rotated_vertices:  # FourVectors {x, y, z}
                    for v in (f.xs, f.ys, f.zs):
                        self.data += struct.pack("<4f", v.x, v.y, v.z, v.w)
            if s.plane_equations:
                self.pad(16)
                self.local.append((pe, self.pos()))
                for v in s.plane_equations:
                    self.data += struct.pack("<4f", v.x, v.y, v.z, v.w)
        elif t in (ShapeType.ConvexTransform, ShapeType.ConvexTranslate):
            cn = "hkpConvexTransformShape" if t == ShapeType.ConvexTransform else "hkpConvexTranslateShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "radius", s.radius)
            if t == ShapeType.ConvexTransform:
                self.set(cn, at, "transform", s.child_transform)
            else:
                self.set(cn, at, "translation", s.translation)
            self._child_pointer(self.at(cn, at, "childShape.childShape"), s)
        elif t == ShapeType.Transform:
            cn = "hkpTransformShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "rotation", _quat_from_rotation(s.child_transform))
            self.set(cn, at, "transform", s.child_transform)
            self._child_pointer(self.at(cn, at, "childShape.childShape"), s)
        elif t == ShapeType.Mopp:
            cn = "hkpMoppBvTreeShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "bvTreeType", 0)  # BVTREE_MOPP
            code = self.new("hkpMoppCode")
            self.set("hkpMoppCode", code, "info.offset", s.mopp_code.offset)
            self.set("hkpMoppCode", code, "buildType", s.mopp_code.build_type)
            data = self.array("hkpMoppCode", code, "data", len(s.mopp_code.data))
            self.pad(16)
            self.local.append((data, self.pos()))
            self.data += s.mopp_code.data
            self.glob.append((self.at(cn, at, "code"), code))
            self._child_pointer(self.at(cn, at, "child.childShape"), s)
        elif t == ShapeType.List:
            cn = "hkpListShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.set(cn, at, "disableWelding", s.disable_welding)
            self.set(cn, at, "collectionType", 0)  # COLLECTION_LIST
            self.set(cn, at, "flags", s.list_flags)
            self.set(cn, at, "numDisabledChildren", s.num_disabled_children)
            self.set(cn, at, "aabbHalfExtents", s.list_aabb_half_extents)
            self.set(cn, at, "aabbCenter", s.list_aabb_center)
            # enabledChildren[8]: every child enabled, as in LU's files
            struct.pack_into("<8I", self.data, self.at(cn, at, "enabledChildren"), *([0xFFFFFFFF] * 8))
            ci = self.array(cn, at, "childInfo", len(s.children))
            children = [self.shape(c) for c in s.children]
            if children:
                ec = "hkpListShapeChildInfo"
                size = self.reg.find(ec).size
                self.pad(16)
                first = self.pos()
                self.local.append((ci, first))
                self.data.extend(b"\x00" * size * len(children))
                for i, c in enumerate(children):
                    e = first + i * size
                    self.glob.append((self.at(ec, e, "shape"), c))
                    fi = s.child_collision_filter_infos[i] if i < len(s.child_collision_filter_infos) else 0
                    self.set(ec, e, "collisionFilterInfo", fi)
        elif t == ShapeType.SimpleContainer:
            cn = "hkpSimpleMeshShape"
            at = self.new(cn)
            self._common(cn, at, s)
            self.empty_arrays(cn, at)
            self.set(cn, at, "disableWelding", s.disable_welding)
            self.set(cn, at, "collectionType", 4)  # COLLECTION_SIMPLE_MESH
            self.set(cn, at, "radius", s.mesh_radius)
            self.set(cn, at, "weldingType", s.welding_type)
            va = self.array(cn, at, "vertices", len(s.plane_equations))
            ta = self.array(cn, at, "triangles", len(s.triangles))
            if s.plane_equations:
                self.pad(16)
                self.local.append((va, self.pos()))
                for v in s.plane_equations:
                    self.data += struct.pack("<4f", v.x, v.y, v.z, v.w)
            if s.triangles:
                # hkpSimpleMeshShape::Triangle {int a, b, c; uint16 weldingInfo} (16 bytes)
                self.pad(16)
                self.local.append((ta, self.pos()))
                for tri in s.triangles:
                    self.data += struct.pack("<iiiHH", tri.a, tri.b, tri.c, 0, 0)
        elif t == ShapeType.ExtendedMesh:
            at = self._extended_mesh(s)
        else:
            raise HkxWriteError(f"cannot write shape {s.class_name or t.name}")
        return at

    def _extended_mesh(self, s: ShapeInfo) -> int:
        """hkpStorageExtendedMeshShape as LU's 7.1 files hold it: one mesh
        storage with the vertices and 32-bit indices 16 bytes apart, one
        triangles subpart (also in embeddedTrianglesSubpart), per-triangle
        weldingInfo; convex children in one shapes subpart with an identity
        transform and an empty shape storage."""
        cn, tri_cn, shp_cn = ("hkpStorageExtendedMeshShape", "hkpExtendedMeshShapeTrianglesSubpart",
                              "hkpExtendedMeshShapeShapesSubpart")
        ms_cn, ss_cn = "hkpStorageExtendedMeshShapeMeshSubpartStorage", "hkpStorageExtendedMeshShapeShapeSubpartStorage"
        n_tris, n_verts, n_children = len(s.triangles), len(s.plane_equations), len(s.children)
        children = [self.shape(c) for c in s.children]

        mesh_store = shape_store = None
        if n_tris:
            mesh_store = self.new(ms_cn)
            self.empty_arrays(ms_cn, mesh_store)
            va = self.array(ms_cn, mesh_store, "vertices", n_verts)
            ia = self.array(ms_cn, mesh_store, "indices32", n_tris * 4)
            self.pad(16)
            self.local.append((va, self.pos()))
            for v in s.plane_equations:
                self.data += struct.pack("<4f", v.x, v.y, v.z, v.w)
            self.pad(16)
            self.local.append((ia, self.pos()))
            for tri in s.triangles:
                self.data += struct.pack("<4I", tri.a, tri.b, tri.c, 0)
        if n_children:
            shape_store = self.new(ss_cn)
            self.empty_arrays(ss_cn, shape_store)

        at = self.new(cn)
        self.empty_arrays(cn, at)
        self._common(cn, at, s)
        self.set(cn, at, "disableWelding", s.disable_welding)
        self.set(cn, at, "collectionType", 1)  # COLLECTION_EXTENDED_MESH

        def tri_subpart(base):
            self.set(tri_cn, base, "type", 0)                       # SUBPART_TRIANGLES
            self.set(tri_cn, base, "materialIndexStridingType", 1)  # MATERIAL_INDICES_INT8
            self.set(tri_cn, base, "numMaterials", 1)
            self.set(tri_cn, base, "numTriangleShapes", n_tris)
            self.set(tri_cn, base, "vertexStriding", 16)
            self.set(tri_cn, base, "numVertices", n_verts)
            self.set(tri_cn, base, "indexStriding", 16)
            self.set(tri_cn, base, "stridingType", 3)               # INDICES_INT32 (7.1 values)

        if n_tris:
            tri_subpart(self.at(cn, at, "embeddedTrianglesSubpart"))
        self.set(cn, at, "scaling", Vec4(1, 1, 1, 1))

        lo, hi = [1e30] * 3, [-1e30] * 3

        def grow(c, h):
            for i in range(3):
                lo[i] = min(lo[i], c[i] - h[i])
                hi[i] = max(hi[i], c[i] + h[i])
        for v in s.plane_equations:
            grow((v.x, v.y, v.z), (0, 0, 0))
        for c in s.children:
            h = c.aabb_half_extents if c.type == ShapeType.ConvexVertices else c.half_extents
            m = c.aabb_center if c.type == ShapeType.ConvexVertices else Vec4()
            grow((m.x, m.y, m.z), (h.x + c.radius, h.y + c.radius, h.z + c.radius))
        if lo[0] > hi[0]:
            lo, hi = [0.0] * 3, [0.0] * 3
        self.set(cn, at, "aabbHalfExtents", Vec4(*((hi[i] - lo[i]) * 0.5 for i in range(3)), 0))
        self.set(cn, at, "aabbCenter", Vec4(*((hi[i] + lo[i]) * 0.5 for i in range(3)), 1))
        self.set(cn, at, "numBitsForSubpartIndex", 12)
        self.set(cn, at, "weldingType", s.welding_type)
        self.set(cn, at, "cachedNumChildShapes", n_tris + n_children)
        self.set(cn, at, "triangleRadius", s.mesh_radius)

        tri_arr = self.array(cn, at, "trianglesSubparts", 1 if n_tris else 0)
        shp_arr = self.array(cn, at, "shapesSubparts", 1 if n_children else 0)
        weld_arr = self.array(cn, at, "weldingInfo", n_tris)
        ms_arr = self.array(cn, at, "meshstorage", 1 if n_tris else 0)
        ss_arr = self.array(cn, at, "shapestorage", 1 if n_children else 0)

        if n_tris:
            sub = self.struct_at(tri_cn)
            tri_subpart(sub)
            self.local.append((tri_arr, sub))
            self.pad(16)
            self.local.append((weld_arr, self.pos()))
            self.data.extend(b"\x00\x00" * n_tris)
        if n_children:
            sub = self.struct_at(shp_cn)
            self.local.append((shp_arr, sub))
            self.set(shp_cn, sub, "type", 1)                       # SUBPART_SHAPE
            self.set(shp_cn, sub, "materialIndexStridingType", 1)  # MATERIAL_INDICES_INT8
            self.set(shp_cn, sub, "numMaterials", 1)
            self.set(shp_cn, sub, "rotation", Quat(0, 0, 0, 1))
            self.pointer_list(self.array(shp_cn, sub, "childShapes", n_children), children)
        if n_tris:
            self.pointer_list(ms_arr, [mesh_store])
        if n_children:
            self.pointer_list(ss_arr, [shape_store])
        return at

    # --- rigid bodies and physics data ---------------------------------------

    def rigid_body(self, rb: RigidBodyInfo) -> int:
        cn = "hkpRigidBody"
        at = self.new(cn)
        S = lambda path, v: self.set(cn, at, path, v)
        S("userData", rb.user_data)
        S("collidable.shapeKey", rb.shape_key)
        S("collidable.broadPhaseHandle.collisionFilterInfo", rb.collision_filter_info)
        S("collidable.broadPhaseHandle.objectQualityType", rb.quality_type)
        S("collidable.allowedPenetrationDepth", rb.allowed_penetration_depth)
        # Saved members every LU 7.1 body holds the same value in (the entity's
        # defaults): broad-phase handle type 1 (an entity), SPU collision
        # callback filters 3 and 1, storageIndex 0xFFFF (none).
        S("collidable.broadPhaseHandle.type", 1)
        S("spuCollisionCallback.eventFilter", 3)
        S("spuCollisionCallback.userFilter", 1)
        S("storageIndex", 0xFFFF)

        S("material.responseType", rb.material.response_type)
        S("material.friction", rb.material.friction)
        S("material.restitution", rb.material.restitution)
        S("damageMultiplier", rb.damage_multiplier)
        S("contactPointCallbackDelay", rb.contact_point_callback_delay)
        S("autoRemoveLevel", rb.auto_remove_level)
        S("numShapeKeysInContactPointProperties", rb.num_shape_keys_in_cpp)
        S("responseModifierFlags", rb.response_modifier_flags)
        S("uid", rb.uid)

        m = rb.motion
        ms = m.motion_state
        S("motion.type", int(m.type))
        S("motion.deactivationIntegrateCounter", m.deactivation_integrate_counter)
        struct.pack_into("<2H", self.data, self.at(cn, at, "motion.deactivationNumInactiveFrames"),
                         *m.deactivation_num_inactive_frames)
        S("motion.motionState.transform", ms.transform)
        S("motion.motionState.sweptTransform.centerOfMass0", ms.center_of_mass_0)
        S("motion.motionState.sweptTransform.centerOfMass1", ms.center_of_mass_1)
        S("motion.motionState.sweptTransform.rotation0", ms.rotation_0)
        S("motion.motionState.sweptTransform.rotation1", ms.rotation_1)
        S("motion.motionState.sweptTransform.centerOfMassLocal", ms.center_of_mass_local)
        S("motion.motionState.deltaAngle", ms.delta_angle)
        S("motion.motionState.objectRadius", ms.object_radius)
        S("motion.motionState.linearDamping", ms.linear_damping)
        S("motion.motionState.angularDamping", ms.angular_damping)
        S("motion.motionState.maxLinearVelocity", float_to_ufloat8(ms.max_linear_velocity))
        S("motion.motionState.maxAngularVelocity", float_to_ufloat8(ms.max_angular_velocity))
        S("motion.motionState.deactivationClass", ms.deactivation_class)
        S("motion.inertiaAndMassInv", m.inertia_and_mass_inv)
        S("motion.linearVelocity", m.linear_velocity)
        S("motion.angularVelocity", m.angular_velocity)
        ref = self.at(cn, at, "motion.deactivationRefPosition")
        for i, v in enumerate(m.deactivation_ref_position):
            struct.pack_into("<4f", self.data, ref + 16 * i, v.x, v.y, v.z, v.w)
        S("motion.gravityFactor", m.gravity_factor)

        if rb.shape.type != ShapeType.Unknown:
            self.glob.append((self.at(cn, at, "collidable.shape"), self.shape(rb.shape)))
        self.string(self.at(cn, at, "name"), rb.name)
        return at

    def physics_system(self, sys: PhysicsSystemInfo) -> int:
        cn = "hkpPhysicsSystem"
        at = self.new(cn)
        self.empty_arrays(cn, at)
        self.set(cn, at, "userData", sys.user_data)
        self.set(cn, at, "active", sys.active)
        arr = self.array(cn, at, "rigidBodies", len(sys.rigid_bodies))
        bodies = [self.rigid_body(rb) for rb in sys.rigid_bodies]
        self.pointer_list(arr, bodies)
        self.string(self.at(cn, at, "name"), sys.name)
        return at

    def physics_data(self, pd: PhysicsDataInfo) -> int:
        cn = "hkpPhysicsData"
        at = self.new(cn)
        arr = self.array(cn, at, "systems", len(pd.systems))
        systems = [self.physics_system(s) for s in pd.systems]
        self.pointer_list(arr, systems)
        return at

    # --- file ----------------------------------------------------------------

    def build(self, result: ParseResult) -> bytes:
        if result.physics_data:
            pd = result.physics_data[0]
        elif result.rigid_bodies:
            pd = PhysicsDataInfo(systems=[PhysicsSystemInfo(active=True, rigid_bodies=result.rigid_bodies)])
        else:
            raise HkxWriteError("No physics objects to write")

        # hkRootLevelContainer first: the header names it as the contents
        # object, with one variant naming the hkpPhysicsData, as LU's
        # physics-only files do. Variants are {name, className, variant*}.
        rlc, nv = "hkRootLevelContainer", "hkRootLevelContainerNamedVariant"
        root = self.new(rlc)
        arr = self.array(rlc, root, "namedVariants", 1)
        entry = self.struct_at(nv)
        self.local.append((arr, entry))
        self.string(self.at(nv, entry, "name"), "hkpPhysicsData")
        self.string(self.at(nv, entry, "className"), "hkpPhysicsData")
        self.glob.append((self.at(nv, entry, "variant"), self.physics_data(pd)))

        self.classnames.extend(b"\x00" * (-len(self.classnames) % 16))
        self.pad(16)
        local = b"".join(struct.pack("<II", s, d) for s, d in sorted(self.local)) + b"\xff" * 8
        glob = b"".join(struct.pack("<III", s, _DATA_SECTION, d) for s, d in sorted(self.glob)) + b"\xff" * 12
        virt = b"".join(struct.pack("<III", a, 0, self.names[c]) for a, c in self.virtual) + b"\xff" * 12
        lf = len(self.data)
        gf = lf + len(local)
        vf = gf + len(glob)
        ex = vf + len(virt)

        cn_abs = 64 + 3 * 48
        data_abs = cn_abs + len(self.classnames)
        out = bytearray()
        out += struct.pack("<IIII", BINARY_MAGIC_0, BINARY_MAGIC_1, 0, 7)
        out += bytes((4, 1, 0, 1))  # pointer size, little endian, reuse padding, empty base class
        # 3 sections; the contents object and its class name. The client's
        # hkBinaryPackfileReader takes the object from section [0x18] at
        # [0x1C] and its class name from section [0x20] at [0x24].
        out += struct.pack("<IIIII", 3, _DATA_SECTION, root, 0, self.names[rlc])
        out += WRITE_VERSION.encode("ascii").ljust(15, b"\x00") + b"\xff"  # 0xFF last, like LU's files
        out += struct.pack("<IHH", 0xFFFFFFFF, 0xFFFF, 0xFFFF)  # flags, predicates: as LU's files

        def section(tag, start, a, b, c, d):
            # 19 name bytes and a 0xFF terminator, as LU's files
            out.extend(tag.encode("ascii").ljust(19, b"\x00") + b"\xff")
            out.extend(struct.pack("<7I", start, a, b, c, d, d, d))
        n = len(self.classnames)
        section("__classnames__", cn_abs, n, n, n, n)
        section("__types__", data_abs, 0, 0, 0, 0)
        section("__data__", data_abs, lf, gf, vf, ex)
        out += self.classnames + self.data + local + glob + virt
        return bytes(out)


def build_hkx(result: ParseResult, havok_version: str = WRITE_VERSION) -> bytes:
    """A ParseResult as Havok-7.1.0-r1 packfile bytes. Raises HkxWriteError
    for anything else, or for something it cannot write."""
    if havok_version != WRITE_VERSION:
        raise HkxWriteError(f"Only {WRITE_VERSION} packfiles can be written; asked for '{havok_version}'")
    return _HkxWriter().build(result)


def write_hkx(path: str | Path, result: ParseResult, havok_version: str = WRITE_VERSION,
              file_version: int = 7) -> bool:
    """Write a ParseResult as a Havok-7.1.0-r1 packfile. Raises HkxWriteError
    if it cannot be written that way."""
    if file_version != 7:
        raise HkxWriteError(f"Only packfile version 7 ({WRITE_VERSION}) can be written; asked for {file_version}")
    Path(path).write_bytes(build_hkx(result, havok_version))
    return True
