# HKX binary packfile reader (Havok 5.5/7.1, 32-bit, little-endian).
#
# Pure Python port of lu-assets/src/havok/reader/hkx_binary_reader.cpp.
# Reads physics shapes, rigid bodies, physics systems, physics data,
# and root level containers from the raw data section.
#
# Field offsets from Ghidra RE of legouniverse.exe Havok reflection metadata.

from __future__ import annotations

import struct
from pathlib import Path
from .types import *


# ============================================================================
# Binary field offsets — from hkx_binary_offsets.h
# ============================================================================

# hkpShape
OFF_SHAPE_USERDATA = 8
OFF_SHAPE_TYPE = 12
OFF_CONVEX_RADIUS = 16

# hkpBoxShape
OFF_BOX_HALF_EXTENTS = 32

# hkpCapsuleShape
OFF_CAPSULE_VERTEX_A = 32
OFF_CAPSULE_VERTEX_B = 48

# hkpCylinderShape
OFF_CYL_RADIUS = 20
OFF_CYL_BASE_FACTOR = 24
OFF_CYL_VERTEX_A = 32
OFF_CYL_VERTEX_B = 48
OFF_CYL_PERP1 = 64
OFF_CYL_PERP2 = 80

# hkpConvexVerticesShape
OFF_CVS_AABB_HALF = 32
OFF_CVS_AABB_CENTER = 48
OFF_CVS_ROT_VERTS = 64
OFF_CVS_NUM_VERTS = 76

def off_cvs_plane_equations(ver: int) -> int:
    return 84 if ver >= 7 else 80

def off_cvs_connectivity(ver: int) -> int:
    return 96 if ver >= 7 else 92

# hkpConvexTransformShapeBase
OFF_CTSB_CHILD = 24
OFF_CTS_TRANSFORM = 32
OFF_CTRS_TRANSLATION = 32

# hkpMoppBvTreeShape
OFF_MOPP_CODE = 20
OFF_MOPP_CHILD = 52

# hkpShapeCollection
OFF_SC_DISABLE_WELDING = 16
OFF_SC_COLLECTION_TYPE = 17

# hkpListShape
OFF_LIST_CHILD_INFO = 24
OFF_LIST_FLAGS = 36
OFF_LIST_NUM_DISABLED = 38
OFF_LIST_AABB_HALF = 48
OFF_LIST_AABB_CENTER = 64

# hkpTransformShape
OFF_TS_CHILD = 20
OFF_TS_TRANSFORM = 48

# hkpSimpleMeshShape
OFF_SM_VERTICES = 24
OFF_SM_TRIANGLES = 36
OFF_SM_MATERIAL_INDICES = 48
OFF_SM_RADIUS = 60
OFF_SM_WELDING_TYPE = 64

# hkpPhysicsData
OFF_PD_WORLD_CINFO = 8
OFF_PD_SYSTEMS = 12

# hkpPhysicsSystem
OFF_PS_RIGID_BODIES = 8
OFF_PS_CONSTRAINTS = 20
OFF_PS_ACTIONS = 32
OFF_PS_PHANTOMS = 44
OFF_PS_NAME = 56
OFF_PS_USER_DATA = 60
OFF_PS_ACTIVE = 64

# hkpRigidBody (0x220 bytes total)
OFF_RB_USER_DATA = 0x0C
OFF_RB_SHAPE = 0x10
OFF_RB_SHAPE_KEY = 0x14
OFF_RB_QUALITY_TYPE = 0x2A
OFF_RB_COLL_FILTER = 0x2C
OFF_RB_ALLOWED_PEN = 0x5C
OFF_RB_NAME = 0x74
OFF_RB_RESPONSE_TYPE = 0x8C
OFF_RB_FRICTION = 0x90
OFF_RB_RESTITUTION = 0x94
OFF_RB_DAMAGE_MULT = 0x9C
OFF_RB_CONTACT_CB = 0xAA
OFF_RB_AUTO_REMOVE = 0xD0
OFF_RB_NUM_SK_CPP = 0xD1
OFF_RB_RESP_MOD = 0xD2
OFF_RB_UID = 0xD4
OFF_RB_MOTION_TYPE = 0xE8
OFF_RB_DEACT_COUNTER = 0xE9
OFF_RB_DEACT_FRAMES = 0xEA
OFF_RB_TRANSFORM = 0xF0
OFF_RB_COM0 = 0x130
OFF_RB_COM1 = 0x140
OFF_RB_ROT0 = 0x150
OFF_RB_ROT1 = 0x160
OFF_RB_COM_LOCAL = 0x170
OFF_RB_DELTA_ANGLE = 0x180
OFF_RB_OBJ_RADIUS = 0x190
OFF_RB_LIN_DAMP = 0x194
OFF_RB_ANG_DAMP = 0x198
OFF_RB_MAX_LIN_VEL = 0x19C
OFF_RB_MAX_ANG_VEL = 0x19D
OFF_RB_DEACT_CLASS = 0x19E
OFF_RB_INERTIA = 0x1A0
OFF_RB_LIN_VEL = 0x1B0
OFF_RB_ANG_VEL = 0x1C0
OFF_RB_DEACT_REF = 0x1D0
OFF_RB_GRAVITY = 0x1FE
OFF_RB_TOTAL = 0x220


# ============================================================================
# Reader
# ============================================================================

def _u8(data: bytes, off: int) -> int:
    return data[off]

def _i8(data: bytes, off: int) -> int:
    return struct.unpack_from("<b", data, off)[0]

def _u16(data: bytes, off: int) -> int:
    return struct.unpack_from("<H", data, off)[0]

def _i16(data: bytes, off: int) -> int:
    return struct.unpack_from("<h", data, off)[0]

def _u32(data: bytes, off: int) -> int:
    return struct.unpack_from("<I", data, off)[0]

def _f32(data: bytes, off: int) -> float:
    return struct.unpack_from("<f", data, off)[0]

def _vec4(data: bytes, off: int) -> Vec4:
    x, y, z, w = struct.unpack_from("<4f", data, off)
    return Vec4(x, y, z, w)

def _quat(data: bytes, off: int) -> Quat:
    x, y, z, w = struct.unpack_from("<4f", data, off)
    return Quat(x, y, z, w)

def _transform(data: bytes, off: int) -> Transform:
    return Transform(
        col0=_vec4(data, off),
        col1=_vec4(data, off + 16),
        col2=_vec4(data, off + 32),
        translation=_vec4(data, off + 48),
    )


class _HkxReader:
    """Internal reader state for a single HKX binary packfile."""

    def __init__(self, data: bytes):
        self.raw = data
        self.data_section: bytes = b""
        self.data_size: int = 0
        self.file_version: int = 0
        self.havok_version: str = ""

        # Fixup tables (populated during header parsing)
        self.local_fixups: dict[int, int] = {}   # src_offset -> dst_offset
        self.global_fixups: dict[int, int] = {}   # src_offset -> dst_offset (in data section)
        self.object_classes: dict[int, str] = {}  # data_offset -> class_name

    def parse(self) -> ParseResult:
        result = ParseResult()

        if len(self.raw) < 64:
            result.error = "File too small"
            return result

        magic0 = _u32(self.raw, 0)
        magic1 = _u32(self.raw, 4)
        if magic0 != BINARY_MAGIC_0 or magic1 != BINARY_MAGIC_1:
            result.error = f"Not a binary packfile (magic: 0x{magic0:08X} 0x{magic1:08X})"
            return result

        self.file_version = _u32(self.raw, 12)
        if self.file_version not in (5, 7, 8, 11):
            result.error = f"Unsupported packfile version: {self.file_version}"
            return result

        pointer_size = _u8(self.raw, 16)
        num_sections = _u32(self.raw, 20)
        self.havok_version = self.raw[36:52].split(b"\x00", 1)[0].decode("ascii", errors="replace")

        result.havok_version = self.havok_version
        result.file_version = self.file_version
        result.pointer_size = pointer_size

        if num_sections < 2:
            result.error = "Not enough sections"
            return result

        # Parse section headers (each 48 bytes, starting at offset 64)
        sections = []
        for i in range(min(num_sections, 4)):
            base = 64 + i * 48
            tag = self.raw[base:base + 20].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            abs_start = _u32(self.raw, base + 20)
            local_off = _u32(self.raw, base + 24)
            global_off = _u32(self.raw, base + 28)
            virtual_off = _u32(self.raw, base + 32)
            exports_off = _u32(self.raw, base + 36)
            sections.append({
                "tag": tag, "abs_start": abs_start,
                "local": local_off, "global": global_off,
                "virtual": virtual_off, "exports": exports_off,
            })

        # Find classnames and data sections
        cn_sec = None
        data_sec = None
        for s in sections:
            if "classnames" in s["tag"]:
                cn_sec = s
            elif "data" in s["tag"]:
                data_sec = s

        if cn_sec is None or data_sec is None:
            result.error = "Missing classnames or data section"
            return result

        # Parse classnames
        cn_data = self.raw[cn_sec["abs_start"]:]
        cn_end = cn_sec["local"]  # local fixups offset marks end of class entries
        classnames: dict[int, tuple[int, str]] = {}  # offset_of_name -> (signature, name)
        pos = 0
        while pos + 5 < cn_end and pos + 5 < len(cn_data):
            sig = _u32(cn_data, pos)
            if sig == 0xFFFFFFFF:
                break
            sep = cn_data[pos + 4]
            if sep != 0x09:
                break
            name_start = pos + 5
            name_end = cn_data.index(b"\x00", name_start)
            name = cn_data[name_start:name_end].decode("ascii", errors="replace")
            classnames[name_start] = (sig, name)
            pos = name_end + 1

        # Extract data section
        ds_start = data_sec["abs_start"]
        self.data_section = self.raw[ds_start:]
        self.data_size = data_sec["local"]  # object data ends at local fixups

        # Parse local fixups
        lf_start = data_sec["local"]
        lf_end = data_sec["global"]
        pos = lf_start
        while pos + 8 <= lf_end and pos + 8 <= len(self.data_section):
            src = _u32(self.data_section, pos)
            dst = _u32(self.data_section, pos + 4)
            if src == 0xFFFFFFFF:
                break
            self.local_fixups[src] = dst
            pos += 8

        # Parse global fixups
        gf_start = data_sec["global"]
        gf_end = data_sec["virtual"]
        pos = gf_start
        while pos + 12 <= gf_end and pos + 12 <= len(self.data_section):
            src = _u32(self.data_section, pos)
            dst_sec = _u32(self.data_section, pos + 4)
            dst = _u32(self.data_section, pos + 8)
            if src == 0xFFFFFFFF:
                break
            if dst_sec == (len(sections) - 1):  # data section index
                self.global_fixups[src] = dst
            pos += 12

        # Parse virtual fixups
        vf_start = data_sec["virtual"]
        vf_end = data_sec["exports"]
        pos = vf_start
        while pos + 12 <= vf_end and pos + 12 <= len(self.data_section):
            data_off = _u32(self.data_section, pos)
            cn_sec_idx = _u32(self.data_section, pos + 4)
            cn_off = _u32(self.data_section, pos + 8)
            if data_off == 0xFFFFFFFF:
                break
            if cn_off in classnames:
                self.object_classes[data_off] = classnames[cn_off][1]
            pos += 12

        # Extract physics hierarchy
        self._extract_physics(result)

        result.success = True
        return result

    def _resolve_ptr(self, offset: int) -> int | None:
        """Resolve a pointer via global fixup, then local fixup."""
        if offset in self.global_fixups:
            return self.global_fixups[offset]
        if offset in self.local_fixups:
            return self.local_fixups[offset]
        return None

    def _resolve_local(self, offset: int) -> int | None:
        return self.local_fixups.get(offset)

    def _classify_shape(self, class_name: str) -> ShapeType:
        return SHAPE_CLASS_MAP.get(class_name, ShapeType.Unknown)

    # --- Shape reading ---

    def _read_shape(self, offset: int, depth: int = 0) -> ShapeInfo:
        info = ShapeInfo(data_offset=offset)
        if depth > 10 or offset >= self.data_size:
            return info

        class_name = self.object_classes.get(offset)
        if class_name is None:
            return info

        info.class_name = class_name
        info.type = self._classify_shape(class_name)
        if info.type == ShapeType.Unknown:
            return info

        d = self.data_section
        remaining = self.data_size - offset

        # Common fields
        if remaining >= 16:
            info.user_data = _u32(d, offset + OFF_SHAPE_USERDATA)
            info.shape_type_enum = _u32(d, offset + OFF_SHAPE_TYPE)
        if remaining >= 20:
            info.radius = _f32(d, offset + OFF_CONVEX_RADIUS)

        if info.type == ShapeType.Box:
            if remaining >= OFF_BOX_HALF_EXTENTS + 16:
                info.half_extents = _vec4(d, offset + OFF_BOX_HALF_EXTENTS)

        elif info.type == ShapeType.Sphere:
            pass  # radius already read

        elif info.type == ShapeType.Capsule:
            if remaining >= OFF_CAPSULE_VERTEX_B + 16:
                info.vertex_a = _vec4(d, offset + OFF_CAPSULE_VERTEX_A)
                info.vertex_b = _vec4(d, offset + OFF_CAPSULE_VERTEX_B)

        elif info.type == ShapeType.Cylinder:
            if remaining >= OFF_CYL_PERP2 + 16:
                info.cyl_radius = _f32(d, offset + OFF_CYL_RADIUS)
                info.cyl_base_radius_factor = _f32(d, offset + OFF_CYL_BASE_FACTOR)
                info.vertex_a = _vec4(d, offset + OFF_CYL_VERTEX_A)
                info.vertex_b = _vec4(d, offset + OFF_CYL_VERTEX_B)
                info.perpendicular1 = _vec4(d, offset + OFF_CYL_PERP1)
                info.perpendicular2 = _vec4(d, offset + OFF_CYL_PERP2)

        elif info.type == ShapeType.ConvexVertices:
            pe_off = off_cvs_plane_equations(self.file_version)
            cn_off = off_cvs_connectivity(self.file_version)
            if remaining >= cn_off + 4:
                info.aabb_half_extents = _vec4(d, offset + OFF_CVS_AABB_HALF)
                info.aabb_center = _vec4(d, offset + OFF_CVS_AABB_CENTER)
                info.num_vertices = _u32(d, offset + OFF_CVS_NUM_VERTS)

                # Rotated vertices array
                rv_count = _u32(d, offset + OFF_CVS_ROT_VERTS + 4)
                rv_dst = self._resolve_local(offset + OFF_CVS_ROT_VERTS)
                if rv_dst is not None and rv_count > 0:
                    for i in range(rv_count):
                        fvp = rv_dst + i * 48
                        if fvp + 48 <= self.data_size:
                            info.rotated_vertices.append(FourTransposedPoints(
                                xs=_vec4(d, fvp),
                                ys=_vec4(d, fvp + 16),
                                zs=_vec4(d, fvp + 32),
                            ))

                # Plane equations array
                pe_count = _u32(d, offset + pe_off + 4)
                pe_dst = self._resolve_local(offset + pe_off)
                if pe_dst is not None and pe_count > 0:
                    for i in range(pe_count):
                        p = pe_dst + i * 16
                        if p + 16 <= self.data_size:
                            info.plane_equations.append(_vec4(d, p))

        elif info.type == ShapeType.ConvexTransform:
            child_off = self._resolve_ptr(offset + OFF_CTSB_CHILD)
            if child_off is not None:
                info.children.append(self._read_shape(child_off, depth + 1))
            if remaining >= OFF_CTS_TRANSFORM + 64:
                info.child_transform = _transform(d, offset + OFF_CTS_TRANSFORM)

        elif info.type == ShapeType.ConvexTranslate:
            child_off = self._resolve_ptr(offset + OFF_CTSB_CHILD)
            if child_off is not None:
                info.children.append(self._read_shape(child_off, depth + 1))
            if remaining >= OFF_CTRS_TRANSLATION + 16:
                info.translation = _vec4(d, offset + OFF_CTRS_TRANSLATION)

        elif info.type == ShapeType.Mopp:
            if remaining >= OFF_MOPP_CHILD + 4:
                child_off = self._resolve_ptr(offset + OFF_MOPP_CHILD)
                if child_off is not None:
                    info.children.append(self._read_shape(child_off, depth + 1))

        elif info.type == ShapeType.List:
            if remaining >= OFF_LIST_AABB_CENTER + 16:
                info.disable_welding = _u8(d, offset + OFF_SC_DISABLE_WELDING) != 0
                info.collection_type = _u8(d, offset + OFF_SC_COLLECTION_TYPE)
                info.list_flags = _u16(d, offset + OFF_LIST_FLAGS)
                info.num_disabled_children = _u16(d, offset + OFF_LIST_NUM_DISABLED)
                info.list_aabb_half_extents = _vec4(d, offset + OFF_LIST_AABB_HALF)
                info.list_aabb_center = _vec4(d, offset + OFF_LIST_AABB_CENTER)

                ci_count = _u32(d, offset + OFF_LIST_CHILD_INFO + 4)
                ci_dst = self._resolve_local(offset + OFF_LIST_CHILD_INFO)
                if ci_dst is not None and ci_count > 0:
                    for i in range(ci_count):
                        entry = ci_dst + i * 16
                        child_off = self._resolve_ptr(entry)
                        if child_off is not None:
                            info.children.append(self._read_shape(child_off, depth + 1))
                        if entry + 8 <= self.data_size:
                            info.child_collision_filter_infos.append(
                                _u32(d, entry + 4))

        elif info.type == ShapeType.Transform:
            child_off = self._resolve_ptr(offset + OFF_TS_CHILD)
            if child_off is not None:
                info.children.append(self._read_shape(child_off, depth + 1))
            if remaining >= OFF_TS_TRANSFORM + 64:
                info.child_transform = _transform(d, offset + OFF_TS_TRANSFORM)

        elif info.type == ShapeType.SimpleContainer:
            info.disable_welding = _u8(d, offset + OFF_SC_DISABLE_WELDING) != 0
            info.collection_type = _u8(d, offset + OFF_SC_COLLECTION_TYPE)
            if remaining >= OFF_SM_WELDING_TYPE + 1:
                info.mesh_radius = _f32(d, offset + OFF_SM_RADIUS)
                info.welding_type = _u8(d, offset + OFF_SM_WELDING_TYPE)
                info.num_triangles = _u32(d, offset + OFF_SM_TRIANGLES + 4)
                info.num_vertices = _u32(d, offset + OFF_SM_VERTICES + 4)

                vert_dst = self._resolve_local(offset + OFF_SM_VERTICES)
                if vert_dst is not None and info.num_vertices > 0:
                    for i in range(info.num_vertices):
                        p = vert_dst + i * 16
                        if p + 16 <= self.data_size:
                            info.plane_equations.append(_vec4(d, p))

                tri_dst = self._resolve_local(offset + OFF_SM_TRIANGLES)
                if tri_dst is not None and info.num_triangles > 0:
                    for i in range(info.num_triangles):
                        p = tri_dst + i * 16
                        if p + 12 <= self.data_size:
                            info.triangles.append(Triangle(
                                _u32(d, p), _u32(d, p + 4), _u32(d, p + 8)))

        elif info.type == ShapeType.ExtendedMesh:
            info.disable_welding = _u8(d, offset + OFF_SC_DISABLE_WELDING) != 0
            info.collection_type = _u8(d, offset + OFF_SC_COLLECTION_TYPE)
            # Scan fixups to find MeshSubpartStorage objects
            for src, dst in list(self.global_fixups.items()) + list(self.local_fixups.items()):
                if not (offset <= src < offset + 512):
                    continue
                cn = self.object_classes.get(dst)
                if cn is None or "MeshSubpartStorage" not in cn:
                    continue
                if dst + 0x38 > self.data_size:
                    continue
                num_verts = _u32(d, dst + 0x0C)
                num_idx32 = _u32(d, dst + 0x30)
                vert_base = len(info.plane_equations)

                vert_dst = self._resolve_local(dst + 0x08)
                if vert_dst is not None and 0 < num_verts < 100000:
                    for v in range(num_verts):
                        p = vert_dst + v * 16
                        if p + 16 <= self.data_size:
                            info.plane_equations.append(_vec4(d, p))

                idx_dst = self._resolve_local(dst + 0x2C)
                if idx_dst is not None and 0 < num_idx32 < 1000000:
                    for t in range(num_idx32 // 4):
                        p = idx_dst + t * 16
                        if p + 12 <= self.data_size:
                            info.triangles.append(Triangle(
                                _u32(d, p) + vert_base,
                                _u32(d, p + 4) + vert_base,
                                _u32(d, p + 8) + vert_base))

                info.num_vertices = len(info.plane_equations)
                info.num_triangles = len(info.triangles)

            if info.plane_equations:
                info.type = ShapeType.SimpleContainer

        return info

    # --- Rigid body reading ---

    def _read_rigid_body(self, offset: int) -> RigidBodyInfo:
        rb = RigidBodyInfo(data_offset=offset)
        if offset >= self.data_size:
            return rb

        d = self.data_section
        remaining = self.data_size - offset

        # Shape
        shape_off = self._resolve_ptr(offset + OFF_RB_SHAPE)
        if shape_off is not None:
            cn = self.object_classes.get(shape_off)
            if cn and self._classify_shape(cn) != ShapeType.Unknown:
                rb.shape_offset = shape_off
                rb.shape = self._read_shape(shape_off)

        # Scalar fields
        if remaining >= OFF_RB_SHAPE_KEY + 4:
            rb.shape_key = _u32(d, offset + OFF_RB_SHAPE_KEY)
        if remaining >= OFF_RB_USER_DATA + 4:
            rb.user_data = _u32(d, offset + OFF_RB_USER_DATA)
        if remaining >= OFF_RB_COLL_FILTER + 4:
            rb.collision_filter_info = _u32(d, offset + OFF_RB_COLL_FILTER)
        if remaining >= OFF_RB_QUALITY_TYPE + 1:
            rb.quality_type = _i8(d, offset + OFF_RB_QUALITY_TYPE)
        if remaining >= OFF_RB_ALLOWED_PEN + 4:
            rb.allowed_penetration_depth = _f32(d, offset + OFF_RB_ALLOWED_PEN)

        # Material
        if remaining >= OFF_RB_RESTITUTION + 4:
            rb.material.response_type = _i8(d, offset + OFF_RB_RESPONSE_TYPE)
            rb.material.friction = _f32(d, offset + OFF_RB_FRICTION)
            rb.material.restitution = _f32(d, offset + OFF_RB_RESTITUTION)
            rb.friction = rb.material.friction
            rb.restitution = rb.material.restitution

        # Entity
        if remaining >= OFF_RB_DAMAGE_MULT + 4:
            rb.damage_multiplier = _f32(d, offset + OFF_RB_DAMAGE_MULT)
        if remaining >= OFF_RB_CONTACT_CB + 2:
            rb.contact_point_callback_delay = _u16(d, offset + OFF_RB_CONTACT_CB)
        if remaining >= OFF_RB_RESP_MOD + 1:
            rb.auto_remove_level = _i8(d, offset + OFF_RB_AUTO_REMOVE)
            rb.num_shape_keys_in_cpp = _u8(d, offset + OFF_RB_NUM_SK_CPP)
            rb.response_modifier_flags = _u8(d, offset + OFF_RB_RESP_MOD)
        if remaining >= OFF_RB_UID + 4:
            rb.uid = _u32(d, offset + OFF_RB_UID)

        # Motion
        if remaining >= OFF_RB_MOTION_TYPE + 1:
            rb.motion.type = MotionType(_u8(d, offset + OFF_RB_MOTION_TYPE))
        if remaining >= OFF_RB_DEACT_COUNTER + 1:
            rb.motion.deactivation_integrate_counter = _u8(d, offset + OFF_RB_DEACT_COUNTER)
        if remaining >= OFF_RB_DEACT_FRAMES + 4:
            rb.motion.deactivation_num_inactive_frames = (
                _u16(d, offset + OFF_RB_DEACT_FRAMES),
                _u16(d, offset + OFF_RB_DEACT_FRAMES + 2),
            )

        # Transform
        if remaining >= OFF_RB_TRANSFORM + 64:
            rb.motion.motion_state.transform = _transform(d, offset + OFF_RB_TRANSFORM)
            rb.position = rb.motion.motion_state.transform.translation

        # SweptTransform
        if remaining >= OFF_RB_COM_LOCAL + 16:
            rb.motion.motion_state.center_of_mass_0 = _vec4(d, offset + OFF_RB_COM0)
            rb.motion.motion_state.center_of_mass_1 = _vec4(d, offset + OFF_RB_COM1)
            rb.motion.motion_state.rotation_0 = _quat(d, offset + OFF_RB_ROT0)
            rb.motion.motion_state.rotation_1 = _quat(d, offset + OFF_RB_ROT1)
            rb.motion.motion_state.center_of_mass_local = _vec4(d, offset + OFF_RB_COM_LOCAL)
            rb.rotation = rb.motion.motion_state.rotation_1

        if remaining >= OFF_RB_DELTA_ANGLE + 16:
            rb.motion.motion_state.delta_angle = _vec4(d, offset + OFF_RB_DELTA_ANGLE)
        if remaining >= OFF_RB_ANG_DAMP + 4:
            rb.motion.motion_state.object_radius = _f32(d, offset + OFF_RB_OBJ_RADIUS)
            rb.motion.motion_state.linear_damping = _f32(d, offset + OFF_RB_LIN_DAMP)
            rb.motion.motion_state.angular_damping = _f32(d, offset + OFF_RB_ANG_DAMP)
        if remaining >= OFF_RB_DEACT_CLASS + 1:
            rb.motion.motion_state.max_linear_velocity = float(_u8(d, offset + OFF_RB_MAX_LIN_VEL))
            rb.motion.motion_state.max_angular_velocity = float(_u8(d, offset + OFF_RB_MAX_ANG_VEL))
            rb.motion.motion_state.deactivation_class = _u8(d, offset + OFF_RB_DEACT_CLASS)

        # Inertia / velocity
        if remaining >= OFF_RB_ANG_VEL + 16:
            rb.motion.inertia_and_mass_inv = _vec4(d, offset + OFF_RB_INERTIA)
            rb.motion.linear_velocity = _vec4(d, offset + OFF_RB_LIN_VEL)
            rb.motion.angular_velocity = _vec4(d, offset + OFF_RB_ANG_VEL)
            if rb.motion.inertia_and_mass_inv.w != 0:
                rb.mass = 1.0 / rb.motion.inertia_and_mass_inv.w

        if remaining >= OFF_RB_DEACT_REF + 32:
            rb.motion.deactivation_ref_position = (
                _vec4(d, offset + OFF_RB_DEACT_REF),
                _vec4(d, offset + OFF_RB_DEACT_REF + 16),
            )

        if remaining >= OFF_RB_GRAVITY + 2:
            raw = _i16(d, offset + OFF_RB_GRAVITY)
            rb.motion.gravity_factor = raw / 16384.0

        # Name
        name_dst = self._resolve_ptr(offset + OFF_RB_NAME)
        if name_dst is not None and name_dst < self.data_size:
            end = self.data_section.index(b"\x00", name_dst)
            name = self.data_section[name_dst:end].decode("ascii", errors="replace")
            if len(name) < 256 and all(0x20 <= ord(c) < 0x7F for c in name):
                rb.name = name

        return rb

    # --- Physics hierarchy ---

    def _read_physics_system(self, offset: int) -> PhysicsSystemInfo:
        sys = PhysicsSystemInfo()
        if offset >= self.data_size:
            return sys

        d = self.data_section
        remaining = self.data_size - offset
        if remaining < OFF_PS_ACTIVE + 1:
            return sys

        rb_count = _u32(d, offset + OFF_PS_RIGID_BODIES + 4)
        rb_dst = self._resolve_local(offset + OFF_PS_RIGID_BODIES)
        if rb_dst is not None and rb_count > 0:
            for i in range(rb_count):
                rb_off = self._resolve_ptr(rb_dst + i * 4)
                if rb_off is not None:
                    sys.rigid_bodies.append(self._read_rigid_body(rb_off))

        sys.user_data = _u32(d, offset + OFF_PS_USER_DATA)
        sys.active = _u8(d, offset + OFF_PS_ACTIVE) != 0

        name_dst = self._resolve_ptr(offset + OFF_PS_NAME)
        if name_dst is not None and name_dst < self.data_size:
            end = self.data_section.index(b"\x00", name_dst)
            sys.name = self.data_section[name_dst:end].decode("ascii", errors="replace")

        return sys

    def _read_physics_data(self, offset: int) -> PhysicsDataInfo:
        pd = PhysicsDataInfo()
        if offset >= self.data_size:
            return pd

        d = self.data_section
        pd.world_cinfo_offset = _u32(d, offset + OFF_PD_WORLD_CINFO)

        sys_count = _u32(d, offset + OFF_PD_SYSTEMS + 4)
        sys_dst = self._resolve_local(offset + OFF_PD_SYSTEMS)
        if sys_dst is not None and sys_count > 0:
            for i in range(sys_count):
                sys_off = self._resolve_ptr(sys_dst + i * 4)
                if sys_off is not None:
                    pd.systems.append(self._read_physics_system(sys_off))

        return pd

    def _extract_physics(self, result: ParseResult):
        """Walk virtual fixups to find physics objects and build the hierarchy."""
        for offset, class_name in self.object_classes.items():
            if class_name == "hkpPhysicsData":
                result.physics_data.append(self._read_physics_data(offset))
            elif class_name == "hkpRigidBody" and not result.physics_data:
                result.rigid_bodies.append(self._read_rigid_body(offset))


def read_hkx(path_or_data) -> ParseResult:
    """Read an HKX binary packfile from a file path or bytes."""
    if isinstance(path_or_data, (str, Path)):
        data = Path(path_or_data).read_bytes()
    else:
        data = bytes(path_or_data)

    reader = _HkxReader(data)
    return reader.parse()
