# HKX binary packfile writer (Havok 5.5/7.1, 32-bit, little-endian).
#
# Pure Python port of lu-assets/src/havok/writer/hkx_writer.cpp.
# Produces a valid Havok binary packfile with correct field offsets,
# fixup tables, and classnames section.
#
# Field offsets from Ghidra RE of legouniverse.exe Havok reflection metadata.

from __future__ import annotations

import struct
from pathlib import Path
from .types import *
from .reader import (
    OFF_CVS_AABB_HALF, OFF_CVS_ROT_VERTS, OFF_CVS_NUM_VERTS,
    off_cvs_plane_equations, off_cvs_connectivity,
    OFF_SC_DISABLE_WELDING, OFF_SC_COLLECTION_TYPE,
    OFF_LIST_CHILD_INFO, OFF_LIST_FLAGS, OFF_LIST_NUM_DISABLED,
    OFF_LIST_AABB_HALF, OFF_LIST_AABB_CENTER,
    OFF_SM_VERTICES, OFF_SM_TRIANGLES, OFF_SM_RADIUS, OFF_SM_WELDING_TYPE,
    OFF_RB_USER_DATA, OFF_RB_SHAPE, OFF_RB_SHAPE_KEY,
    OFF_RB_QUALITY_TYPE, OFF_RB_COLL_FILTER, OFF_RB_ALLOWED_PEN,
    OFF_RB_NAME, OFF_RB_RESPONSE_TYPE, OFF_RB_FRICTION, OFF_RB_RESTITUTION,
    OFF_RB_DAMAGE_MULT, OFF_RB_CONTACT_CB, OFF_RB_AUTO_REMOVE,
    OFF_RB_NUM_SK_CPP, OFF_RB_RESP_MOD, OFF_RB_UID,
    OFF_RB_MOTION_TYPE, OFF_RB_DEACT_COUNTER, OFF_RB_DEACT_FRAMES,
    OFF_RB_TRANSFORM, OFF_RB_COM0, OFF_RB_COM1, OFF_RB_ROT0, OFF_RB_ROT1,
    OFF_RB_COM_LOCAL, OFF_RB_DELTA_ANGLE,
    OFF_RB_OBJ_RADIUS, OFF_RB_LIN_DAMP, OFF_RB_ANG_DAMP,
    OFF_RB_MAX_LIN_VEL, OFF_RB_MAX_ANG_VEL, OFF_RB_DEACT_CLASS,
    OFF_RB_INERTIA, OFF_RB_LIN_VEL, OFF_RB_ANG_VEL,
    OFF_RB_DEACT_REF, OFF_RB_GRAVITY, OFF_RB_TOTAL,
)


class _HkxWriter:
    """Internal writer that builds a Havok binary packfile."""

    def __init__(self, file_version: int = 7):
        self.data: bytearray = bytearray()
        self.classnames: bytearray = bytearray()
        self.registered: dict[str, tuple[int, int]] = {}  # name -> (sig, name_offset)
        self.local_fixups: list[tuple[int, int]] = []
        self.global_fixups: list[tuple[int, int, int]] = []
        self.virtual_fixups: list[tuple[int, str]] = []
        self.written_shapes: dict[int, int] = {}
        self.file_version = file_version

    # --- Primitive writers ---

    def pos(self) -> int:
        return len(self.data)

    def _u8(self, v: int):
        self.data.append(v & 0xFF)

    def _u16(self, v: int):
        self.data.extend(struct.pack("<H", v & 0xFFFF))

    def _u32(self, v: int):
        self.data.extend(struct.pack("<I", v & 0xFFFFFFFF))

    def _f32(self, v: float):
        self.data.extend(struct.pack("<f", v))

    def _vec4(self, v: Vec4):
        self.data.extend(struct.pack("<4f", v.x, v.y, v.z, v.w))

    def _quat(self, q: Quat):
        self.data.extend(struct.pack("<4f", q.x, q.y, q.z, q.w))

    def _transform(self, t: Transform):
        self._vec4(t.col0)
        self._vec4(t.col1)
        self._vec4(t.col2)
        self._vec4(t.translation)

    def _pad(self, alignment: int):
        while len(self.data) % alignment:
            self.data.append(0)

    def _pad_to(self, target: int):
        while len(self.data) < target:
            self.data.append(0)

    def _array(self, count: int) -> int:
        ptr_off = self.pos()
        self._u32(0)
        self._u32(count)
        self._u32(count | 0x80000000)
        return ptr_off

    # --- Random-access writers ---

    def _u8_at(self, pos: int, v: int):
        self.data[pos] = v & 0xFF

    def _i8_at(self, pos: int, v: int):
        struct.pack_into("<b", self.data, pos, v)

    def _u16_at(self, pos: int, v: int):
        struct.pack_into("<H", self.data, pos, v & 0xFFFF)

    def _u32_at(self, pos: int, v: int):
        struct.pack_into("<I", self.data, pos, v & 0xFFFFFFFF)

    def _f32_at(self, pos: int, v: float):
        struct.pack_into("<f", self.data, pos, v)

    def _vec4_at(self, pos: int, v: Vec4):
        struct.pack_into("<4f", self.data, pos, v.x, v.y, v.z, v.w)

    def _quat_at(self, pos: int, q: Quat):
        struct.pack_into("<4f", self.data, pos, q.x, q.y, q.z, q.w)

    def _transform_at(self, pos: int, t: Transform):
        self._vec4_at(pos, t.col0)
        self._vec4_at(pos + 16, t.col1)
        self._vec4_at(pos + 32, t.col2)
        self._vec4_at(pos + 48, t.translation)

    # --- Class registration ---

    def _register_class(self, name: str) -> int:
        if name in self.registered:
            return self.registered[name][1]
        sig = CLASS_SIGNATURES.get(name, 0)
        self.classnames.extend(struct.pack("<I", sig))
        self.classnames.append(0x09)
        name_offset = len(self.classnames)
        self.classnames.extend(name.encode("ascii"))
        self.classnames.append(0)
        self.registered[name] = (sig, name_offset)
        return name_offset

    def _add_local(self, src: int, dst: int):
        self.local_fixups.append((src, dst))

    def _add_global(self, src: int, dst_section: int, dst: int):
        self.global_fixups.append((src, dst_section, dst))

    def _add_virtual(self, data_off: int, class_name: str):
        self._register_class(class_name)
        self.virtual_fixups.append((data_off, class_name))

    # --- Shape serializers ---

    def _write_shape(self, shape: ShapeInfo) -> int:
        if shape.data_offset and shape.data_offset in self.written_shapes:
            return self.written_shapes[shape.data_offset]

        self._pad(16)
        offset = self.pos()

        if shape.data_offset:
            self.written_shapes[shape.data_offset] = offset

        st = shape.type

        if st == ShapeType.Box:
            self._add_virtual(offset, "hkpBoxShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad_to(offset + 32)
            self._vec4(shape.half_extents)
            self._pad_to(offset + 48)

        elif st == ShapeType.Sphere:
            self._add_virtual(offset, "hkpSphereShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad(16)

        elif st == ShapeType.Capsule:
            self._add_virtual(offset, "hkpCapsuleShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad_to(offset + 32)
            self._vec4(shape.vertex_a)
            self._vec4(shape.vertex_b)
            self._pad(16)

        elif st == ShapeType.Cylinder:
            self._add_virtual(offset, "hkpCylinderShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._f32(shape.cyl_radius)
            self._f32(shape.cyl_base_radius_factor)
            self._pad_to(offset + 32)
            self._vec4(shape.vertex_a)
            self._vec4(shape.vertex_b)
            self._vec4(shape.perpendicular1)
            self._vec4(shape.perpendicular2)
            self._pad(16)

        elif st == ShapeType.ConvexVertices:
            self._add_virtual(offset, "hkpConvexVerticesShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad_to(offset + OFF_CVS_AABB_HALF)
            self._vec4(shape.aabb_half_extents)
            self._vec4(shape.aabb_center)
            vert_arr = self._array(len(shape.rotated_vertices))
            self._u32(shape.num_vertices)
            self._pad_to(offset + off_cvs_plane_equations(self.file_version))
            plane_arr = self._array(len(shape.plane_equations))
            self._pad_to(offset + off_cvs_connectivity(self.file_version))
            self._u32(0)
            self._pad(16)

            if shape.rotated_vertices:
                self._pad(16)
                dst = self.pos()
                self._add_local(vert_arr, dst)
                for ftp in shape.rotated_vertices:
                    self._vec4(ftp.xs)
                    self._vec4(ftp.ys)
                    self._vec4(ftp.zs)

            if shape.plane_equations:
                self._pad(16)
                dst = self.pos()
                self._add_local(plane_arr, dst)
                for p in shape.plane_equations:
                    self._vec4(p)

        elif st == ShapeType.ConvexTransform:
            self._add_virtual(offset, "hkpConvexTransformShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad_to(offset + 24)
            child_ptr = self.pos()
            self._u32(0)
            self._pad_to(offset + 32)
            self._transform(shape.child_transform)
            self._pad(16)
            if shape.children:
                child_off = self._write_shape(shape.children[0])
                self._add_global(child_ptr, 2, child_off)

        elif st == ShapeType.ConvexTranslate:
            self._add_virtual(offset, "hkpConvexTranslateShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._f32(shape.radius)
            self._pad_to(offset + 24)
            child_ptr = self.pos()
            self._u32(0)
            self._pad_to(offset + 32)
            self._vec4(shape.translation)
            self._pad(16)
            if shape.children:
                child_off = self._write_shape(shape.children[0])
                self._add_global(child_ptr, 2, child_off)

        elif st == ShapeType.Transform:
            self._add_virtual(offset, "hkpTransformShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._u32(0)
            child_ptr = self.pos()
            self._u32(0)
            self._pad_to(offset + 48)
            self._transform(shape.child_transform)
            self._pad(16)
            if shape.children:
                child_off = self._write_shape(shape.children[0])
                self._add_global(child_ptr, 2, child_off)

        elif st == ShapeType.List:
            self._add_virtual(offset, "hkpListShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._u8(1 if shape.disable_welding else 0)
            self._u8(shape.collection_type)
            self._pad_to(offset + 24)
            child_arr = self._array(len(shape.children))
            self._u16(shape.list_flags)
            self._u16(shape.num_disabled_children)
            self._pad_to(offset + 48)
            self._vec4(shape.list_aabb_half_extents)
            self._vec4(shape.list_aabb_center)
            self._pad(16)

            child_offsets = [self._write_shape(c) for c in shape.children]

            self._pad(16)
            ci_data = self.pos()
            self._add_local(child_arr, ci_data)
            for i, co in enumerate(child_offsets):
                entry = self.pos()
                self._u32(0)
                fi = shape.child_collision_filter_infos[i] if i < len(shape.child_collision_filter_infos) else 0
                self._u32(fi)
                self._u32(0)
                self._u32(0xFFFFFFFF)
                self._add_global(entry, 2, co)

        elif st == ShapeType.Mopp:
            self._add_virtual(offset, "hkpMoppBvTreeShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._u32(0)
            self._u32(0)
            self._pad(16)
            self._vec4(Vec4())
            self._u32(0)
            child_ptr = self.pos()
            self._u32(0)
            self._pad(16)
            if shape.children:
                child_off = self._write_shape(shape.children[0])
                self._add_global(child_ptr, 2, child_off)

        elif st == ShapeType.SimpleContainer:
            self._add_virtual(offset, "hkpSimpleMeshShape")
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._u8(1 if shape.disable_welding else 0)
            self._u8(shape.collection_type)
            self._pad_to(offset + 24)
            vert_arr = self._array(len(shape.plane_equations))
            tri_arr = self._array(shape.num_triangles)
            self._array(0)  # material indices
            self._f32(shape.mesh_radius)
            self._u8(shape.welding_type)
            self._pad(16)

            if shape.plane_equations:
                self._pad(16)
                dst = self.pos()
                self._add_local(vert_arr, dst)
                for v in shape.plane_equations:
                    self._vec4(v)

            if shape.triangles:
                self._pad(4)
                dst = self.pos()
                self._add_local(tri_arr, dst)
                for tri in shape.triangles:
                    self._u32(tri.a); self._u32(tri.b); self._u32(tri.c)
                    self._u32(0)  # welding info

        else:
            cn = shape.class_name or "hkpShape"
            self._add_virtual(offset, cn)
            self._u32(0); self._u16(0); self._u16(0)
            self._u32(shape.user_data)
            self._u32(shape.shape_type_enum)
            self._pad(16)

        return offset

    # --- Rigid body ---

    def _write_rigid_body(self, rb: RigidBodyInfo) -> int:
        self._pad(16)
        base = self.pos()
        self._add_virtual(base, "hkpRigidBody")

        # Pre-allocate full 0x220-byte object zeroed
        self._pad_to(base + OFF_RB_TOTAL)

        shape_ptr = base + OFF_RB_SHAPE
        name_ptr = base + OFF_RB_NAME

        self._u32_at(base + OFF_RB_USER_DATA, rb.user_data)
        self._u32_at(base + OFF_RB_SHAPE_KEY, rb.shape_key)
        self._u32_at(base + OFF_RB_COLL_FILTER, rb.collision_filter_info)
        self._i8_at(base + OFF_RB_QUALITY_TYPE, rb.quality_type)
        self._f32_at(base + OFF_RB_ALLOWED_PEN, rb.allowed_penetration_depth)

        self._i8_at(base + OFF_RB_RESPONSE_TYPE, rb.material.response_type)
        self._f32_at(base + OFF_RB_FRICTION, rb.material.friction)
        self._f32_at(base + OFF_RB_RESTITUTION, rb.material.restitution)

        self._f32_at(base + OFF_RB_DAMAGE_MULT, rb.damage_multiplier)
        self._u16_at(base + OFF_RB_CONTACT_CB, rb.contact_point_callback_delay)
        self._i8_at(base + OFF_RB_AUTO_REMOVE, rb.auto_remove_level)
        self._u8_at(base + OFF_RB_NUM_SK_CPP, rb.num_shape_keys_in_cpp)
        self._u8_at(base + OFF_RB_RESP_MOD, rb.response_modifier_flags)
        self._u32_at(base + OFF_RB_UID, rb.uid)

        self._u8_at(base + OFF_RB_MOTION_TYPE, int(rb.motion.type))
        self._u8_at(base + OFF_RB_DEACT_COUNTER, rb.motion.deactivation_integrate_counter)
        self._u16_at(base + OFF_RB_DEACT_FRAMES, rb.motion.deactivation_num_inactive_frames[0])
        self._u16_at(base + OFF_RB_DEACT_FRAMES + 2, rb.motion.deactivation_num_inactive_frames[1])

        self._transform_at(base + OFF_RB_TRANSFORM, rb.motion.motion_state.transform)
        self._vec4_at(base + OFF_RB_COM0, rb.motion.motion_state.center_of_mass_0)
        self._vec4_at(base + OFF_RB_COM1, rb.motion.motion_state.center_of_mass_1)
        self._quat_at(base + OFF_RB_ROT0, rb.motion.motion_state.rotation_0)
        self._quat_at(base + OFF_RB_ROT1, rb.motion.motion_state.rotation_1)
        self._vec4_at(base + OFF_RB_COM_LOCAL, rb.motion.motion_state.center_of_mass_local)
        self._vec4_at(base + OFF_RB_DELTA_ANGLE, rb.motion.motion_state.delta_angle)
        self._f32_at(base + OFF_RB_OBJ_RADIUS, rb.motion.motion_state.object_radius)
        self._f32_at(base + OFF_RB_LIN_DAMP, rb.motion.motion_state.linear_damping)
        self._f32_at(base + OFF_RB_ANG_DAMP, rb.motion.motion_state.angular_damping)
        self._u8_at(base + OFF_RB_MAX_LIN_VEL, int(rb.motion.motion_state.max_linear_velocity))
        self._u8_at(base + OFF_RB_MAX_ANG_VEL, int(rb.motion.motion_state.max_angular_velocity))
        self._u8_at(base + OFF_RB_DEACT_CLASS, rb.motion.motion_state.deactivation_class)

        self._vec4_at(base + OFF_RB_INERTIA, rb.motion.inertia_and_mass_inv)
        self._vec4_at(base + OFF_RB_LIN_VEL, rb.motion.linear_velocity)
        self._vec4_at(base + OFF_RB_ANG_VEL, rb.motion.angular_velocity)
        self._vec4_at(base + OFF_RB_DEACT_REF, rb.motion.deactivation_ref_position[0])
        self._vec4_at(base + OFF_RB_DEACT_REF + 16, rb.motion.deactivation_ref_position[1])

        grav_half = int(rb.motion.gravity_factor * 16384.0)
        grav_half = max(-32768, min(32767, grav_half))
        self._u16_at(base + OFF_RB_GRAVITY, grav_half & 0xFFFF)

        if rb.shape.type != ShapeType.Unknown:
            shape_off = self._write_shape(rb.shape)
            self._add_global(shape_ptr, 2, shape_off)

        if rb.name:
            name_data = self.pos()
            self.data.extend(rb.name.encode("ascii"))
            self.data.append(0)
            self._add_local(name_ptr, name_data)
            self._pad(4)

        return base

    # --- Physics hierarchy ---

    def _write_physics_system(self, sys: PhysicsSystemInfo) -> int:
        self._pad(16)
        offset = self.pos()
        self._add_virtual(offset, "hkpPhysicsSystem")

        self._u32(0); self._u16(0); self._u16(0)
        rb_arr = self._array(len(sys.rigid_bodies))
        self._array(0)  # constraints
        self._array(0)  # actions
        self._array(0)  # phantoms
        name_ptr = self.pos()
        self._u32(0)
        self._u32(sys.user_data)
        self._u8(1 if sys.active else 0)
        self._pad(16)

        rb_offsets = [self._write_rigid_body(rb) for rb in sys.rigid_bodies]

        if rb_offsets:
            self._pad(4)
            rb_data = self.pos()
            self._add_local(rb_arr, rb_data)
            for rbo in rb_offsets:
                ptr = self.pos()
                self._u32(0)
                self._add_global(ptr, 2, rbo)

        if sys.name:
            name_data = self.pos()
            self.data.extend(sys.name.encode("ascii"))
            self.data.append(0)
            self._add_local(name_ptr, name_data)
            self._pad(4)

        return offset

    def _write_physics_data(self, pd: PhysicsDataInfo) -> int:
        self._pad(16)
        offset = self.pos()
        self._add_virtual(offset, "hkpPhysicsData")

        self._u32(0); self._u16(0); self._u16(0)
        self._u32(0)  # world cinfo
        sys_arr = self._array(len(pd.systems))
        self._pad(16)

        sys_offsets = [self._write_physics_system(s) for s in pd.systems]

        if sys_offsets:
            self._pad(4)
            sys_data = self.pos()
            self._add_local(sys_arr, sys_data)
            for so in sys_offsets:
                ptr = self.pos()
                self._u32(0)
                self._add_global(ptr, 2, so)

        return offset

    def _write_root_container(self, variants: list[NamedVariant]) -> int:
        self._pad(16)
        offset = self.pos()
        self._add_virtual(offset, "hkRootLevelContainer")

        var_arr = self.pos()
        self._u32(0)
        self._u32(len(variants))
        self._u32(len(variants) | 0x80000000)
        self._pad(16)

        if variants:
            self._pad(4)
            var_data = self.pos()
            self._add_local(var_arr, var_data)

            pending_strings: list[tuple[int, str]] = []
            for nv in variants:
                name_ptr = self.pos()
                self._u32(0)
                class_ptr = self.pos()
                self._u32(0)
                obj_ptr = self.pos()
                self._u32(0)
                self._u32(0)

                if nv.name:
                    pending_strings.append((name_ptr, nv.name))
                if nv.class_name:
                    pending_strings.append((class_ptr, nv.class_name))
                if nv.object_offset not in (0, 0xFFFFFFFF):
                    self._add_global(obj_ptr, 2, nv.object_offset)

            for ptr, s in pending_strings:
                str_off = self.pos()
                self.data.extend(s.encode("ascii"))
                self.data.append(0)
                self._add_local(ptr, str_off)
            self._pad(4)

        return offset

    # --- Build file ---

    def build(self, result: ParseResult, havok_version: str = "Havok-7.1.0-r1") -> bytes:
        # Write physics hierarchy
        if result.physics_data:
            pd_off = self._write_physics_data(result.physics_data[0])
            nv = NamedVariant("hkpPhysicsData", "hkpPhysicsData", pd_off)
            self._write_root_container([nv])
        elif result.rigid_bodies:
            sys = PhysicsSystemInfo(active=True, rigid_bodies=result.rigid_bodies)
            pd = PhysicsDataInfo(systems=[sys])
            pd_off = self._write_physics_data(pd)
            nv = NamedVariant("hkpPhysicsData", "hkpPhysicsData", pd_off)
            self._write_root_container([nv])
        else:
            return b""

        # Pad sections
        while len(self.classnames) % 16:
            self.classnames.append(0)
        self._pad(16)

        cn_size = len(self.classnames)
        data_body_size = len(self.data)

        # Build fixup data
        self.local_fixups.sort()
        self.global_fixups.sort()

        local_buf = bytearray()
        for s, d in self.local_fixups:
            local_buf.extend(struct.pack("<II", s, d))
        local_buf.extend(struct.pack("<II", 0xFFFFFFFF, 0xFFFFFFFF))

        global_buf = bytearray()
        for s, ds, d in self.global_fixups:
            global_buf.extend(struct.pack("<III", s, ds, d))
        global_buf.extend(struct.pack("<III", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF))

        virtual_buf = bytearray()
        for data_off, cn in self.virtual_fixups:
            cn_off = self.registered[cn][1] if cn in self.registered else 0
            virtual_buf.extend(struct.pack("<III", data_off, 0, cn_off))
        virtual_buf.extend(struct.pack("<III", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF))

        local_fix_off = data_body_size
        global_fix_off = local_fix_off + len(local_buf)
        virtual_fix_off = global_fix_off + len(global_buf)
        exports_off = virtual_fix_off + len(virtual_buf)

        # Absolute positions
        header_size = 64
        num_sections = 3
        sec_headers_size = num_sections * 48
        cn_abs = header_size + sec_headers_size
        types_abs = cn_abs + cn_size
        data_abs = types_abs

        # Build file
        out = bytearray()

        # Header (64 bytes)
        out.extend(struct.pack("<II", BINARY_MAGIC_0, BINARY_MAGIC_1))
        out.extend(struct.pack("<I", 0))  # userTag
        out.extend(struct.pack("<I", self.file_version))
        out.append(4)  # pointerSize
        out.append(1)  # littleEndian
        out.append(0)  # reusePaddingOptimization
        out.append(1)  # emptyBaseClassOptimization
        out.extend(struct.pack("<I", num_sections))
        out.extend(struct.pack("<I", 2))  # contentsSectionIndex
        out.extend(struct.pack("<I", 0))  # contentsSectionOffset
        out.extend(struct.pack("<I", 0))  # contentsClassNameSectionIndex
        out.extend(struct.pack("<I", 0))  # contentsClassNameSectionOffset
        ver_bytes = havok_version.encode("ascii")[:15].ljust(16, b"\x00")
        out.extend(ver_bytes)
        out.extend(struct.pack("<I", 0))  # flags
        out.extend(struct.pack("<HH", 0, 0))  # maxPredicate, predicateArraySizePlusPadding

        # Section headers
        def sec_header(tag: str, abs_start: int, lf: int, gf: int, vf: int, ex: int):
            out.extend(tag.encode("ascii").ljust(20, b"\x00")[:20])
            out.extend(struct.pack("<IIIIIII", abs_start, lf, gf, vf, ex, ex, ex))

        sec_header("__classnames__", cn_abs, cn_size, cn_size, cn_size, cn_size)
        sec_header("__types__", types_abs, 0, 0, 0, 0)
        sec_header("__data__", data_abs, local_fix_off, global_fix_off, virtual_fix_off, exports_off)

        # Data
        out.extend(self.classnames)
        out.extend(self.data)
        out.extend(local_buf)
        out.extend(global_buf)
        out.extend(virtual_buf)

        return bytes(out)


def write_hkx(path: str | Path, result: ParseResult,
              havok_version: str = "Havok-7.1.0-r1",
              file_version: int = 7) -> bool:
    """Write a ParseResult to an HKX binary packfile."""
    writer = _HkxWriter(file_version)
    data = writer.build(result, havok_version)
    if not data:
        return False
    Path(path).write_bytes(data)
    return True
