# HKX physics data types (LEGO Universe).
#
# Python equivalent of lu-assets src/havok/types/hkx_types.h: the same model
# for every Havok version the reader handles (4.5, 5.1, 6.5, 7.0, 7.1), used
# by both the reader and the 7.1 writer.

from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

# Binary packfile magic numbers
BINARY_MAGIC_0 = 0x57E0E057
BINARY_MAGIC_1 = 0x10C0C010


class ShapeType(IntEnum):
    Unknown = 0
    Box = 1
    Sphere = 2
    Capsule = 3
    Cylinder = 4
    ConvexVertices = 5
    ConvexTransform = 6
    ConvexTranslate = 7
    Mopp = 8
    List = 9
    Transform = 10
    Triangle = 11
    BvTree = 12
    CompressedMesh = 13
    ExtendedMesh = 14
    SimpleContainer = 15


class MotionType(IntEnum):
    Invalid = 0
    Dynamic = 1
    SphereInertia = 2
    BoxInertia = 3
    Keyframed = 4
    Fixed = 5
    ThinBoxInertia = 6
    Character = 7


# Havok 4.5 to 6.5 number the motion types differently (FIXED is 7 there): two
# "stabilized" kinds sat between the others. The item names are the class
# table's; the client turns the two into the plain kinds when it loads such a
# file (0x00ab4c00).
_MOTION_ITEMS: dict[str, MotionType] = {
    "MOTION_INVALID": MotionType.Invalid,
    "MOTION_DYNAMIC": MotionType.Dynamic,
    "MOTION_SPHERE_INERTIA": MotionType.SphereInertia,
    "MOTION_STABILIZED_SPHERE_INERTIA": MotionType.SphereInertia,
    "MOTION_BOX_INERTIA": MotionType.BoxInertia,
    "MOTION_STABILIZED_BOX_INERTIA": MotionType.BoxInertia,
    "MOTION_KEYFRAMED": MotionType.Keyframed,
    "MOTION_FIXED": MotionType.Fixed,
    "MOTION_THIN_BOX_INERTIA": MotionType.ThinBoxInertia,
    "MOTION_CHARACTER": MotionType.Character,
}


def motion_type(value: int, items: Optional[dict]) -> MotionType:
    """A file's motion.type as the 7.1 MotionType. `items` is the enum of the
    file's own Havok version (value -> item name), None if not known."""
    if items:
        return _MOTION_ITEMS.get(items.get(value), MotionType.Invalid)
    try:
        return MotionType(value)
    except ValueError:
        return MotionType.Invalid


# Shape class name to ShapeType mapping
SHAPE_CLASS_MAP: dict[str, ShapeType] = {
    "hkpBoxShape": ShapeType.Box,
    "hkpSphereShape": ShapeType.Sphere,
    "hkpCapsuleShape": ShapeType.Capsule,
    "hkpCylinderShape": ShapeType.Cylinder,
    "hkpConvexVerticesShape": ShapeType.ConvexVertices,
    "hkpConvexTransformShape": ShapeType.ConvexTransform,
    "hkpConvexTranslateShape": ShapeType.ConvexTranslate,
    "hkpMoppBvTreeShape": ShapeType.Mopp,
    "hkpListShape": ShapeType.List,
    "hkpTransformShape": ShapeType.Transform,
    "hkpTriangleShape": ShapeType.Triangle,
    "hkpBvTreeShape": ShapeType.BvTree,
    "hkpCompressedMeshShape": ShapeType.CompressedMesh,
    "hkpExtendedMeshShape": ShapeType.ExtendedMesh,
    "hkpStorageExtendedMeshShape": ShapeType.ExtendedMesh,
    "hkpSimpleMeshShape": ShapeType.SimpleContainer,
}

# Shape type to canonical class name
SHAPE_TYPE_CLASS: dict[ShapeType, str] = {
    ShapeType.Box: "hkpBoxShape",
    ShapeType.Sphere: "hkpSphereShape",
    ShapeType.Capsule: "hkpCapsuleShape",
    ShapeType.Cylinder: "hkpCylinderShape",
    ShapeType.ConvexVertices: "hkpConvexVerticesShape",
    ShapeType.ConvexTransform: "hkpConvexTransformShape",
    ShapeType.ConvexTranslate: "hkpConvexTranslateShape",
    ShapeType.Mopp: "hkpMoppBvTreeShape",
    ShapeType.List: "hkpListShape",
    ShapeType.Transform: "hkpTransformShape",
    ShapeType.SimpleContainer: "hkpSimpleMeshShape",
    ShapeType.ExtendedMesh: "hkpStorageExtendedMeshShape",
}

@dataclass
class Vec4:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 0.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.z, self.w)

    def xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class Quat:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0


@dataclass
class Transform:
    """3x3 rotation (column-major) + translation."""
    col0: Vec4 = field(default_factory=lambda: Vec4(1, 0, 0, 0))
    col1: Vec4 = field(default_factory=lambda: Vec4(0, 1, 0, 0))
    col2: Vec4 = field(default_factory=lambda: Vec4(0, 0, 1, 0))
    translation: Vec4 = field(default_factory=Vec4)


@dataclass
class FourTransposedPoints:
    """hkpConvexVerticesShape::FourVectors — 4 vertices stored transposed."""
    xs: Vec4 = field(default_factory=Vec4)
    ys: Vec4 = field(default_factory=Vec4)
    zs: Vec4 = field(default_factory=Vec4)


@dataclass
class Triangle:
    a: int = 0
    b: int = 0
    c: int = 0


@dataclass
class MoppCode:
    """The hkpMoppCode of an hkpMoppBvTreeShape (hkMoppCode in 4.5). Every LU
    version keeps info.offset at +16 and data at +32; buildType (+44) exists
    from 6.5. The writer writes it back unchanged."""
    offset: Vec4 = field(default_factory=Vec4)  # hkpMoppCodeCodeInfo::offset (w = 1/scale)
    data: bytes = b""                            # the MOPP byte code
    build_type: int = 2                          # WITH_CHUNK_SUBDIVISION 0, WITHOUT 1, NOT_SET 2


@dataclass
class ShapeInfo:
    type: ShapeType = ShapeType.Unknown
    class_name: str = ""
    data_offset: int = 0

    # Common (hkpShape)
    user_data: int = 0
    shape_type_enum: int = 0

    # hkpConvexShape
    radius: float = 0.0

    # hkpBoxShape
    half_extents: Vec4 = field(default_factory=Vec4)

    # hkpCapsuleShape / hkpCylinderShape
    vertex_a: Vec4 = field(default_factory=Vec4)
    vertex_b: Vec4 = field(default_factory=Vec4)

    # hkpCylinderShape
    cyl_radius: float = 0.0
    cyl_base_radius_factor: float = 0.0
    perpendicular1: Vec4 = field(default_factory=Vec4)
    perpendicular2: Vec4 = field(default_factory=Vec4)

    # hkpConvexVerticesShape
    aabb_half_extents: Vec4 = field(default_factory=Vec4)
    aabb_center: Vec4 = field(default_factory=Vec4)
    num_vertices: int = 0
    rotated_vertices: list[FourTransposedPoints] = field(default_factory=list)
    plane_equations: list[Vec4] = field(default_factory=list)

    # hkpConvexTransformShape / hkpTransformShape
    child_transform: Transform = field(default_factory=Transform)

    # hkpConvexTranslateShape
    translation: Vec4 = field(default_factory=Vec4)

    # hkpMoppBvTreeShape
    mopp_code_offset: int = 0
    mopp_code: Optional[MoppCode] = None

    # hkpListShape
    disable_welding: bool = False
    collection_type: int = 0
    list_flags: int = 0
    num_disabled_children: int = 0
    list_aabb_half_extents: Vec4 = field(default_factory=Vec4)
    list_aabb_center: Vec4 = field(default_factory=Vec4)

    # hkpSimpleMeshShape radius / hkpStorageExtendedMeshShape triangleRadius
    mesh_radius: float = 0.0
    welding_type: int = 0
    num_triangles: int = 0
    triangles: list[Triangle] = field(default_factory=list)

    # Container shapes
    children: list[ShapeInfo] = field(default_factory=list)
    child_collision_filter_infos: list[int] = field(default_factory=list)


@dataclass
class MaterialInfo:
    response_type: int = 1  # RESPONSE_SIMPLE_CONTACT, as every LU body; 0 is RESPONSE_INVALID
    friction: float = 0.5
    restitution: float = 0.4
    rolling_friction_multiplier: float = 0.0


@dataclass
class MotionState:
    transform: Transform = field(default_factory=Transform)
    center_of_mass_0: Vec4 = field(default_factory=Vec4)
    center_of_mass_1: Vec4 = field(default_factory=Vec4)
    rotation_0: Quat = field(default_factory=Quat)
    rotation_1: Quat = field(default_factory=Quat)
    center_of_mass_local: Vec4 = field(default_factory=Vec4)
    delta_angle: Vec4 = field(default_factory=Vec4)
    object_radius: float = 0.0
    linear_damping: float = 0.0
    angular_damping: float = 0.0
    # m/s and rad/s. Saved as hkUFloat8 from Havok 5.1; 200 encodes to code
    # 127 (202.8), which every LU 5.1-7.1 rigid body holds.
    max_linear_velocity: float = 200.0
    max_angular_velocity: float = 200.0
    deactivation_class: int = 0


@dataclass
class MotionInfo:
    type: MotionType = MotionType.Invalid
    deactivation_integrate_counter: int = 0
    deactivation_num_inactive_frames: tuple[int, int] = (0, 0)
    motion_state: MotionState = field(default_factory=MotionState)
    inertia_and_mass_inv: Vec4 = field(default_factory=Vec4)
    linear_velocity: Vec4 = field(default_factory=Vec4)
    angular_velocity: Vec4 = field(default_factory=Vec4)
    deactivation_ref_position: tuple[Vec4, Vec4] = field(
        default_factory=lambda: (Vec4(), Vec4()))
    gravity_factor: float = 1.0


@dataclass
class RigidBodyInfo:
    name: str = ""
    data_offset: int = 0

    # Collidable
    shape_offset: int = 0
    shape_key: int = 0xFFFFFFFF
    collision_filter_info: int = 0
    quality_type: int = 0
    allowed_penetration_depth: float = 0.0

    user_data: int = 0
    material: MaterialInfo = field(default_factory=MaterialInfo)
    damage_multiplier: float = 1.0

    contact_point_callback_delay: int = 0xFFFF
    auto_remove_level: int = 0
    num_shape_keys_in_cpp: int = 0
    response_modifier_flags: int = 0
    uid: int = 0xFFFFFFFF

    motion: MotionInfo = field(default_factory=MotionInfo)

    # Convenience
    position: Vec4 = field(default_factory=Vec4)
    rotation: Quat = field(default_factory=Quat)
    mass: float = 0.0
    friction: float = 0.5
    restitution: float = 0.4

    shape: ShapeInfo = field(default_factory=ShapeInfo)


@dataclass
class PhysicsSystemInfo:
    name: str = ""
    user_data: int = 0
    active: bool = True
    rigid_bodies: list[RigidBodyInfo] = field(default_factory=list)


@dataclass
class PhysicsDataInfo:
    world_cinfo_offset: int = 0
    systems: list[PhysicsSystemInfo] = field(default_factory=list)


@dataclass
class NamedVariant:
    name: str = ""
    class_name: str = ""
    object_offset: int = 0


@dataclass
class ParseResult:
    success: bool = False
    error: str = ""
    havok_version: str = ""
    file_version: int = 0
    pointer_size: int = 0

    physics_data: list[PhysicsDataInfo] = field(default_factory=list)
    rigid_bodies: list[RigidBodyInfo] = field(default_factory=list)
