# Properties panel for HKX shape authoring.
#
# Adds per-object custom properties for collision shape type,
# physics material, and rigid body settings. Users tag Blender
# objects with these properties to define their HKX collision role.

import bpy
from bpy.props import (
    EnumProperty, FloatProperty, IntProperty, BoolProperty, StringProperty
)


# ============================================================================
# Per-object HKX properties
# ============================================================================

SHAPE_TYPE_ITEMS = [
    ("NONE", "None", "Not a collision shape"),
    ("BOX", "Box", "hkpBoxShape — axis-aligned box from object dimensions"),
    ("SPHERE", "Sphere", "hkpSphereShape — sphere from object radius"),
    ("CAPSULE", "Capsule", "hkpCapsuleShape — capsule along local Z axis"),
    ("CYLINDER", "Cylinder", "hkpCylinderShape — cylinder along local Z axis"),
    ("CONVEX", "Convex Hull", "hkpConvexVerticesShape — convex hull of mesh vertices"),
    ("MESH", "Triangle Mesh", "hkpSimpleMeshShape — exact triangle mesh collision"),
    ("LIST", "List Container", "hkpListShape — parent for multiple child shapes"),
    ("MOPP", "MOPP Tree", "hkpMoppBvTreeShape — BVH wrapper for child shape"),
]

MOTION_TYPE_ITEMS = [
    ("FIXED", "Fixed", "Static collision (most LU objects)"),
    ("DYNAMIC", "Dynamic", "Fully simulated"),
    ("KEYFRAMED", "Keyframed", "Animated but not affected by physics"),
    ("SPHERE_INERTIA", "Sphere Inertia", "Simulated, equally hard to turn about every axis"),
    ("BOX_INERTIA", "Box Inertia", "Simulated, with its own inertia for each axis"),
    ("THIN_BOX_INERTIA", "Thin Box Inertia", "Simulated, for long thin objects"),
    ("CHARACTER", "Character", "Moved by a character controller"),
    ("INVALID", "Invalid", "No motion type (only in damaged files)"),
]


class HkxObjectProperties(bpy.types.PropertyGroup):
    """HKX collision properties for a Blender object."""

    shape_type: EnumProperty(
        name="Shape Type",
        items=SHAPE_TYPE_ITEMS,
        default="NONE",
        description="Havok collision shape type for this object",
    )

    radius: FloatProperty(
        name="Convex Radius",
        default=0.05,
        min=0.0,
        description="Convex shape radius (padding around shape surface)",
    )

    friction: FloatProperty(
        name="Friction",
        default=0.5,
        min=0.0, soft_max=2.0,
        description="Surface friction coefficient; can be above 1",
    )

    restitution: FloatProperty(
        name="Restitution",
        default=0.4,
        min=0.0, soft_max=1.0,
        description="Bounciness (coefficient of restitution)",
    )

    motion_type: EnumProperty(
        name="Motion Type",
        items=MOTION_TYPE_ITEMS,
        default="FIXED",
        description="How this rigid body behaves in the physics simulation",
    )

    mass: FloatProperty(
        name="Mass",
        default=0.0,
        min=0.0,
        description="Mass in kg (0 = static/infinite mass)",
    )

    collision_filter: IntProperty(
        name="Collision Filter",
        default=0,
        description="Collision filter info (bitfield for layer/group)",
    )

    is_rigid_body_root: BoolProperty(
        name="Rigid Body Root",
        default=False,
        description="This object is the root of a rigid body (its children are child shapes)",
    )

    rb_name: StringProperty(
        name="RB Name",
        default="",
        description="Rigid body name in the HKX file",
    )

    # Set by the importer, read by the exporter (hkx/stored.py)
    order: IntProperty(default=1 << 30, options={"HIDDEN"})     # place among its siblings; new objects come last
    source: StringProperty(default="", options={"HIDDEN"})       # the shape as it was in the file
    body_source: StringProperty(default="", options={"HIDDEN"})  # the rigid body as it was in the file


# ============================================================================
# UI Panel
# ============================================================================

class HKX_PT_ShapePanel(bpy.types.Panel):
    bl_label = "HKX Collision"
    bl_idname = "HKX_PT_shape_panel"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        hkx = obj.hkx

        layout.prop(hkx, "shape_type")

        if hkx.shape_type == "NONE":
            return

        if hkx.shape_type not in ("LIST", "MOPP"):  # those have no size of their own
            layout.separator()
            box = layout.box()
            box.label(text="Shape", icon="MESH_CUBE")
            if hkx.shape_type in ("SPHERE", "CAPSULE"):
                box.label(text="Radius: the size of the mesh")
            else:
                box.prop(hkx, "radius")

        layout.separator()
        box = layout.box()
        box.label(text="Rigid Body", icon="RIGID_BODY")
        box.prop(hkx, "is_rigid_body_root")

        if hkx.is_rigid_body_root:
            box.prop(hkx, "rb_name")
            box.prop(hkx, "motion_type")
            box.prop(hkx, "mass")

            col = box.column(align=True)
            col.label(text="Material:")
            col.prop(hkx, "friction")
            col.prop(hkx, "restitution")
            col.prop(hkx, "collision_filter")


# ============================================================================
# Quick-assign operators
# ============================================================================

class HKX_OT_SetShapeType(bpy.types.Operator):
    """Set HKX shape type on selected objects"""
    bl_idname = "hkx.set_shape_type"
    bl_label = "Set HKX Shape Type"
    bl_options = {"REGISTER", "UNDO"}

    shape_type: EnumProperty(items=SHAPE_TYPE_ITEMS)

    def execute(self, context):
        for obj in context.selected_objects:
            obj.hkx.shape_type = self.shape_type
        return {"FINISHED"}


class HKX_OT_MarkAsRigidBody(bpy.types.Operator):
    """Mark selected object as a rigid body root"""
    bl_idname = "hkx.mark_rigid_body"
    bl_label = "Mark as Rigid Body"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if obj:
            obj.hkx.is_rigid_body_root = True
            if obj.hkx.shape_type == "NONE":
                # Auto-detect shape from mesh
                if obj.type == "MESH" and obj.data.vertices:
                    obj.hkx.shape_type = "CONVEX"
                elif obj.type == "EMPTY":
                    obj.hkx.shape_type = "LIST"
        return {"FINISHED"}


# ============================================================================
# Right-click menu
# ============================================================================

class HKX_MT_ShapeMenu(bpy.types.Menu):
    bl_label = "HKX Shape"
    bl_idname = "HKX_MT_shape_menu"

    def draw(self, context):
        layout = self.layout
        for item in SHAPE_TYPE_ITEMS:
            if item[0] == "NONE":
                continue
            op = layout.operator("hkx.set_shape_type", text=item[1])
            op.shape_type = item[0]


def draw_object_context_menu(self, context):
    self.layout.separator()
    self.layout.menu("HKX_MT_shape_menu", icon="PHYSICS")
    self.layout.operator("hkx.mark_rigid_body", icon="RIGID_BODY")


# ============================================================================
# Registration
# ============================================================================

CLASSES = [
    HkxObjectProperties,
    HKX_PT_ShapePanel,
    HKX_OT_SetShapeType,
    HKX_OT_MarkAsRigidBody,
    HKX_MT_ShapeMenu,
]


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.hkx = bpy.props.PointerProperty(type=HkxObjectProperties)
    bpy.types.VIEW3D_MT_object_context_menu.append(draw_object_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_object_context_menu)
    del bpy.types.Object.hkx
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
