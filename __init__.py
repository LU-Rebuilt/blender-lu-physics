# LU HKX Tools — Blender add-on for LEGO Universe Havok collision authoring.
#
# Import existing HKX files as editable Blender objects, or hand-author
# collision shapes from scratch and export them as Havok binary packfiles.
#
# Supports all shape types used in LU:
#   - Primitives: Box, Sphere, Capsule, Cylinder
#   - Convex hulls from mesh vertices
#   - Triangle mesh collision from arbitrary geometry
#   - Container shapes: List, MOPP (BVH tree), Transform wrappers
#   - Mixtures of all of the above in a single file
#
# Typical workflows:
#   - LXFML brick models: automatic box primitives per brick
#   - Hand-authored models: tag objects with shape types, arrange hierarchy
#   - Complex scenes: mix of mesh collision and primitives
#   - Import -> edit -> re-export existing collision data

bl_info = {
    "name": "LU HKX Tools",
    "author": "LU-Rebuilt",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "File > Import/Export, Properties > Object > HKX Collision",
    "description": "Import/export Havok HKX collision files for LEGO Universe",
    "category": "Import-Export",
}


def register():
    from .panels import shape_panel
    from .operators import import_hkx, export_hkx

    shape_panel.register()
    import_hkx.register()
    export_hkx.register()


def unregister():
    from .operators import export_hkx, import_hkx
    from .panels import shape_panel

    export_hkx.unregister()
    import_hkx.unregister()
    shape_panel.unregister()


if __name__ == "__main__":
    register()
