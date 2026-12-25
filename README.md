# LU Physics

Blender add-on for authoring Havok HKX collision files for LEGO Universe.

Import existing HKX files as editable Blender objects, hand-author collision shapes from scratch, or do both — import, edit, and re-export.

Requires **Blender 3.1** or newer (compatible with [LU Toolbox](https://github.com/Squareville/lu-toolbox)).

![The collision of a tree in Blender, with its rigid body in the HKX Collision panel](docs/images/blender.png)

## Install

1. Download `lu_physics.zip` from the [latest release](https://github.com/LU-Rebuilt/blender-lu-physics/releases/latest)
2. In Blender: **Edit > Preferences > Add-ons > Install** (or **Install from Disk** in 4.2+)
3. Select the downloaded zip
4. Enable "LU Physics" in the add-on list

### Manual install

Clone or download the repo and symlink/copy it into your Blender add-ons directory:

```
# Linux (replace 3.6 with your Blender version)
ln -s /path/to/blender-lu-physics ~/.config/blender/3.6/scripts/addons/lu_physics

# Windows (PowerShell, as admin)
New-Item -ItemType Junction -Path "$env:APPDATA\Blender Foundation\Blender\3.6\scripts\addons\lu_physics" -Target "C:\path\to\blender-lu-physics"

# macOS
ln -s /path/to/blender-lu-physics ~/Library/Application\ Support/Blender/3.6/scripts/addons/lu_physics
```

Then enable "LU Physics" in Blender's add-on preferences.

## Usage

### Importing existing HKX files

**File > Import > Havok HKX (.hkx)**

This creates Blender objects representing the collision shapes:

| HKX Shape | Blender Object |
|---|---|
| BoxShape | Cube mesh scaled to half-extents |
| SphereShape | UV Sphere with radius |
| CapsuleShape | Cylinder with radius/length |
| CylinderShape | Cylinder with radius/length |
| ConvexVerticesShape | Convex hull mesh |
| SimpleMeshShape, StorageExtendedMeshShape, TriangleShape | Triangle mesh (an extended mesh's convex children become child objects) |
| ListShape | Empty parent with children |
| MoppBvTreeShape | Empty parent (BVH wrapper) |
| TransformShape | Empty with transform |
| ConvexTranslateShape | Empty with translation offset |

All imported objects are tagged with HKX properties so they can be re-exported.
Each also keeps the shape and body it was made from, so an unedited import is
exported with every value it had: damping, inertia, object radius, penetration
depth, quality type, list filters, MOPP code and the rest. An edited object
keeps the values the edit does not touch. A MOPP tree whose shapes were edited
loses its code and is written as its child shape. Scaling a moving body does not
change its inertia, which stays as imported.

LU's files are Y-up and Blender is Z-up. The add-on turns the axes on import and
back on export, the same way as LU Toolbox: (x, y, z) in the game is (x, -z, y)
in Blender.

Version 1.0 did not turn them. What it imported into a saved `.blend` is still
exported correctly. For collision made by hand in such a scene, choose
**Up Axis: Y** when exporting.

### Hand-authoring collision

There are three approaches depending on what you're building:

#### Simple primitives (boxes, spheres)

Best for brick models, furniture, simple props.

1. Add a **Cube** or other mesh in Blender
2. Scale it to match the collision volume you want
3. In **Properties > Object > HKX Collision**, set **Shape Type** to "Box" (or Sphere, Capsule, etc.)
   The size of the mesh is the size of the shape. Capsules and cylinders run along the object's Z axis;
   a capsule's round ends come on top of the mesh's length
4. Check **Rigid Body Root**
5. Set friction/restitution as needed
6. **File > Export > Havok HKX**

#### Mesh collision

Best for terrain, complex architecture, anything where collision needs to match art geometry.

1. Model your collision mesh (can be simpler than the render mesh)
2. Set **Shape Type** to "Triangle Mesh"
3. Check **Rigid Body Root**
4. Export

#### Mixed primitives and meshes

Best for large scenes, complex objects that need both precise and approximate collision.

1. Create an **Empty** and set its shape type to "List Container" or "MOPP Tree"
2. Parent your collision shapes underneath:
   - Some children can be **Box** (simple walls, platforms)
   - Some can be **Convex Hull** (irregular but convex shapes)
   - Some can be **Triangle Mesh** (complex terrain)
3. Position, rotate and scale children using normal Blender transforms
4. Check **Rigid Body Root** on the parent Empty
5. Export — children become child shapes in the HKX hierarchy

### Quick-assign shapes

Right-click any object in the 3D viewport for the **HKX Shape** menu to quickly set shape types on selected objects.

### Properties panel

Select any object and open **Properties > Object > HKX Collision** to configure:

- **Shape Type** — what Havok shape this object represents
- **Convex Radius** — padding around the shape surface (Havok uses this for collision margin). Spheres and capsules have none: their radius is the size of the mesh
- **Rigid Body Root** — marks this as the top of a rigid body hierarchy
- **Motion Type** — Fixed (static), Dynamic (simulated), or Keyframed (animated). Dynamic is exported as Sphere Inertia or Box Inertia, whichever fits the shape, as the client does
- **Mass** — mass in kg (0 = static/infinite mass, which is most LU objects)
- **Friction / Restitution** — surface physics material. LU uses friction 0, 0.5 and 1.5, and restitution 0.4
- **Collision Filter** — bitfield for collision layer/group filtering

### Exporting

**File > Export > Havok HKX (.hkx)**

Options:
- **Scope**: Selected objects only, entire scene, or active collection
- **Up Axis**: Z, or Y for collision made by hand with version 1.0

The exporter finds all objects marked as **Rigid Body Root**, builds their shape hierarchies from the Blender parent-child relationships, and writes a Havok 7.1 binary packfile.

## Shape types reference

| Shape Type | When to use |
|---|---|
| **Box** | Walls, platforms, crates, bricks — anything roughly box-shaped |
| **Sphere** | Balls, round objects, trigger volumes |
| **Capsule** | Character shapes, poles, elongated round objects |
| **Cylinder** | Pillars, pipes, round platforms |
| **Convex Hull** | Irregular shapes that are still convex (no holes/concavities) |
| **Triangle Mesh** | Complex geometry, terrain, anything with concavities |
| **List Container** | Parent that groups multiple child shapes into one rigid body |
| **MOPP Tree** | Like List but wrapped in a BVH tree (standard for LU). The add-on cannot build MOPP code, so a MOPP tree is exported as its child shape: the collision is the same, but slower to test |

## File format

The add-on reads every kind of `.hkx` that LEGO Universe ships.

Binary packfiles (magic `0x57E0E057`) from every Havok version LU uses:
4.5.0-r1, 5.1.0-r1, 6.5.0-r1, 7.0.0-r1 and 7.1.0-r1.

Tagged binary files (magic `0xCAB00D1E`; `hkx/tagged.py`), read with the
client's own stream rules.

It writes Havok-7.1.0-r1 packfiles (packfile version 7). These are rejected
with an error:
- other Havok versions;
- other layout rules;
- tagged streams the client could not read either.

Members are found by name in `hkx/hk_layouts.py`, which holds each version's
class layouts. The layouts come from the hkClass tables of the 1.10.64 client
(`legouniverse.exe`), laid out the way the client lays them out. That file is
generated by lu-assets (`src/havok/classes/gen_hk_classes.py --py`); do not
edit it.

The written files follow LU's own 7.1 files:
- the root container comes first and the header names it;
- `gravityFactor` is an hkHalf;
- velocity limits are hkUFloat8 codes from the client's table;
- MOPP code read from a file is written back unchanged;
- the version field ends in 0xFF and the section tags carry the same 0xFF
  byte, so the written file round-trips byte for byte through lu-assets'
  packfile container.

Every LU packfile with physics (6,306 files across the five versions) has been
read and written back with this add-on's reader and writer. In each case
lu-assets read the same rigid bodies and shapes from the written file as from
the original, and the written file passed lu-assets' `hkx_corpus_check`
checks: class signatures, object sizes, pointer slots, header and container
round trip. The same holds for the 1,101 LU tagged files with physics: the
add-on reads them, writes them as 7.1, and lu-assets reads the written
files back the same.

## Tests

The `hkx` package does not need Blender, so its tests run with plain Python:

```
python -m unittest discover -s tests -v
```

The import and export tests run in Blender. With folders after `--`, they also
import and export every file below them and list each field that differs:

```
blender -b --factory-startup --python tests/blender_test.py -- path/to/res/physics
```

Set `LU_HKX_CORPUS` to an `hkx-corpus.tsv` listing (one row per file, with an
`abs_path` column) to also read every LU packfile and tagged file in it and
write its physics back.

## License and credit

Copyright (C) 2026 [the LU-Rebuilt contributors](https://github.com/LU-Rebuilt). Free software under the [GNU General Public License, version 3 or later](LICENSE): use it, change it and pass it on, but keep the copyright line and the license, say what you changed, and offer the source code. What you make with it is yours; the license is about the program, not about your mods.

You do not have to name us anywhere else. If you would like to:

> Made with [LU Physics for Blender](https://github.com/LU-Rebuilt/blender-lu-physics) by the LU-Rebuilt contributors

LEGO and LEGO Universe are trademarks of the LEGO Group. This project is not affiliated with or endorsed by the LEGO Group, NetDevil or Gazillion Entertainment. The game's own files are not covered by this license.
