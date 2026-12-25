# Matrix helpers shared by the importer and the exporter.

from __future__ import annotations

import hashlib

import bpy
import numpy
from mathutils import Matrix


# LU's files are Y-up, Blender is Z-up. FROM_GAME turns the game's axes to
# Blender's, as LU Toolbox does: (x, y, z) becomes (x, -z, y).
FROM_GAME = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
TO_GAME = FROM_GAME.transposed()


def flat(m: Matrix) -> list[float]:
    """A 4x4 matrix as 16 numbers, row by row."""
    return [x for row in m for x in row]


def unflat(v: list[float]) -> Matrix:
    return Matrix((v[0:4], v[4:8], v[8:12], v[12:16]))


def same(a: Matrix, b: Matrix) -> bool:
    """Equal but for the rounding of Blender's 32-bit location, rotation and scale."""
    size = max(1.0, max(abs(x) for x in flat(b)))
    return all(abs(x - y) <= 2e-6 * size for x, y in zip(flat(a), flat(b)))


def own_local(obj: bpy.types.Object) -> Matrix:
    """The object's place under its parent. From the stored location, rotation
    and scale: matrix_local goes through both world matrices and is less exact,
    but only it knows about constraints."""
    if obj.constraints or obj.parent_type != "OBJECT":
        return obj.matrix_local.copy()
    return obj.matrix_parent_inverse @ obj.matrix_basis


def is_rigid(m: Matrix) -> bool:
    """Only a rotation and a translation, as a Havok transform must be."""
    r = m.to_3x3()
    rrt = r @ r.transposed()
    return r.determinant() > 0 and all(
        abs(rrt[i][j] - (1.0 if i == j else 0.0)) < 1e-4 for i in range(3) for j in range(3))


def split(m: Matrix) -> tuple[Matrix, Matrix]:
    """m as (rigid, rest): m = rigid @ rest. rest holds the scale and is the
    identity if there is none."""
    if is_rigid(m):
        return m.copy(), Matrix()
    loc, rot, _ = m.decompose()
    rigid = Matrix.Translation(loc) @ rot.to_matrix().to_4x4()
    return rigid, rigid.inverted() @ m


def mesh_digest(obj: bpy.types.Object) -> str:
    """Changes when the object's mesh is edited; '' for an empty."""
    if obj.type != "MESH":
        return ""
    mesh = obj.data
    co = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", co)
    idx = numpy.empty(len(mesh.loops), dtype=numpy.int32)
    mesh.loops.foreach_get("vertex_index", idx)
    starts = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    return hashlib.md5(co.tobytes() + idx.tobytes() + starts.tobytes()).hexdigest()
