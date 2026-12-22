# What an imported object keeps from its .hkx file, as text for a Blender
# property (it is saved with the .blend). Blender has no place for most of a
# rigid body's members, so the exporter starts from these records and changes
# only what was edited.
#
# The text is JSON (never pickle: .blend files are shared), zlib-packed and in
# base64.

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import fields, is_dataclass

from . import types as T

_CLASSES = {c.__name__: c for c in (
    T.Vec4, T.Quat, T.Transform, T.FourTransposedPoints, T.Triangle, T.MoppCode, T.ShapeInfo,
    T.MaterialInfo, T.MotionState, T.MotionInfo, T.RigidBodyInfo)}
_ENUMS = {("ShapeInfo", "type"): T.ShapeType, ("MotionInfo", "type"): T.MotionType}
# Rebuilt from the object tree, or only meaningful inside the file they came from
_SKIP = {("ShapeInfo", "children"), ("ShapeInfo", "data_offset"), ("ShapeInfo", "mopp_code_offset"),
         ("RigidBodyInfo", "shape"), ("RigidBodyInfo", "data_offset"), ("RigidBodyInfo", "shape_offset")}


def _encode(v):
    if is_dataclass(v):
        name = type(v).__name__
        return [name, {f.name: _encode(getattr(v, f.name)) for f in fields(v) if (name, f.name) not in _SKIP}]
    if isinstance(v, bytes):
        return ["bytes", base64.b64encode(v).decode("ascii")]
    if isinstance(v, (list, tuple)):
        return ["list", [_encode(x) for x in v]]
    if isinstance(v, dict):
        return ["dict", {k: _encode(x) for k, x in v.items()}]
    return v


def _decode(v):
    if not isinstance(v, list):
        return v
    kind, body = v
    if kind == "bytes":
        return base64.b64decode(body)
    if kind == "list":
        return [_decode(x) for x in body]
    if kind == "dict":
        return {k: _decode(x) for k, x in body.items()}
    cls = _CLASSES[kind]
    known = {f.name for f in fields(cls)}
    kw = {k: _decode(x) for k, x in body.items() if k in known}
    for (owner, name), enum in _ENUMS.items():
        if owner == kind and name in kw:
            kw[name] = enum(kw[name])
    return cls(**kw)


def pack(record: dict) -> str:
    return base64.b64encode(zlib.compress(json.dumps(_encode(record)).encode("utf-8"))).decode("ascii")


def unpack(text: str) -> dict | None:
    """The record, or None if there is none or it cannot be read."""
    if not text:
        return None
    try:
        return _decode(json.loads(zlib.decompress(base64.b64decode(text))))
    except (ValueError, KeyError, TypeError, zlib.error):
        return None
