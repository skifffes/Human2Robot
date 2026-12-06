"""Compatibility shims for THIS env only (CentOS 7 / Python 3.12 / old deps).

Why these two patches exist
---------------------------
1. ``chumpy 0.70`` (needed by ``smplx`` to read the MANO ``*.pkl`` files) calls
   ``inspect.getargspec``, removed in Python 3.11.  ``getfullargspec`` returns
   the same ``.args`` attribute, so aliasing it is behaviour preserving.
2. ``chumpy/__init__.py`` does ``from numpy import bool, int, float, complex,
   object, unicode, str, nan, inf``.  NumPy >= 1.24 removed those aliases, so the
   import fails.  Re-adding them (as the builtin types) restores exactly the
   semantics chumpy expects -- these are Python builtins, not numpy dtypes, and
   chumpy only uses them for isinstance-style dispatch.

Both live in ``sitecustomize.py`` (env-local, imported automatically at
interpreter startup), so **no upstream source file is modified** and the change
cannot leak into another environment.
"""
import inspect

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

import numpy as _np

for _name, _value in (
    ("bool", bool),
    ("int", int),
    ("float", float),
    ("complex", complex),
    ("object", object),
    ("unicode", str),
    ("str", str),
):
    if not hasattr(_np, _name):
        setattr(_np, _name, _value)
