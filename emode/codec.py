"""The values that cross the wire, and how a NumPy value is written and read.

Both sides of the connection encode and decode with this module, so it is the
one definition of the wire's values. JSON carries strings, numbers, booleans,
None, lists and dicts as they are. Beyond those:

- a NumPy scalar crosses as its Python value
- a numeric array crosses as `__ndarray__`: base64 data with its dtype and shape
- a complex scalar crosses as a 0-d `__ndarray__`, which decodes back to the number
  (a client older than this module reads it as a 0-d array)
- a tuple crosses as a list, a path as its string, and a string or
  object array as the list of its values

Anything else raises `TypeError` rather than being sent as None, a set
included: its order varies between processes, so the same value would not
always serialize the same way. A malformed `__ndarray__` raises `EModeError`.
"""

from __future__ import annotations

import base64
import binascii
import math
import os
from typing import Any

import numpy as np


# the dtype kinds `__ndarray__` carries: bool, signed and unsigned int, float, complex
NDARRAY_KINDS = "biufc"


def carried(dtype: np.dtype) -> bool:
    """Whether `__ndarray__` carries `dtype`: numeric, and no wider than float64 or complex128.

    A long double (float128, complex256) exists on some platforms and not on others,
    so the side that reads it may have no such dtype.
    """
    return dtype.kind in NDARRAY_KINDS and dtype.itemsize <= (16 if dtype.kind == "c" else 8)


def encode_ndarray(array: np.ndarray) -> dict[str, Any]:
    """`array` as the `__ndarray__` encoding: base64 data with its dtype and shape."""
    # not `ascontiguousarray`, which makes a 0-d array 1-d
    contiguous = array if array.flags["C_CONTIGUOUS"] else array.copy(order="C")
    return {
        "__ndarray__": base64.b64encode(contiguous.data).decode(),
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
    }


def decode_ndarray(encoded: dict[str, Any]) -> np.ndarray | np.generic:
    """The array an `__ndarray__` dict holds, as a writable copy.

    A 0-d array decodes to its scalar, which is how a complex number crosses.
    Raises `EModeError` when the wire does not carry the dtype (`carried`), the shape is not a list
    of non-negative ints, or the data does not fill the shape exactly.
    """
    from .types import EModeError  # types imports this module

    try:
        dtype = np.dtype(encoded["dtype"])
    except (KeyError, TypeError) as e:
        raise EModeError(
            f"an array could not be read: its dtype {encoded.get('dtype')!r} is not one EMode knows"
        ) from e
    if not carried(dtype):
        raise EModeError(
            f"an array could not be read: its dtype {encoded['dtype']!r} is not one the wire carries"
        )
    shape = encoded.get("shape")
    if not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape):
        raise EModeError(f"an array could not be read: its shape {shape!r} is not a list of sizes")
    try:
        data = base64.b64decode(encoded["__ndarray__"], validate=True)
    except (binascii.Error, TypeError, ValueError) as e:
        raise EModeError("an array could not be read: its data is not base64") from e
    if len(data) != math.prod(shape) * dtype.itemsize:
        raise EModeError(
            f"an array could not be read: {len(data)} bytes of {dtype} do not fill the shape {shape}"
        )
    # a copy: `frombuffer` is read-only, and the receiver may write to the array
    array = np.frombuffer(data, dtype).reshape(shape).copy()
    return array[()] if array.ndim == 0 else array


def ndarray_hook(dct: dict[str, Any]) -> Any:
    """`json.loads`'s `object_hook`: an `__ndarray__` dict becomes its array (`decode_ndarray`)."""
    return decode_ndarray(dct) if "__ndarray__" in dct else dct


def ndarray_form(value: Any) -> bool:
    """Whether `encode_value` sends `value` as `__ndarray__` to an EMode that reads it.

    A numeric array and a complex scalar do. A string or object array goes as a
    list, though the values inside an object array may be arrays themselves.
    """
    return (
        isinstance(value, np.ndarray) and value.dtype.kind in NDARRAY_KINDS
    ) or isinstance(value, (complex, np.complexfloating))


def encode_value(value: Any, *, ndarray: bool) -> Any:
    """`value`, which JSON does not carry as it is, in the form the wire carries.

    The result may itself hold values for this function (a tuple's items, an
    object array's values), so a caller encodes it again, as `json.dumps` does
    with what its `default` returns. With `ndarray` False (an EMode older than
    1.0.8 reads requests only in that form), a numeric array goes as the list
    of its squeezed values, and a complex value cannot go at all. The caller
    always says which, since it depends on the EMode at the other end.

    Raises `TypeError` naming the type of a value the wire cannot carry.
    """
    if ndarray_form(value):
        array = np.asarray(value)
        if not carried(array.dtype):
            raise TypeError(f"a {type(value).__name__} of {array.dtype} cannot cross the wire")
        if ndarray:
            return encode_ndarray(array)
        if array.dtype.kind == "c":
            raise TypeError("a complex value needs the __ndarray__ form")
        return np.squeeze(array).tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic) and value.dtype.kind in "biuU":
        return value.item()
    if isinstance(value, np.floating) and value.dtype.itemsize <= 8:
        return float(value)
    if isinstance(value, (set, frozenset)):
        raise TypeError(
            f"a {type(value).__name__} cannot cross the wire, since its order is not stable: send a list"
        )
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"{type(value).__name__} cannot cross the wire")
