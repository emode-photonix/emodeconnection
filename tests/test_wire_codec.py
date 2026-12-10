"""The shared wire codec: which values cross the wire, and how arrays are read.

Both sides of the connection encode and decode values with `emode.codec`. Before
it, a value the encoder did not recognize went out as None (a NumPy integer, a
complex number), and a malformed array raised a bare ValueError or
TypeError instead of an `EModeError`.
"""

from __future__ import annotations

import base64
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from emode import codec, compat
from emode.emodeclient import obj_hook
from emode.types import EModeError, serialize


def _round_trip(value: Any, *, ndarray: bool = True) -> Any:
    wire = json.dumps(serialize({"x": value}, ndarray=ndarray))
    return json.loads(wire, object_hook=obj_hook)["x"]


def _encoded(data: bytes, dtype: str, shape: Any) -> dict[str, Any]:
    return {"__ndarray__": base64.b64encode(data).decode(), "dtype": dtype, "shape": shape}


# Scalars


@pytest.mark.parametrize(
    "value, native",
    [
        (np.int8(-3), int),
        (np.int32(7), int),
        (np.int64(2**40), int),
        (np.uint16(9), int),
        (np.float16(0.5), float),
        (np.float32(0.25), float),
        (np.float64(0.1), float),
        (np.bool_(True), bool),
        (np.str_("TE"), str),
    ],
    ids=lambda v: type(v).__name__,
)
@pytest.mark.parametrize("ndarray", [True, False], ids=["ndarray-wire", "list-wire"])
def test_a_numpy_scalar_crosses_as_its_python_value(value: Any, native: type, ndarray: bool) -> None:
    back = _round_trip(value, ndarray=ndarray)
    assert back == value
    assert type(back) is native


@pytest.mark.parametrize(
    "value", [1.5 + 0.01j, np.complex64(1.5 + 0.25j), np.complex128(-2 - 3j)], ids=type
)
def test_a_complex_scalar_crosses_as_a_complex_value(value: Any) -> None:
    back = _round_trip(value)
    assert isinstance(back, (complex, np.complexfloating))  # np.complex64 keeps its dtype
    assert back == value


def test_a_complex_scalar_cannot_go_as_a_list() -> None:
    with pytest.raises(TypeError, match="complex"):
        serialize({"x": 1 + 1j}, ndarray=False)


def test_a_complex_scalar_argument_needs_an_emode_that_reads_ndarray() -> None:
    # An older EMode gets the list form, which has no complex value, so the call
    # is refused before it is sent, as for a complex array.
    assert compat.array_arguments({"neff": 1.5 + 0.1j, "n": np.int64(2)}) == {"neff": True}


def test_a_complex_scalar_is_a_zero_dimensional_array_on_the_wire() -> None:
    # A client older than this codec decodes it with frombuffer(...).reshape([]),
    # a 0-d array that still behaves as the number.
    wire = codec.encode_value(np.complex128(1 + 2j), ndarray=True)
    assert wire["shape"] == [] and wire["dtype"] == "complex128"
    old = np.frombuffer(base64.b64decode(wire["__ndarray__"]), wire["dtype"]).reshape(wire["shape"])
    assert old == 1 + 2j


# Containers and other values


@pytest.mark.parametrize("value", [{3, 1, 2}, frozenset({"a"})], ids=["set", "frozenset"])
def test_a_set_cannot_cross_since_its_order_is_not_stable(value: Any) -> None:
    # A set's iteration order varies between processes, so the same value would
    # serialize differently. A list says what order the caller meant.
    with pytest.raises(TypeError, match="set"):
        codec.encode_value(value, ndarray=True)
    with pytest.raises(TypeError, match="set"):
        serialize({"x": value}, ndarray=True)


def test_an_array_inside_a_tuple_is_encoded() -> None:
    back = _round_trip((np.array([1.0, 2.0]), np.int64(4)))
    np.testing.assert_array_equal(back[0], [1.0, 2.0])
    assert back[1] == 4 and type(back[1]) is int


def test_a_path_crosses_as_its_string() -> None:
    assert _round_trip(Path("a") / "b.eph") == os.path.join("a", "b.eph")


@pytest.mark.parametrize(
    "array", [np.array(["TE", "TM"]), np.array(["a", 1], dtype=object)], ids=["str", "object"]
)
def test_an_array_of_strings_or_objects_crosses_as_a_list(array: np.ndarray) -> None:
    assert _round_trip(array) == array.tolist()


@pytest.mark.parametrize(
    "value", [object(), np.datetime64("2026-01-01"), b"bytes", Decimal("1.5")],
    ids=["object", "datetime64", "bytes", "Decimal"],
)
def test_a_value_the_wire_cannot_carry_raises_and_is_never_sent_as_none(value: Any) -> None:
    with pytest.raises(TypeError, match=type(value).__name__):
        codec.encode_value(value, ndarray=True)
    with pytest.raises(TypeError):
        json.dumps(serialize({"x": value}, ndarray=True))


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8, reason="long double is float64 here")
def test_a_long_double_cannot_cross_since_the_other_side_may_not_have_it() -> None:
    with pytest.raises(TypeError):
        codec.encode_value(np.ones(2, dtype=np.longdouble), ndarray=True)
    with pytest.raises(TypeError):
        codec.encode_value(np.longdouble(1), ndarray=True)


@pytest.mark.parametrize("value", ["s", 1, 2.5, True, None])
def test_a_value_json_carries_is_left_alone(value: Any) -> None:
    back = _round_trip(value)
    assert back == value and type(back) is type(value)


def test_the_wire_form_is_always_named() -> None:
    # Which form an array takes depends on the EMode at the other end, so
    # neither function picks one for the caller.
    with pytest.raises(TypeError, match="ndarray"):
        codec.encode_value(np.arange(2.0))  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="ndarray"):
        serialize({"x": np.arange(2.0)})  # type: ignore[call-arg]


def _object_array(*items: Any) -> np.ndarray:
    array = np.empty(len(items), dtype=object)
    array[:] = items
    return array


def _holds_ndarray(wire: Any) -> bool:
    if isinstance(wire, dict):
        return "__ndarray__" in wire or any(_holds_ndarray(v) for v in wire.values())
    if isinstance(wire, list):
        return any(_holds_ndarray(v) for v in wire)
    return False


@pytest.mark.parametrize(
    "make",
    [
        lambda: np.arange(3.0),
        lambda: np.arange(3, dtype=np.int32),
        lambda: np.array([True]),
        lambda: np.array([1 + 1j]),
        lambda: 1 + 2j,
        lambda: np.complex64(1),
        lambda: np.array(["TE", "TM"]),
        lambda: _object_array("a", 1),
        lambda: _object_array(np.arange(2.0), "a"),
        lambda: _object_array(np.array([1j]), "a"),
        lambda: np.float64(1.0),
        lambda: np.int64(2),
        lambda: "s",
        lambda: [np.arange(2.0)],
        lambda: {"k": 1 + 1j},
        lambda: (np.zeros(1), 3),
    ],
    ids=[
        "float-array", "int-array", "bool-array", "complex-array", "complex",
        "complex64", "str-array", "object-array", "object-array-of-arrays",
        "object-array-of-complex", "float64", "int64", "str", "list-of-arrays",
        "dict-of-complex", "tuple-of-arrays",
    ],
)
def test_the_version_gate_agrees_with_the_codec(make: Any) -> None:
    # The gate (compat.array_arguments) decides which arguments need an EMode that
    # reads __ndarray__, and which cannot go at all without it. Both must match what
    # the codec actually sends.
    sends_ndarray = _holds_ndarray(serialize({"x": make()}, ndarray=True)["x"])
    try:
        serialize({"x": make()}, ndarray=False)
        list_form_carries = True
    except TypeError:
        list_form_carries = False
    gate = compat.array_arguments({"x": make()})
    assert ("x" in gate) == sends_ndarray
    assert gate.get("x", False) == (not list_form_carries)


@pytest.mark.parametrize(
    "array",
    [np.arange(6.0).reshape(2, 3).T, np.asfortranarray(np.arange(6.0).reshape(2, 3))],
    ids=["transposed", "fortran-order"],
)
def test_a_non_contiguous_array_round_trips(array: np.ndarray) -> None:
    # A strided slice is covered in test_ndarray_arguments.py.
    assert not array.flags["C_CONTIGUOUS"]
    back = _round_trip(array)
    assert back.shape == array.shape
    np.testing.assert_array_equal(back, array)


# Reading an array


@pytest.mark.parametrize("dtype", ["float64", "complex128", "int32", "bool", "<f4", ">i8"])
def test_a_decoded_array_is_a_writable_copy(dtype: str) -> None:
    array = np.arange(6).astype(dtype).reshape(2, 3)
    back = codec.decode_ndarray(codec.encode_ndarray(array))
    assert back.dtype == array.dtype and back.shape == (2, 3)
    np.testing.assert_array_equal(back, array)
    back[0, 0] = 1  # a read-only frombuffer view raises here
    assert back.flags["WRITEABLE"]


def test_a_reply_array_is_writable() -> None:
    back = _round_trip(np.arange(3.0))
    back[0] = 5.0
    assert back[0] == 5.0


def test_a_zero_dimensional_array_decodes_as_its_scalar() -> None:
    back = codec.decode_ndarray(codec.encode_ndarray(np.array(2.5)))
    assert not isinstance(back, np.ndarray)
    assert back == 2.5


@pytest.mark.parametrize(
    "encoded, match",
    [
        (_encoded(np.zeros(3).tobytes(), "float64", [4]), "shape"),
        (_encoded(b"\0" * 7, "float64", [1]), "shape"),
        (_encoded(b"", "nonsense", [0]), "dtype"),
        (_encoded(b"", "object", [0]), "dtype"),
        (_encoded(b"", "<U3", [0]), "dtype"),
        (_encoded(b"", "float128", [0]), "dtype"),
        (_encoded(b"", "float64", [-1]), "shape"),
        (_encoded(b"", "float64", "3"), "shape"),
        (_encoded(b"", "float64", [1.5]), "shape"),
        ({"__ndarray__": "not base64!", "dtype": "float64", "shape": [1]}, "data"),
        ({"__ndarray__": "", "shape": [0]}, "dtype"),
    ],
    ids=[
        "short-for-shape",
        "not-whole-elements",
        "unknown-dtype",
        "object-dtype",
        "str-dtype",
        "float128",
        "negative-shape",
        "shape-not-a-list",
        "shape-not-ints",
        "bad-base64",
        "no-dtype",
    ],
)
def test_a_malformed_array_is_an_emode_error(encoded: dict[str, Any], match: str) -> None:
    with pytest.raises(EModeError, match=match):
        codec.decode_ndarray(encoded)


def test_the_hook_decodes_an_array_and_leaves_any_other_dict_alone() -> None:
    wire = json.dumps({"a": codec.encode_ndarray(np.arange(2.0)), "b": {"c": 1}})
    back = json.loads(wire, object_hook=codec.ndarray_hook)
    np.testing.assert_array_equal(back["a"], [0.0, 1.0])
    assert back["b"] == {"c": 1}


def test_a_malformed_array_in_a_reply_is_an_emode_error() -> None:
    wire = json.dumps({"x": _encoded(b"\0" * 7, "float64", [1])})
    with pytest.raises(EModeError):
        json.loads(wire, object_hook=obj_hook)


def test_an_object_array_from_an_older_emode_is_still_read_as_none() -> None:
    # An EMode before this codec encoded an object array's pointers, which mean
    # nothing here. The client has always read that as None.
    assert obj_hook({"__ndarray__": "AAAA", "dtype": "object", "shape": [1]}) is None
