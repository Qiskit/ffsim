# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Serialization.

Functions for converting ffsim objects to and from dictionaries and JSON files.
See :doc:`/how-to-guides/save-and-load-objects`.
"""

from __future__ import annotations

import base64
import bz2
import dataclasses
import gzip
import inspect
import json
import lzma
import math
import operator
import os
import pathlib
from typing import Any, Callable, TypeVar

import numpy as np

from ffsim._lib import FermionOperator

_T = TypeVar("_T", bound=type)


@dataclasses.dataclass(frozen=True)
class _Entry:
    name: str
    # The keys that encode produces and decode accepts.
    fields: frozenset[str]
    encode: Callable[[Any], dict[str, Any]]
    decode: Callable[[dict[str, Any]], Any]


# Registered classes, by serialized name and by class.
_REGISTRY: dict[str, type] = {}
_ENTRIES: dict[type, _Entry] = {}

# Type tags that _encode_value uses for values that are not registered classes.
_RESERVED_TYPE_NAMES = frozenset({"float", "ndarray", "complex", "tuple", "dict"})


def _register_serializable(*, name: str) -> Callable[[_T], _T]:
    """Register an ffsim dataclass or named tuple as serializable by
    :func:`to_json_dict` and :func:`from_json_dict`.

    This is for ffsim's own classes only and is not part of the public API.

    A dataclass is serialized as its ``init`` fields and a named tuple as its fields,
    and both are reconstructed by calling the constructor. If the constructor accepts
    a ``validate`` argument, it is passed ``validate=False``. For a dataclass, place
    this decorator above ``@dataclasses.dataclass``.

    Fields are part of the file format. A field added to a registered class must
    have a default value so that files written before it was added can still be
    loaded. Renaming or removing a field makes existing files unreadable.

    Args:
        name: The name to store in the serialized representation. It is part of the
            file format, so changing it makes existing files unreadable.

    Returns:
        A decorator that registers and returns the class unmodified.
    """

    def decorator(cls: _T) -> _T:
        if dataclasses.is_dataclass(cls):
            encode = _encode_dataclass
            fields = frozenset(
                field.name for field in dataclasses.fields(cls) if field.init
            )
        elif issubclass(cls, tuple) and hasattr(cls, "_fields"):
            encode = _encode_named_tuple
            fields = frozenset(cls._fields)
        else:
            raise TypeError(f"{cls} must be a dataclass or a named tuple.")
        # Validation arguments are init-only, so they are not serialized. Validating
        # again on load would use the default tolerances, which would reject an
        # object that was constructed with validate=False or looser tolerances.
        has_validate = "validate" in inspect.signature(cls).parameters
        kwargs = {"validate": False} if has_validate else {}

        def decode(data: dict[str, Any]) -> Any:
            return cls(**data, **kwargs)

        _register(cls, _Entry(name, fields, encode, decode))
        return cls

    return decorator


def _register(cls: type, entry: _Entry) -> None:
    registered = _REGISTRY.get(entry.name)
    if registered is not None and registered is not cls:
        raise ValueError(
            f"Cannot register {cls} under the name {entry.name!r} because "
            f"{registered} is already registered under that name."
        )
    _REGISTRY[entry.name] = cls
    _ENTRIES[cls] = entry


def _encode_dataclass(obj: Any) -> dict[str, Any]:
    return {
        field.name: getattr(obj, field.name)
        for field in dataclasses.fields(obj)
        if field.init
    }


def _encode_named_tuple(obj: Any) -> dict[str, Any]:
    return obj._asdict()


def _encode_ndarray(val: np.ndarray) -> dict[str, Any]:
    if val.dtype.kind not in "biufc":
        raise TypeError(f"Could not serialize a NumPy array with dtype {val.dtype!r}.")
    # Extended precision types, such as np.longdouble on x86-64 Linux, have a size
    # and memory layout that depend on the platform, so a file containing them could
    # not be read on other platforms.
    if val.dtype.itemsize > (16 if val.dtype.kind == "c" else 8):
        raise TypeError(
            f"Could not serialize a NumPy array with dtype {val.dtype!r}: "
            "extended precision types are not portable across platforms."
        )
    return {
        "__type__": "ndarray",
        # dtype.str includes the byte order.
        "dtype": val.dtype.str,
        "shape": list(val.shape),
        # tobytes returns the data in C order, whatever the memory layout.
        "data": base64.b64encode(val.tobytes()).decode("ascii"),
    }


def _decode_ndarray(data: dict[str, Any]) -> np.ndarray:
    buffer = base64.b64decode(data["data"])
    array = np.frombuffer(buffer, dtype=np.dtype(data["dtype"]))
    # frombuffer returns a read-only view of the decoded bytes, so make a copy.
    return array.reshape(data["shape"]).copy()


def _encode_fermion_operator(val: FermionOperator) -> dict[str, Any]:
    # The keys are tuples, which cannot be used as JSON object keys, so the
    # coefficients are stored as a list of key-value pairs. The operator iterates
    # over its terms in an order that varies between processes, so the terms are
    # sorted to make the output deterministic. Terms are unique, so sorting by term
    # alone never compares coefficients.
    return {
        "coeffs": [
            [[list(action) for action in term], coeff]
            for term, coeff in sorted(val.items(), key=operator.itemgetter(0))
        ]
    }


def _decode_fermion_operator(data: dict[str, Any]) -> FermionOperator:
    return FermionOperator(
        {
            tuple(
                (bool(action), bool(spin), int(orb)) for action, spin, orb in term
            ): coeff
            for term, coeff in data["coeffs"]
        }
    )


def _encode_value(val: Any) -> Any:
    """Recursively encode a value into a JSON-compatible representation.

    Supported values are ``None``, Booleans, integers, floats, complex numbers,
    strings, lists, tuples, dictionaries with string keys, NumPy arrays and scalars
    with Boolean or numeric dtypes, and serializable ffsim objects. NumPy array
    subclasses are stored as plain arrays, and NumPy scalars are stored as Python
    scalars. Extended precision NumPy arrays and scalars, such as ``np.longdouble``
    and ``np.clongdouble`` on platforms where they are wider than ``np.float64`` and
    ``np.complex128``, are unsupported.
    """
    if type(val) is float and not math.isfinite(val):
        # JSON has no representation for these values. json.dumps would write the
        # tokens NaN, Infinity, and -Infinity, which strict JSON parsers reject.
        # repr gives "nan", "inf", or "-inf", which float() parses.
        return {"__type__": "float", "value": repr(val)}
    if val is None or type(val) in (bool, int, float, str):
        return val
    if isinstance(val, np.generic):
        scalar = val.item()
        if isinstance(scalar, np.generic):
            raise TypeError(
                f"Could not serialize a NumPy scalar with dtype {val.dtype!r}: "
                "there is no equivalent Python scalar type."
            )
        return _encode_value(scalar)
    # Subclasses, such as PySCF's FCIvector, are stored as plain arrays.
    if isinstance(val, np.ndarray):
        return _encode_ndarray(val)
    if type(val) is complex:
        return {
            "__type__": "complex",
            "real": _encode_value(val.real),
            "imag": _encode_value(val.imag),
        }
    # Exact type checks keep subclasses, such as named tuples, from being silently
    # encoded as their base type.
    if type(val) is tuple:
        return {"__type__": "tuple", "values": [_encode_value(v) for v in val]}
    if type(val) is list:
        return [_encode_value(v) for v in val]
    if type(val) is dict:
        for key in val:
            # JSON object keys are strings, and json.dumps would silently convert
            # other keys, such as integers, to strings.
            if type(key) is not str:
                raise TypeError(
                    f"Could not serialize a dictionary with a key of type {type(key)}: "
                    f"{key!r}\nOnly dictionaries with string keys are supported."
                )
        return {
            "__type__": "dict",
            "items": {key: _encode_value(v) for key, v in val.items()},
        }
    if type(val) in _ENTRIES:
        return to_json_dict(val)
    raise TypeError(
        f"Could not serialize object of type {type(val)}: {val!r}\n"
        "The object was neither a supported primitive type nor a serializable "
        "ffsim type."
    )


def _decode_value(val: Any) -> Any:
    """Recursively decode a value produced by ``_encode_value``."""
    if type(val) is list:
        return [_decode_value(v) for v in val]
    if type(val) is not dict:
        return val
    # A dictionary without a type tag is passed to from_json_dict, which raises a
    # descriptive error.
    type_name = val.get("__type__")
    if type_name == "ndarray":
        return _decode_ndarray(val)
    if type_name == "float":
        return float(val["value"])
    if type_name == "complex":
        return complex(_decode_value(val["real"]), _decode_value(val["imag"]))
    if type_name == "tuple":
        return tuple(_decode_value(v) for v in val["values"])
    if type_name == "dict":
        return {key: _decode_value(v) for key, v in val["items"].items()}
    return from_json_dict(val)


def to_json_dict(obj: Any) -> dict[str, Any]:
    """Convert an object to a JSON-compatible dictionary.

    Supported objects are instances of ffsim's public dataclasses, such as the
    Hamiltonian, ansatz operator, :class:`StateVector`, and :class:`MolecularData`
    classes, as well as :class:`ProductStateSum` and :class:`FermionOperator`. The
    dictionary stores the type's name in ``__type__`` alongside the object's encoded
    fields.

    This function is for embedding ffsim objects in JSON data of your own design.
    To save containers of objects to a file, such as a dictionary that holds an
    ansatz operator and its energy, use :func:`to_json` instead.

    Args:
        obj: The object to convert.

    Returns:
        The dictionary representation of the object.
    """
    entry = _ENTRIES.get(type(obj))
    if entry is None:
        if type(obj) in (list, tuple, dict):
            raise TypeError(
                f"Could not serialize object of type {type(obj)}.\n"
                "to_json_dict only converts a single ffsim object. To save "
                "containers, use to_json."
            )
        raise TypeError(
            f"Could not serialize object of type {type(obj)}.\n"
            "Only ffsim's own types can be serialized."
        )
    return {
        "__type__": entry.name,
        **{key: _encode_value(val) for key, val in entry.encode(obj).items()},
    }


def from_json_dict(data: dict[str, Any]) -> Any:
    """Reconstruct an object from the dictionary representation produced by
    :func:`to_json_dict`.

    Args:
        data: The dictionary representation of the object.

    Returns:
        The reconstructed object.
    """
    if not isinstance(data, dict):
        raise TypeError(
            f"Could not deserialize an object of type {type(data)}. from_json_dict "
            "only accepts a single dictionary produced by to_json_dict."
        )
    if "__type__" not in data:
        raise TypeError(
            "Could not deserialize a dictionary with no __type__ key. Only "
            "dictionaries produced by to_json_dict can be deserialized."
        )
    type_name = data["__type__"]
    if type_name in _RESERVED_TYPE_NAMES:
        raise TypeError(
            f"Could not deserialize a dictionary with __type__ {type_name!r}. That "
            "tag marks a built-in value encoded by to_json, not an object produced "
            "by to_json_dict. Load files written by to_json with from_json."
        )
    cls = _REGISTRY.get(type_name)
    if cls is None:
        raise TypeError(
            f"Could not deserialize an object of type {type_name!r}.\n"
            "This version of ffsim does not recognize that type name. If the data was "
            "written by a newer version of ffsim, you may need to upgrade."
        )
    entry = _ENTRIES[cls]
    unknown = data.keys() - entry.fields - {"__type__"}
    if unknown:
        raise TypeError(
            f"Could not deserialize an object of type {type_name!r} because it has "
            f"fields this version of ffsim does not recognize: {sorted(unknown)}.\n"
            "If the data was written by a newer version of ffsim, you may need to "
            "upgrade."
        )
    fields = {key: _decode_value(val) for key, val in data.items() if key != "__type__"}
    return entry.decode(fields)


_OPEN_FUNCS: dict[str | None, Callable] = {
    None: open,
    "gzip": gzip.open,
    "bz2": bz2.open,
    "lzma": lzma.open,
}

_EXTENSIONS = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".xz": "lzma",
    ".lzma": "lzma",
}


def _resolve_compression(
    file: str | bytes | os.PathLike, compression: str | None
) -> str | None:
    if compression != "infer" and compression not in _OPEN_FUNCS:
        raise ValueError(
            f"Unsupported compression algorithm: {compression!r}. Supported options "
            'are "gzip", "bz2", "lzma", "infer", or None for no compression.'
        )
    if compression != "infer":
        return compression
    return _EXTENSIONS.get(pathlib.Path(os.fsdecode(file)).suffix.lower())


def _dump(
    payload: bytes, file: str | bytes | os.PathLike, compression: str | None
) -> None:
    compression = _resolve_compression(file, compression)
    with open(file, "wb") as f:
        if compression is None:
            f.write(payload)
            return
        if compression == "gzip":
            # By default, gzip stores the current time and the file name in its
            # header, so saving the same object twice would give different files.
            # mtime=0 means no timestamp, and an empty filename omits the name.
            stream = gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0)
        else:
            stream = _OPEN_FUNCS[compression](f, "wb")
        with stream:
            stream.write(payload)


def _load(file: str | bytes | os.PathLike, compression: str | None) -> Any:
    compression = _resolve_compression(file, compression)
    with open(file, "rb") as f:
        if compression is None:
            return json.load(f)
        # Read through a decompressing stream so that the compressed bytes are not
        # buffered separately. json.load still reads the whole decompressed text
        # into memory before parsing it.
        with _OPEN_FUNCS[compression](f, "rb") as stream:
            return json.load(stream)


def to_json(
    obj: Any, file: str | bytes | os.PathLike, compression: str | None = "infer"
) -> None:
    """Serialize an object to a (possibly compressed) JSON file.

    The object can be any object supported by :func:`to_json_dict`, or a container
    that holds such objects alongside other data. Supported containers are lists,
    tuples, and dictionaries with string keys, and they can be nested. Other supported
    values are ``None``, Booleans, integers, floats, complex numbers, strings, and
    NumPy arrays and scalars with Boolean or numeric dtypes.

    Args:
        obj: The object to serialize.
        file: The file path to write to.
        compression: The compression algorithm to use: ``"gzip"``, ``"bz2"``,
            ``"lzma"``, or ``None`` for no compression. The default, ``"infer"``,
            chooses it from the file extension: ``.gz`` for gzip, ``.bz2`` for bz2,
            ``.xz`` or ``.lzma`` for lzma, and no compression for any other
            extension.
    """
    # _encode_value tags non-finite floats, so allow_nan=False only guards against
    # writing invalid JSON if one is missed.
    payload = json.dumps(_encode_value(obj), separators=(",", ":"), allow_nan=False)
    _dump(payload.encode(), file, compression)


def from_json(
    file: str | bytes | os.PathLike, compression: str | None = "infer"
) -> Any:
    """Load an object from a (possibly compressed) JSON file.

    Containers written by :func:`to_json` are reconstructed along with the objects
    they hold.

    Args:
        file: The file path to read from.
        compression: The compression algorithm that was used to compress the file:
            ``"gzip"``, ``"bz2"``, ``"lzma"``, or ``None`` for no compression. The
            default, ``"infer"``, chooses it from the file extension, in the same
            way as :func:`to_json`.

    Returns:
        The deserialized object.
    """
    data = _load(file, compression)
    if type(data) is dict and "__type__" not in data:
        # The current format tags every dictionary, so an untagged one was written
        # either by ffsim 0.0.86 or earlier, which wrote MolecularData objects with no
        # type tag, or by other code, such as the standard json module writing a
        # dictionary that holds the output of to_json_dict.
        if _LEGACY_MOLECULAR_DATA_KEYS.issubset(data):
            from ffsim.molecular_data import MolecularData

            return MolecularData._from_json_legacy_(data)
        raise TypeError(
            f"Could not load {os.fsdecode(file)!r} because it was not written by "
            "ffsim.to_json. If it holds dictionaries produced by ffsim.to_json_dict, "
            "load it with the json module and pass those dictionaries to "
            "ffsim.from_json_dict."
        )
    return _decode_value(data)


# Fields that MolecularData files written by ffsim 0.0.86 and earlier always contain.
_LEGACY_MOLECULAR_DATA_KEYS = frozenset(
    ["core_energy", "one_body_integrals", "two_body_integrals", "norb", "nelec"]
)


_register(
    FermionOperator,
    _Entry(
        "ffsim.FermionOperator",
        frozenset({"coeffs"}),
        _encode_fermion_operator,
        _decode_fermion_operator,
    ),
)
