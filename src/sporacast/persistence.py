"""Atomic, explicit state storage. Loading never unpickles Python objects."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def write_state(path, state):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError("object arrays are not permitted in model state")
            name = f"arrays/{len(arrays)}.npy"
            stream = io.BytesIO()
            np.save(stream, value, allow_pickle=False)
            payload = stream.getvalue()
            arrays[name] = payload
            return {"__array__": name, "sha256": hashlib.sha256(payload).hexdigest()}
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, tuple):
            return {"__tuple__": [encode(item) for item in value]}
        if isinstance(value, list):
            return [encode(item) for item in value]
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("model state requires string mapping keys")
            return {"__mapping__": [[key, encode(item)] for key, item in value.items()]}
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise TypeError(f"unsupported model-state value: {type(value).__name__}")

    document = {"format": "sporacast-state-2", "state": encode(state)}
    payload = json.dumps(document, allow_nan=False, separators=(",", ":")).encode()
    descriptor, temporary = tempfile.mkstemp(prefix=".model-", suffix=".tmp", dir=path)
    try:
        with os.fdopen(descriptor, "wb") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("state.json", payload)
                for name, content in arrays.items():
                    archive.writestr(name, content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path / "model.zip")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_state(path):
    with zipfile.ZipFile(Path(path) / "model.zip") as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate model-state archive members")
        document = json.loads(archive.read("state.json"))
        if document.get("format") != "sporacast-state-2":
            raise ValueError("unsupported model-state version")

        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"__mapping__"}:
                    pairs = value["__mapping__"]
                    if not isinstance(pairs, list) or any(
                        not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
                        for pair in pairs
                    ):
                        raise ValueError("invalid model-state mapping")
                    if len({pair[0] for pair in pairs}) != len(pairs):
                        raise ValueError("duplicate model-state mapping keys")
                    return {key: decode(item) for key, item in pairs}
                if set(value) == {"__array__", "sha256"}:
                    name = value["__array__"]
                    if (
                        not isinstance(name, str)
                        or name not in names
                        or not name.startswith("arrays/")
                    ):
                        raise ValueError("invalid model-state array reference")
                    content = archive.read(name)
                    if hashlib.sha256(content).hexdigest() != value["sha256"]:
                        raise ValueError("model-state array checksum mismatch")
                    return np.load(io.BytesIO(content), allow_pickle=False)
                if set(value) == {"__tuple__"}:
                    return tuple(decode(item) for item in value["__tuple__"])
                raise ValueError("invalid model-state value")
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value

        return decode(document["state"])
