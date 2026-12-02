"""Digest verification and crash-safe checkpoint writes."""

from scripts.coach_core.files import digest as sha256
import json
import os
from pathlib import Path
import tempfile


def verify(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"{Path(path).name}: expected {expected}, found {digest}")


def atomic_write(path, callback):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    os.close(fd)
    try:
        callback(Path(temp))
        with open(temp, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(
        path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    )
