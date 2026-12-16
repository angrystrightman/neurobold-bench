"""Portable JSON and immutable, hash-sealed checkpoint directories."""
import hashlib
import json
import os
import uuid
from pathlib import Path


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, float) and not (-float("inf") < value < float("inf")):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temp.open("x", encoding="utf-8") as f:
        json.dump(jsonable(value), f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_digest(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + json.dumps(list(a.shape)).encode() + a.tobytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    if (folder / "SEAL.json").exists():
        raise FileExistsError(folder / "SEAL.json")
    files = {}
    for f in sorted(folder.rglob("*")):
        if f.is_symlink():
            raise ValueError(f"symlink not allowed: {f}")
        if f.is_file():
            files[f.relative_to(folder).as_posix()] = {"bytes": f.stat().st_size, "sha256": digest(f)}
    write_json(folder / "SEAL.json", files)


def check_seal(folder):
    folder = Path(folder)
    errors = []
    try:
        files = read_json(folder / "SEAL.json")
        for rel, record in files.items():
            p = folder / rel
            if Path(rel).is_absolute() or ".." in Path(rel).parts or p.is_symlink():
                errors.append(f"unsafe path: {rel}")
            elif not p.is_file() or p.stat().st_size != record["bytes"] or digest(p) != record["sha256"]:
                errors.append(f"hash/size mismatch: {rel}")
        actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p != folder / "SEAL.json"}
        if actual != set(files):
            errors.append("file inventory mismatch")
    except (OSError, ValueError, KeyError, TypeError) as e:
        errors.append(str(e))
    return errors


def publish(stage, destination):
    stage, destination = Path(stage), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if check_seal(stage):
        raise ValueError(f"invalid checkpoint: {stage}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(destination)
