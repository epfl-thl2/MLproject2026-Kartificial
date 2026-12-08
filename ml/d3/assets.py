"""Resolve the pinned model files and verify them before loading."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def manifest():
    return json.loads((ROOT / "weights.json").read_text(encoding="utf-8"))


def default_cache():
    return Path(os.environ.get("KARTIFICIAL_D3_CACHE", Path.home() / ".cache" / "kartificial" / "d3"))


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Missing file or unexpected size for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def official(cache, entry, download):
    path = cache / entry["file"]
    if path.exists():
        return verify(path, entry)
    if not download:
        raise FileNotFoundError(f"{path} is missing. Run python -m ml.d3 fetch or pass an existing assets directory.")
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, prefix=".download-", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(entry["url"], timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        verify(partial, entry)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def assets(cache=None, download=True):
    cache = Path(cache) if cache is not None else default_cache()
    config = manifest()
    return tuple(official(cache, config[key], download) for key in ("source_archive", "base"))


def checkpoint(seed):
    config = manifest()
    if str(seed) not in config["checkpoints"]:
        raise ValueError("D3 seeds are 42, 43, 44 and 45")
    entry = config["checkpoints"][str(seed)]
    return verify(ROOT / entry["file"], entry)
