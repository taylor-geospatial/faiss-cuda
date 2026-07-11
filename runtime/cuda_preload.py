"""Runtime CUDA preloader for faiss-cuda wheels.

Reads ``_preload_library.json`` (shipped next to this file) and globally
ctypes-loads each CUDA shared library that the faiss extension depends on,
*before* faiss._loader runs. Lets us ship the wheel without bundled CUDA
libs while still satisfying the extension's runtime symbol resolution at
import time.

Set ``_FAISS_CUDA_DISABLE_PRELOAD=1`` to skip preloading (e.g. when CUDA
libraries are already loaded by another package such as PyTorch).
"""  # noqa: INP001

import ctypes
import json
import os
from importlib.metadata import distribution
from pathlib import Path

_CONFIG_PATH = Path(__file__).parent / "_preload_library.json"


def _resolve_library(package: str, library: str) -> Path:
    files = distribution(package).files or []
    for f in files:
        if f.name == library:
            return Path(f.locate())
    msg = f"{library!r} not found inside installed package {package!r}"
    raise FileNotFoundError(msg)


def _preload() -> None:
    if os.getenv("_FAISS_CUDA_DISABLE_PRELOAD"):
        return
    if not _CONFIG_PATH.exists():
        return
    targets = json.loads(_CONFIG_PATH.read_text()).get("preload-library", [])
    for t in targets:
        path = _resolve_library(t["package"], t["library"])
        # RTLD_LOCAL: DT_NEEDED resolution finds these by soname, but their
        # symbols stay out of the global scope so a co-loaded CUDA 13 stack
        # (e.g. torch cu13x) can't accidentally bind our CUDA 12 symbols.
        ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)


_preload()

from ._loader import *  # noqa: E402, F403
