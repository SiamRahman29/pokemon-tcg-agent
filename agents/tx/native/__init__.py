"""The native Transformer forward pass (txnative.cpp) for PPO collectors.

`NativeTransformer` is a drop-in for `NumpyTransformer` in the samplers: the
same weights file, `encode` returns an opaque `Encoded` (hidden states, pointer
keys and biases, Value) and `evaluate` takes it back. The library is compiled
on first use with the machine's g++ (Kaggle images have one) into a cache
keyed by the source's hash, so a code change rebuilds and concurrent workers
share one build. Not used by the submission, which stays NumPy-only.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tx.features import WIDTH
from tx.numpy_policy import DIM, NumpyTransformer

SOURCE = Path(__file__).with_name("txnative.cpp")
_lib = None


def build() -> Path:
    """Compile txnative.cpp unless this source's build is cached; return the .so."""
    source = SOURCE.read_bytes()
    tag = hashlib.sha256(source).hexdigest()[:16]
    cache = Path(os.environ.get("TX_NATIVE_CACHE") or Path(tempfile.gettempdir()) / "tx-native")
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"txnative-{tag}.so"
    if out.exists():
        return out
    tmp = cache / f".txnative-{tag}-{os.getpid()}.so"
    cmd = [os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-shared", "-fPIC",
           "-o", str(tmp), str(SOURCE), "-ldl"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"building {SOURCE.name} failed:\n{done.stderr[-4000:]}")
    os.replace(tmp, out)  # atomic: workers racing to build all end with one file
    return out


def library() -> ctypes.CDLL:
    """The loaded library (built if needed)."""
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(build()))
        f32, f64 = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
        lib.txn_error.restype = ctypes.c_char_p
        lib.txn_backend.restype = ctypes.c_char_p
        lib.txn_create.restype = ctypes.c_void_p
        lib.txn_create.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(f32),
                                   ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        lib.txn_destroy.argtypes = [ctypes.c_void_p]
        lib.txn_encode.argtypes = [ctypes.c_void_p, f32, ctypes.c_int, f32, f32, f32, f64]
        lib.txn_decode.argtypes = [ctypes.c_void_p, f32, ctypes.c_int, f32, f32, f32, f32]
        _lib = lib
    return _lib


def backend() -> str:
    """Which kernels the library runs: 'avx2' or 'scalar' (TX_NATIVE_BACKEND)."""
    name = library().txn_backend().decode()
    if name == "error":
        raise RuntimeError(library().txn_error().decode())
    return name


def _f32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


@dataclass
class Encoded:
    """One encoder pass: per-row hidden states, pointer keys and biases, Value."""

    hidden: np.ndarray
    keys: np.ndarray
    biases: np.ndarray
    value: float


class NativeTransformer(NumpyTransformer):
    """`NumpyTransformer` whose encoder and pointer head run in txnative.cpp."""

    def __init__(self, path, encoder=None) -> None:
        super().__init__(path, encoder)
        lib = library()
        # Contiguous float32 copies, alive as long as this object: the
        # library keeps pointers into them.
        self._tensors = {k: np.ascontiguousarray(v, np.float32) for k, v in self.w.items()}
        names = list(self._tensors)
        arrays = [self._tensors[k] for k in names]
        c_names = (ctypes.c_char_p * len(names))(*[k.encode() for k in names])
        c_data = (ctypes.POINTER(ctypes.c_float) * len(names))(*[_f32(a) for a in arrays])
        c_sizes = (ctypes.c_int64 * len(names))(*[a.size for a in arrays])
        handle = lib.txn_create(c_names, c_data, c_sizes, len(names))
        if not handle:
            raise RuntimeError(f"txnative: {lib.txn_error().decode()}")
        self._handle = ctypes.c_void_p(handle)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle and _lib is not None:
            _lib.txn_destroy(handle)
            self._handle = None

    def encode(self, x: np.ndarray) -> Encoded:  # type: ignore[override]
        x = np.ascontiguousarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != WIDTH:
            raise ValueError(f"tokens must be (n, {WIDTH})")
        n = len(x)
        hidden = np.empty((n, DIM), np.float32)
        keys = np.empty((n, DIM), np.float32)
        biases = np.empty(n, np.float32)
        value = ctypes.c_double()
        if self._lib.txn_encode(self._handle, _f32(x), n, _f32(hidden), _f32(keys), _f32(biases),
                                ctypes.byref(value)):
            raise ValueError(f"txnative: {self._lib.txn_error().decode()}")
        return Encoded(hidden, keys, biases, value.value)

    def encode_batch(self, xs) -> list[Encoded]:  # type: ignore[override]
        # Native passes have little per-call overhead, so there is no batching.
        return [self.encode(x) for x in xs]

    def evaluate(self, h: Encoded, x: np.ndarray) -> tuple[np.ndarray, float]:  # type: ignore[override]
        x = np.ascontiguousarray(x, np.float32)
        n = len(x)
        if h.hidden.shape[0] != n:
            raise ValueError("tokens do not match their encoder pass")
        logits = np.empty(n, np.float32)
        if self._lib.txn_decode(self._handle, _f32(x), n, _f32(h.hidden), _f32(h.keys),
                                _f32(h.biases), _f32(logits)):
            raise ValueError(f"txnative: {self._lib.txn_error().decode()}")
        return logits, h.value

    @property
    def _lib(self) -> ctypes.CDLL:
        return library()
