"""Use the Rust core from Python. Build it once with: cargo build --release (in this folder)"""
import ctypes
import sys
from pathlib import Path

import numpy as np

SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
PREFIX = "" if sys.platform == "win32" else "lib"
_core = None


def core():
    global _core
    if _core is None:
        lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "target" / "release" / f"{PREFIX}tsetlin{SUFFIX}"))
        lib.tm_new.restype = ctypes.c_void_p
        lib.tm_new.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_int32, ctypes.c_float, ctypes.c_uint32,
                                                       ctypes.c_bool, ctypes.c_uint64]
        lib.tm_epoch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
        lib.tm_read.argtypes = [ctypes.c_void_p] * 3
        lib.tm_free.argtypes = [ctypes.c_void_p]
        _core = lib
    return _core


def pack(bits):
    """Rows of 0 and 1 to rows of 64-bit words."""
    bits = np.asarray(bits, np.uint8)
    padded = np.zeros((len(bits), -(-bits.shape[1] // 64) * 64), np.uint8)
    padded[:, :bits.shape[1]] = bits
    return np.ascontiguousarray(np.packbits(padded, axis=1, bitorder="little")).view("<u8")


class TsetlinMachine:
    """Multiclass Tsetlin Machine for rows of yes/no features (0 or 1).

    clauses: per class, an even number. Half vote for the class and half against it.
    T: how many votes are enough, s: higher gives longer, more specific clauses.
    max_literals: a clause that is already longer than this stops growing.
    weighted: let good clauses count for more. Try both: when many answers are wrong, equal votes can be far better.
    """

    def __init__(self, features, classes, clauses=100, T=20, s=5.0, max_literals=32, weighted=True, seed=0):
        if clauses < 2 or clauses % 2 or classes < 2 or T < 1 or s <= 1:
            raise ValueError("needs an even number of clauses, at least 2 classes, T >= 1 and s > 1")
        self.features, self.classes, self.n_clauses = features, classes, clauses
        self._m = core().tm_new(classes, clauses, 2 * features, int(T), s, max_literals, weighted, seed)

    def literals(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.features:
            raise ValueError(f"expected rows of {self.features} features")
        return pack(np.concatenate([x != 0, x == 0], axis=1))

    def fit(self, x, y, epochs=1):
        """Can be called again to continue the training."""
        x, y = self.literals(x), np.ascontiguousarray(y, np.uint32)
        if len(x) != len(y) or (len(y) and y.max() >= self.classes):
            raise ValueError("y must hold one class number per row")
        for _ in range(epochs):
            core().tm_epoch(self._m, x.ctypes.data, y.ctypes.data, len(y))
        return self

    def clauses(self):
        """(included, weights). included[class, clause, literal]: the features come first, then the negated features."""
        included = np.zeros((self.classes, self.n_clauses, -(-2 * self.features // 64)), "<u8")
        weights = np.zeros((self.classes, self.n_clauses), np.int32)
        core().tm_read(self._m, included.ctypes.data, weights.ctypes.data)
        return np.unpackbits(included.view(np.uint8), axis=2, bitorder="little")[:, :, :2 * self.features], weights

    def votes(self, x):
        """Votes per row and class. Empty clauses do not vote."""
        included, weights = self.clauses()
        false = np.concatenate([np.asarray(x) == 0, np.asarray(x) != 0], axis=1).astype(np.float32)
        fires = (false @ included.reshape(-1, 2 * self.features).T.astype(np.float32) == 0) & included.any(2).ravel()
        return (fires * weights.ravel()).reshape(len(false), self.classes, -1).sum(axis=2)

    def predict(self, x):
        return self.votes(x).argmax(axis=1)

    def rules(self, names=None, top=None):
        """The learned rules in plain text, heaviest first: (weight, class, rule). A negative weight votes against."""
        names = names or [f"x{i}" for i in range(self.features)]
        texts = list(names) + [f"not {n}" for n in names]
        included, weights = self.clauses()
        found = [(int(weights[c, j]), c, " and ".join(texts[k] for k in np.flatnonzero(included[c, j])))
                 for c in range(self.classes) for j in range(self.n_clauses) if included[c, j].any()]
        return sorted(found, key=lambda r: -abs(r[0]))[:top]

    def __del__(self):
        if getattr(self, "_m", None):
            core().tm_free(self._m)
