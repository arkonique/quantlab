"""Optional CPU kernels. The public indicators retain their pandas fallback."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ._platform import library_name


@lru_cache(maxsize=1)
def _load():
    name = library_name()
    if not name:
        return None
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().parent/"_bin"/name))
        lib.ql_abi.argtypes = []
        lib.ql_abi.restype = ct.c_int
        if lib.ql_abi() != 2:
            return None
        matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS","ALIGNED"))
        vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS","ALIGNED"))
        signal = np.ctypeslib.ndpointer(dtype=np.bool_, ndim=2, flags="C_CONTIGUOUS")
        size, number = ct.c_int, ct.c_double
        lib.ql_ema.argtypes = [matrix,matrix,size,size,size,size]
        lib.ql_rsi.argtypes = [matrix,matrix,size,size,size,vector,vector,size]
        lib.ql_ema.restype = lib.ql_rsi.restype = None
        lib.ql_scores.argtypes = [matrix,matrix,signal,signal,size,size,number,number,number,number,vector]
        lib.ql_scores.restype = ct.c_int
        if hasattr(lib, "ql_paths"):
            lib.ql_paths.argtypes = [matrix,size,size,number,matrix,vector]
            lib.ql_paths.restype = ct.c_int
        # Compilers building pandas can fuse either product in an EWM update.
        # Match the installed implementation once, before testing trading rules.
        sample = np.random.default_rng(0).uniform(1.,200.,(1,128))
        reference = pd.Series(sample[0]).ewm(span=5,adjust=False).mean().to_numpy()
        actual = np.empty_like(sample)
        for rounding in range(3):
            lib.ql_ema(sample,actual,1,sample.size,5,rounding)
            if np.array_equal(actual[0],reference):
                lib.rounding = rounding
                return lib
        return None
    except (OSError, AttributeError):
        return None


def release_for_update():
    """Let pip replace a loaded Windows DLL without leaving a locked backup."""
    if os.name!="nt" or not _load.cache_info().currsize:
        return True
    import gc
    import weakref
    from _ctypes import FreeLibrary

    lib = _load()
    if lib is None:
        return True
    # ctypes caches function objects on the DLL. Wait for that cycle to be
    # collected, never unload a library still referenced by a calculation.
    close = weakref.finalize(lib,FreeLibrary,lib._handle)
    close.atexit = False
    _load.cache_clear()
    del lib
    gc.collect()
    return not close.alive


def _library():
    return None if os.getenv("QUANTLAB1_ENGINE","").lower()=="python" else _load()


def engine():
    """The active backend for supported operations. Other cases use Python."""
    return "native" if _library() is not None else "python"


def moving(series, window, *, rsi=False):
    """Time runs down the pandas index and across the last axis in the kernels."""
    lib = _library()
    if lib is None or not 0 < window < 2**31 or len(series) <= (window if rsi else 0):
        return None
    raw = series.to_numpy()
    if raw.dtype != np.float64 or not np.isfinite(raw).all():
        return None
    x = np.require(np.atleast_2d(raw.T), requirements=["C","A"])
    if not 0 < max(x.shape) < 2**31 or x.shape[0] == 0:
        return None
    out = np.empty_like(x)
    if rsi:
        changes = np.diff(x[:,:window+1],axis=1)
        gains = changes.clip(min=0).mean(axis=1)
        losses = (-changes.clip(max=0)).mean(axis=1)
        lib.ql_rsi(x,out,*x.shape,window,gains,losses,lib.rounding)
    else:
        lib.ql_ema(x,out,*x.shape,window,lib.rounding)
    if raw.ndim == 1:
        return pd.Series(out[0],index=series.index)
    return pd.DataFrame(out.T,index=series.index,columns=series.columns)


def paths(growth, start):
    lib = _library()
    if (not hasattr(lib, "ql_paths") or growth.dtype != np.float64 or growth.ndim != 2
            or min(growth.shape) < 1 or max(growth.shape) >= 2**31):
        return None
    n, steps = growth.shape
    values = np.empty((n, steps+1))
    worst = np.empty(n)
    if not lib.ql_paths(np.require(growth, requirements=["C","A"]), n, steps, start, values, worst):
        raise ValueError("Simulation overflow. Reduce inputs.")
    return values, worst


def returns(opening, close, buy, sell, cash, fee, rate, qty):
    """Score a batch only when every array has the same safe buffer layout."""
    lib = _library()
    if lib is None or (qty is not None and qty >= 2**53):
        return None
    if (opening.ndim != 2 or min(opening.shape)<1 or max(opening.shape)>=2**31
            or any(a.shape != opening.shape for a in (close,buy,sell))
            or buy.dtype != np.bool_ or sell.dtype != np.bool_
            or not np.isfinite(opening).all() or not (opening>0).all()
            or not np.isfinite(close[:,-1]).all()):
        return None
    op,cl = (np.require(x, dtype=np.float64, requirements=["C","A"]) for x in (opening,close))
    result = np.empty(op.shape[0])
    ok = lib.ql_scores(op,cl,np.ascontiguousarray(buy),np.ascontiguousarray(sell),
                       *op.shape,cash,fee,rate,qty or 0,result)
    return result if ok else None
