"""Drain temporary Objective-C objects after bounded inference batches on macOS."""

import ctypes
import sys
from contextlib import contextmanager
from functools import lru_cache


@lru_cache(maxsize=1)
def runtime():
    lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    lib.objc_autoreleasePoolPush.argtypes = []
    lib.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    lib.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
    lib.objc_autoreleasePoolPop.restype = None
    return lib


@contextmanager
def metal_pool():
    if sys.platform != "darwin":
        yield
        return
    lib = runtime()
    token = lib.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        lib.objc_autoreleasePoolPop(token)


def release_inference_memory():
    from neural_mri.models.loader import cleanup

    cleanup()
    if sys.platform == "darwin":
        ctypes.CDLL(None).malloc_zone_pressure_relief(None, 0)
