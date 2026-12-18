"""Thread count of the numerical libraries in the pipeline's processes (manual, computational resources).

Every process the pipeline starts (a Tier-1 MPI rank, a worker of a process pool, a step of the
evaluation chain) owns one core: parallelism comes from the MPI ranks and the process pools, never
from threads inside the numerical libraries. A library that starts its own threads (OpenMP, the
BLAS and LAPACK of Apple Accelerate, OpenBLAS, MKL, BLIS, numexpr) would put more runnable threads
on the machine than it has cores and leave no core free.

``limit_library_threads`` sets the libraries' thread variables, which libraries loaded later and
child processes read, and switches the libraries already loaded at run time: Accelerate through
``BLASSetThreading`` (macOS 15 and later), whose BLAS and LAPACK are threaded independently of
OpenMP, and OpenMP, OpenBLAS, MKL and BLIS through ``threadpoolctl`` when it is installed. The
count is ``SITEWINDOW_LIBRARY_THREADS`` (default 1); ``auto`` leaves the libraries as they are.
"""

from __future__ import annotations

import ctypes
import os
import sys

SETTING = "SITEWINDOW_LIBRARY_THREADS"
DEFAULT_THREADS = 1
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
BLAS_THREADING_SINGLE_THREADED = 1


def library_threads(environ: dict[str, str] | None = None) -> int | None:
    """Thread count requested for the numerical libraries; None leaves them unchanged."""
    env = os.environ if environ is None else environ
    raw = env.get(SETTING, "").strip().lower()
    if raw == "":
        return DEFAULT_THREADS
    if raw == "auto":
        return None
    try:
        n = int(raw)
    except ValueError as exc:
        raise ValueError(f"{SETTING} must be a positive integer or 'auto', not {raw!r}") from exc
    if n < 1:
        raise ValueError(f"{SETTING} must be a positive integer or 'auto', not {raw!r}")
    return n


def _accelerate_single_threaded() -> str:
    """Switch Accelerate's BLAS and LAPACK to one thread; returns what happened."""
    if sys.platform != "darwin":
        return "not applicable"
    try:
        lib = ctypes.CDLL(ACCELERATE)
        set_threading = lib.BLASSetThreading
    except (OSError, AttributeError):
        return "unavailable"
    set_threading.argtypes = [ctypes.c_uint]
    set_threading.restype = ctypes.c_int
    return (
        "single-threaded" if set_threading(BLAS_THREADING_SINGLE_THREADED) == 0 else "unsupported"
    )


def limit_library_threads(n: int | None = None) -> dict[str, object]:
    """Limit the numerical libraries of this process (and of its children) to ``n`` threads.

    ``n`` defaults to :func:`library_threads`. Returns a record of what was applied.
    """
    threads = library_threads() if n is None else n
    if threads is None:
        return {"threads": "auto"}
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    record: dict[str, object] = {"threads": threads, "variables": list(THREAD_VARIABLES)}
    if threads == 1:
        record["accelerate"] = _accelerate_single_threaded()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        record["threadpoolctl"] = "not installed"
    else:
        threadpool_limits(limits=threads)
        record["threadpoolctl"] = "applied"
    return record
