"""Thread count of the numerical libraries in the pipeline's processes."""

from __future__ import annotations

import subprocess
import sys

import pytest

from sitewindow.threads import THREAD_VARIABLES, library_threads, limit_library_threads


def test_default_is_one_thread():
    assert library_threads({}) == 1


def test_auto_leaves_the_libraries_alone():
    assert library_threads({"SITEWINDOW_LIBRARY_THREADS": "auto"}) is None


def test_explicit_count():
    assert library_threads({"SITEWINDOW_LIBRARY_THREADS": "4"}) == 4


@pytest.mark.parametrize("raw", ["0", "-2", "many"])
def test_invalid_count_is_refused(raw):
    with pytest.raises(ValueError):
        library_threads({"SITEWINDOW_LIBRARY_THREADS": raw})


def test_limit_sets_every_thread_variable(monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "8")
    record = limit_library_threads(1)
    assert record["threads"] == 1
    import os

    assert all(os.environ[name] == "1" for name in THREAD_VARIABLES)


def test_child_processes_inherit_the_limit():
    code = (
        "import os, subprocess, sys\n"
        "from sitewindow.threads import limit_library_threads\n"
        "limit_library_threads(1)\n"
        "out = subprocess.run([sys.executable, '-c', "
        '\'import os; print(os.environ["VECLIB_MAXIMUM_THREADS"], os.environ["OMP_NUM_THREADS"])\'],'
        " capture_output=True, text=True).stdout.split()\n"
        "print(' '.join(out))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["1", "1"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate is a macOS library")
def test_accelerate_is_switched_after_numpy_has_loaded_it():
    code = (
        "import ctypes, numpy\n"
        "from sitewindow.threads import ACCELERATE, limit_library_threads\n"
        "record = limit_library_threads(1)\n"
        "lib = ctypes.CDLL(ACCELERATE)\n"
        "get = getattr(lib, 'BLASGetThreading', None)\n"
        "if get is None:\n"
        "    print('unavailable', record['accelerate'])\n"
        "else:\n"
        "    get.restype = ctypes.c_uint\n"
        "    print(get(), record['accelerate'])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    state, outcome = out.stdout.split()
    if state == "unavailable":
        assert outcome == "unavailable"
    else:
        assert (state, outcome) == ("1", "single-threaded")
