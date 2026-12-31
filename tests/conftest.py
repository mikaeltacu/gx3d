"""Shared by all tests. Each test compares the code with something computed another way:
a formula, a direct sum, a published value, or stored reference numbers."""

import faulthandler
import os

if "PYTEST_XDIST_WORKER" in os.environ:  # tests in parallel: idle threads must not spin
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
os.environ.setdefault("GX3D_GPU", "software")  # accept an emulated graphics card; before gx3d looks for one

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_endless_loop():
    """Stop everything after ten minutes in one test: a compiled loop ignores ctrl-C."""
    faulthandler.dump_traceback_later(600, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()
