"""Stored results of small runs: see reference.py."""

import json

import pytest
import reference


def compare(found, stored, where=""):
    if isinstance(stored, dict):
        assert set(found) == set(stored)
        for k in stored:
            compare(found[k], stored[k], f"{where}/{k}")
    else:
        # compilers and processors may round differently
        assert found == pytest.approx(stored, rel=1e-6, abs=1e-7), where


@pytest.mark.parametrize("case", reference.CASES)
def test_reference(case):
    compare(reference.CASES[case](), json.loads(reference.FILE.read_text())[case], case)
