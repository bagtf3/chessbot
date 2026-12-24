"""Rescorer output on saved games, sample by sample, against the stored
fingerprints. See rescore_harness for how to rewrite them."""
import json

import pytest

from rescore_harness import GOLDEN, fingerprints


@pytest.fixture(scope="module")
def runs():
    with open(GOLDEN, encoding="utf-8") as f:
        return fingerprints(), json.load(f)


def test_same_parts(runs):
    got, want = runs
    assert got.keys() == want.keys()


@pytest.mark.parametrize("part", json.load(open(GOLDEN, encoding="utf-8")))
def test_output_matches(runs, part):
    got, want = runs
    assert got[part] == want[part]
