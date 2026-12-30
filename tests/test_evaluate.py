"""Tests for the comparison, and a check that the published numbers still come out."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from evaluate import evaluate
from main import DISEASES

ROOT = Path(__file__).parents[1]
PUBLISHED = json.loads((ROOT / "results/evaluation.json").read_text())


@pytest.fixture(scope="module")
def result():
    return evaluate(PUBLISHED["n_splits"])


def test_the_first_link_of_the_chain_is_the_independent_model(result):
    _, difference = result
    assert DISEASES[0] == "T2D"
    np.testing.assert_array_equal(difference[:, 0], 0)


def test_published_results_come_out_again(result):
    """Another version of XGBoost may change the last digits."""
    out, _ = result
    assert out.keys() == PUBLISHED.keys()
    for name in ("independent", "chain"):
        assert out["auc"][name] == pytest.approx(PUBLISHED["auc"][name], abs=0.005)
    assert out["hamming_loss"] == pytest.approx(PUBLISHED["hamming_loss"], abs=0.005)
    assert max(abs(x) for x in out["auc_difference_mean"].values()) < 0.003


def test_readme_shows_the_published_numbers():
    names = {"T2D": "Type 2 diabetes", "HTN": "Hypertension",
             "MetS": "Metabolic syndrome", "CKD": "Chronic kidney disease"}
    readme = (ROOT / "README.md").read_text()
    for disease, name in names.items():
        row = re.search(rf"^\| {name} \|(.*)\|$", readme, re.M).group(1)
        independent, chain, difference = (cell.strip() for cell in row.split("|"))
        assert float(independent) == pytest.approx(PUBLISHED["auc"]["independent"][disease], abs=0.00051)
        assert float(chain) == pytest.approx(PUBLISHED["auc"]["chain"][disease], abs=0.00051)
        assert float(difference.split()[0]) == PUBLISHED["auc_difference_mean"][disease]
