"""Tests for the synthetic cohort."""

import numpy as np
import pandas as pd

from generate_data import generate_cohort
from main import DISEASES, FEATURES


def test_columns_and_size():
    df = generate_cohort(300)
    assert list(df.columns) == FEATURES + DISEASES
    assert len(df) == 300
    assert not df.isna().any().any()


def test_the_same_seed_gives_the_same_patients():
    first = generate_cohort(300)
    np.random.rand(5)   # other random numbers in between must not matter
    pd.testing.assert_frame_equal(generate_cohort(300), first)
    assert not generate_cohort(300, seed=1).equals(first)


def test_values_are_possible_for_a_patient():
    df = generate_cohort(2000)
    assert df["age"].between(18, 90).all()
    assert df["egfr_ml_min"].between(5, 120).all()
    assert df["hba1c_pct"].between(4, 14).all()
    assert (df["systolic_bp"] > df["diastolic_bp"]).mean() > 0.99
    for column in DISEASES + ["smoking", "family_history"]:
        assert set(df[column]) == {0, 1}


def test_diseases_follow_their_biomarkers():
    df = generate_cohort(2000)
    for disease, marker in [("T2D", "glucose_mg_dl"), ("HTN", "systolic_bp"),
                            ("MetS", "bmi"), ("CKD", "creatinine_mg_dl")]:
        means = df.groupby(disease)[marker].mean()
        assert means[1] > means[0], disease
