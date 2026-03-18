import numpy as np
import pandas as pd
import pytest

from solarwind.micro.inspection import (
    align_components_by_mean,
    build_aligned_component_dataframe,
    summarize_alignment_transitions,
    summarize_component_lifetimes,
    summarize_component_presence,
)


def test_build_aligned_component_dataframe_preserves_nan_padded_absence() -> None:
    """Test that NaN-padded component slots remain present as rows but absent in flags and derived values."""
    means = np.array(
        [
            [[1.0, 0.0], [np.nan, np.nan]],
            [[2.0, 0.0], [3.0, 4.0]],
        ]
    )
    weights = np.array(
        [
            [0.4, np.nan],
            [0.5, 0.2],
        ]
    )
    covariances = np.array(
        [
            [[[1.0, 0.0], [0.0, 2.0]], [[np.nan, np.nan], [np.nan, np.nan]]],
            [[[2.0, 0.0], [0.0, 3.0]], [[4.0, 0.0], [0.0, 5.0]]],
        ]
    )
    macro_labels = np.array([0, 1])

    component_df = build_aligned_component_dataframe(
        means,
        weights=weights,
        covariances=covariances,
        macro_labels=macro_labels,
        weak_weight_threshold=0.3,
    )

    assert component_df.shape[0] == 4
    absent_row = component_df[(component_df["timestamp_idx"] == 0) & (component_df["aligned_component"] == 1)].iloc[0]
    assert bool(absent_row["is_present"]) is False
    assert np.isnan(absent_row["speed"])
    assert np.isnan(absent_row["cov_trace"])
    assert pd.isna(absent_row["is_weak"])


def test_summarize_component_presence_counts_presence_absence_and_gaps() -> None:
    """Test that presence summaries report counts, fractions, and gaps within a component span."""
    component_df = pd.DataFrame(
        {
            "timestamp_idx": [0, 1, 2, 3, 0, 1, 2, 3],
            "aligned_component": [0, 0, 0, 0, 1, 1, 1, 1],
            "is_present": [True, False, True, True, False, False, True, False],
            "speed": [1.0, np.nan, 2.0, 3.0, np.nan, np.nan, 4.0, np.nan],
        }
    )

    summary = summarize_component_presence(component_df)

    row0 = summary[summary["aligned_component"] == 0].iloc[0]
    row1 = summary[summary["aligned_component"] == 1].iloc[0]
    assert row0["n_present"] == 3
    assert row0["n_absent"] == 1
    assert row0["presence_fraction"] == 0.75
    assert row0["n_gaps_within_span"] == 1
    assert row1["n_present"] == 1
    assert row1["first_timestamp_idx"] == 2
    assert row1["last_timestamp_idx"] == 2


def test_summarize_component_lifetimes_aggregates_strength_and_covariance() -> None:
    """Test that lifetime summaries include duration, weights, weakness, speed, and covariance trace."""
    component_df = pd.DataFrame(
        {
            "timestamp_idx": [0, 1, 2, 0, 1, 2],
            "aligned_component": [0, 0, 0, 1, 1, 1],
            "is_present": [True, False, True, False, True, True],
            "speed": [1.0, np.nan, 3.0, np.nan, 2.0, 4.0],
            "weight": [0.5, np.nan, 0.7, np.nan, 0.2, 0.4],
            "is_weak": pd.Series([False, pd.NA, False, pd.NA, True, False], dtype="boolean"),
            "cov_trace": [2.0, np.nan, 6.0, np.nan, 3.0, 5.0],
        }
    )

    summary = summarize_component_lifetimes(component_df)

    row0 = summary[summary["aligned_component"] == 0].iloc[0]
    row1 = summary[summary["aligned_component"] == 1].iloc[0]
    assert row0["duration"] == 3
    assert row0["mean_weight"] == 0.6
    assert row0["median_weight"] == 0.6
    assert row0["weak_fraction"] == 0.0
    assert row0["mean_speed"] == 2.0
    assert row0["mean_cov_trace"] == 4.0
    assert row1["weak_fraction"] == 0.5


def test_summarize_alignment_transitions_reports_births_deaths_and_jumps() -> None:
    """Test that transition summaries capture births, deaths, and adjacent observed-time jumps."""
    component_df = pd.DataFrame(
        {
            "timestamp_idx": [0, 2, 4, 0, 2, 4],
            "aligned_component": [0, 0, 0, 1, 1, 1],
            "is_present": [True, True, False, False, True, True],
            "mean_v0": [1.0, 3.0, np.nan, np.nan, 1.0, 1.0],
            "mean_v1": [0.0, 4.0, np.nan, np.nan, 0.0, 2.0],
            "speed": [1.0, 5.0, np.nan, np.nan, 1.0, np.sqrt(5.0)],
            "weight": [0.5, 0.8, np.nan, np.nan, 0.2, 0.6],
            "cov_trace": [2.0, 6.0, np.nan, np.nan, 1.0, 4.0],
        }
    )

    transitions = summarize_alignment_transitions(component_df)

    row00 = transitions[(transitions["timestamp_idx"] == 0) & (transitions["aligned_component"] == 0)].iloc[0]
    row01 = transitions[(transitions["timestamp_idx"] == 0) & (transitions["aligned_component"] == 1)].iloc[0]
    row20 = transitions[(transitions["timestamp_idx"] == 2) & (transitions["aligned_component"] == 0)].iloc[0]

    assert bool(row00["present_t"]) is True
    assert bool(row00["present_t1"]) is True
    assert bool(row00["birth"]) is False
    assert bool(row00["death"]) is False
    assert row00["mean_velocity_jump"] == 4.47213595499958
    assert row00["weight_jump"] == pytest.approx(0.3)
    assert bool(row01["birth"]) is True
    assert bool(row20["death"]) is True


def test_align_components_by_mean_reorders_weights_and_handles_missing_slots() -> None:
    """Test that alignment reorders swapped components and preserves missing aligned slots as NaN."""
    means = np.array(
        [
            [[0.0, 0.0], [10.0, 0.0]],
            [[10.0, 0.0], [0.0, 0.0]],
            [[10.0, 0.0], [np.nan, np.nan]],
        ]
    )
    weights = np.array(
        [
            [0.2, 0.8],
            [0.7, 0.3],
            [0.9, np.nan],
        ]
    )

    aligned_means, aligned_weights, permutations = align_components_by_mean(means, weights)

    np.testing.assert_allclose(aligned_means[1], np.array([[0.0, 0.0], [10.0, 0.0]]))
    np.testing.assert_allclose(aligned_weights[1], np.array([0.3, 0.7]))
    np.testing.assert_allclose(aligned_means[2, 0], np.array([np.nan, np.nan]), equal_nan=True)
    np.testing.assert_allclose(aligned_means[2, 1], np.array([10.0, 0.0]))
    np.testing.assert_allclose(aligned_weights[2], np.array([np.nan, 0.9]), equal_nan=True)
    np.testing.assert_array_equal(permutations[1], np.array([1, 0]))
