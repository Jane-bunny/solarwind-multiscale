import numpy as np

from solarwind.dynamics.regime_inspection import (
    coefficient_support_mask,
    regime_support_frequency,
    segment_summary_table,
)


def _make_results():
    Xi_a = np.array(
        [
            [1.0, 0.0],
            [0.0, 2.0],
            [0.5, 0.0],
        ]
    )
    Xi_b = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.5, 3.0],
        ]
    )
    Xi_c = np.array(
        [
            [0.0, 1.0],
            [2.0, 0.0],
            [0.0, 4.0],
        ]
    )
    return {
        0: [
            {
                "segment_index": 0,
                "start": 0,
                "end": 30,
                "n_samples": 30,
                "library_degree": 1,
                "mean_active_terms": 1.5,
                "max_active_terms": 2,
                "Xi": Xi_a,
                "feature_names": ["x0", "x1"],
                "model": type("M", (), {"library_names": ["1", "x0", "x1"]})(),
            },
            {
                "segment_index": 1,
                "start": 50,
                "end": 90,
                "n_samples": 40,
                "library_degree": 1,
                "mean_active_terms": 1.5,
                "max_active_terms": 2,
                "Xi": Xi_b,
                "feature_names": ["x0", "x1"],
                "model": type("M", (), {"library_names": ["1", "x0", "x1"]})(),
            },
        ],
        1: [
            {
                "segment_index": 0,
                "start": 100,
                "end": 140,
                "n_samples": 40,
                "library_degree": 1,
                "mean_active_terms": 1.5,
                "max_active_terms": 2,
                "Xi": Xi_c,
                "feature_names": ["x0", "x1"],
                "model": type("M", (), {"library_names": ["1", "x0", "x1"]})(),
            }
        ],
    }


def test_coefficient_support_mask_marks_active_entries() -> None:
    Xi = np.array([[0.0, 1.0], [1e-13, -2.0]])
    mask = coefficient_support_mask(Xi)

    assert mask.dtype == np.bool_
    assert mask.tolist() == [[False, True], [False, True]]


def test_segment_summary_table_has_expected_structure() -> None:
    summary = segment_summary_table(_make_results())

    assert list(summary.columns) == [
        "regime",
        "segment_index",
        "start",
        "end",
        "n_samples",
        "degree",
        "n_library_terms",
        "mean_active_terms",
        "max_active_terms",
    ]
    assert summary.shape == (3, 9)
    assert summary["regime"].tolist() == [0, 0, 1]
    assert summary["n_library_terms"].tolist() == [3, 3, 3]


def test_regime_support_frequency_has_expected_shape_and_values() -> None:
    frequency = regime_support_frequency(_make_results())

    freq0 = frequency[0]["frequency"]
    assert freq0.shape == (3, 2)
    np.testing.assert_allclose(
        freq0,
        np.array(
            [
                [1.0, 0.0],
                [0.0, 0.5],
                [1.0, 0.5],
            ]
        ),
    )
    assert frequency[0]["feature_names"] == ["1", "x0", "x1"]
    assert frequency[0]["state_names"] == ["x0", "x1"]
    assert frequency[0]["n_segments"] == 2
