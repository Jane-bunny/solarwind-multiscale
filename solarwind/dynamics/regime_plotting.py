from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from solarwind.dynamics.regime_sindy import RegimeSegments


def _validate_label_series(labels: np.ndarray) -> np.ndarray:
    """Validate a 1D regime-label series."""
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    return labels_arr


def plot_regime_segment_timeline(
    labels: np.ndarray,
    accepted_segments_by_regime: RegimeSegments,
    *,
    ax: Axes | None = None,
    title: str = "Regime Timeline With Accepted SINDy Segments",
) -> tuple[Figure, Axes]:
    """
    Plot macro regime labels over time and highlight accepted contiguous segments.

    Segment bounds are interpreted as `(start, end)` with `start` inclusive and
    `end` exclusive.
    """
    labels_arr = _validate_label_series(labels)
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3))
        created_fig = True
    else:
        fig = ax.figure

    time_idx = np.arange(labels_arr.shape[0])
    ax.step(time_idx, labels_arr, where="mid", linewidth=1.5, label="Regime label")

    regime_labels = sorted(int(regime_label) for regime_label in accepted_segments_by_regime)
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    regime_colors = {
        regime_label: color_cycle[idx % len(color_cycle)] if color_cycle else None
        for idx, regime_label in enumerate(regime_labels)
    }

    plotted_labels: set[int] = set()
    for regime_label, segments in accepted_segments_by_regime.items():
        for start, end in segments:
            label = None
            if int(regime_label) not in plotted_labels:
                label = f"Accepted regime {int(regime_label)} segment"
                plotted_labels.add(int(regime_label))
            ax.axvspan(
                start,
                end,
                alpha=0.2,
                label=label,
                color=regime_colors.get(int(regime_label)),
            )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Regime label")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()

    if created_fig:
        fig.tight_layout()
    return fig, ax


def plot_regime_support_heatmap(
    frequency_result: dict[int, dict[str, Any]],
    regime_label: int,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    cmap: str = "viridis",
) -> tuple[Figure, Axes]:
    """
    Plot coefficient-support frequency for one regime.

    Rows correspond to library terms and columns correspond to target state
    equations.
    """
    if regime_label not in frequency_result:
        raise ValueError(f"regime_label {regime_label} is not present in frequency_result.")

    regime_entry = frequency_result[int(regime_label)]
    frequency = np.asarray(regime_entry["frequency"], dtype=float)
    if frequency.ndim != 2:
        raise ValueError("frequency_result entries must contain a 2D 'frequency' array.")

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
        created_fig = True
    else:
        fig = ax.figure

    image = ax.imshow(frequency, aspect="auto", origin="lower", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xlabel("Target equation")
    ax.set_ylabel("Library term")
    ax.set_title(title or f"Coefficient Support Frequency For Regime {int(regime_label)}")

    state_names = list(regime_entry.get("state_names", []))
    feature_names = list(regime_entry.get("feature_names", []))
    if state_names:
        ax.set_xticks(np.arange(len(state_names)))
        ax.set_xticklabels(state_names, rotation=45, ha="right")
    if feature_names:
        ax.set_yticks(np.arange(len(feature_names)))
        ax.set_yticklabels(feature_names)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Support frequency")

    if created_fig:
        fig.tight_layout()
    return fig, ax
