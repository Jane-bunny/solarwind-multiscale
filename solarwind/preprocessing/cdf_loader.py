from __future__ import annotations

from pathlib import Path
from typing import Any


DEFAULT_REQUIRED_CDF_FILES: dict[str, str] = {
    "energy_flux": "solo_L2_swa-pas-eflux_20200714_V02.cdf",
    "vdf": "solo_L2_swa-pas-vdf_20200714_V02.cdf",
    "ground_moments": "solo_L2_swa-pas-grnd-mom_20200714_V03.cdf",
    "magnetic_burst": "solo_L2_mag-rtn-burst_20200714_V03.cdf",
}


def load_required_cdfs(
    data_dir: str | Path,
    *,
    filenames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Load only the raw CDF files required by the current processed-data pipeline.

    The returned mapping uses stable logical names:
    `energy_flux`, `vdf`, `ground_moments`, and `magnetic_burst`.
    """
    try:
        import spacepy.pycdf as pycdf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "spacepy.pycdf is required for raw CDF preprocessing."
        ) from exc

    raw_dir = Path(data_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(raw_dir)

    cdf_files = DEFAULT_REQUIRED_CDF_FILES.copy()
    if filenames is not None:
        cdf_files.update(filenames)

    datasets: dict[str, Any] = {}
    for logical_name, filename in cdf_files.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        datasets[logical_name] = pycdf.CDF(str(path))

    return datasets
