"""Check whether files may be opened by training and development readers."""

from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
CAMPAIGN = PROJECT / "artifacts/v3-campaign"
SEALED_SOURCE_PREFIX = "v3-sealed-"


def exposure_path(path, campaign=CAMPAIGN):
    path = Path(path).resolve()
    if (path.is_relative_to(PROJECT / "artifacts/v2-campaign/final")
            or path.is_relative_to(PROJECT / "artifacts/night/holdout")
            or (path.is_relative_to(campaign) and {"sealed", "sealed.pending"} & set(path.relative_to(campaign).parts))):
        raise ValueError(f"a sealed or regression file entered training or development: {path}")
    return path


def check_exposure_row(row):
    if any(isinstance(row.get(field), str) and row[field].startswith(SEALED_SOURCE_PREFIX)
           for field in ("id", "source_template")):
        raise ValueError("a reserved sealed source entered training or development")
