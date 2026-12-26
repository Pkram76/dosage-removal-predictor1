"""
Folder-based (CSV) pollutant–adsorbent pairs.

Any sub-folder of ``data/`` that contains a ``pair.json`` file is discovered
automatically and offered in the app. The CSV files are read exactly as
supplied; they are never modified or regenerated. ``pair.json`` maps each
original column header to a standard name, records units and conditions, and
states whether each dataset's qe values were reported in the source or
calculated by the project owner.

Pairs 1 and 2 (C28 – Methylene Blue, Silversol – Pb(II)) are verified
model-based systems defined in ``models/`` and are not affected by this module.

Adding a new pair
-----------------
1. Create ``data/<pair_id>/`` and put the original CSV files in it.
2. Write ``data/<pair_id>/pair.json`` following ``data/oak_cupule_cv_nbb/pair.json``.
3. Run ``python -m pytest -q``. The pair then appears in the app's pair selector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

# Human-readable labels (with units) for the standard column names.
STANDARD_LABELS: Dict[str, str] = {
    "pollutant": "Pollutant",
    "dose_g": "Adsorbent dose (g)",
    "dose_g_L": "Adsorbent dosage (g/L)",
    "removal_pct": "Removal (%)",
    "qe_mg_g": "qe (mg/g)",
    "c0_mg_L": "Initial concentration C₀ (mg/L)",
    "ce_mg_L": "Equilibrium concentration Cₑ (mg/L)",
    "volume_mL": "Solution volume (mL)",
    "temperature_C": "Temperature (°C)",
    "contact_time_min": "Contact time (min)",
    "ce_mass_balance_mg_L": "Cₑ – mass balance (mg/L) ‡",
    "qe_mass_balance_mg_g": "qe – mass balance (mg/g) ‡",
    "pH": "pH",
    "run": "Run",
    "data_status": "Data note",
    "ce_file_mg_L": "Cₑ – from file (mg/L)",
    "qt_model_pfo_mg_g": "qₜ – pseudo-first-order model (mg/g)",
    "qt_model_pso_mg_g": "qₜ – pseudo-second-order model (mg/g)",
    "qt_model_ipd_mg_g": "qₜ – intraparticle diffusion model (mg/g)",
    "qe_model_langmuir_mg_g": "qₑ – Langmuir model (mg/g)",
    "qe_model_freundlich_mg_g": "qₑ – Freundlich model (mg/g)",
    "qe_model_toth_mg_g": "qₑ – Toth model (mg/g)",
    "qe_model_koble_corrigan_mg_g": "qₑ – Koble–Corrigan model (mg/g)",
    "agitation_rpm": "Agitation speed (rpm)",
    "dose_g_per_100mL": "Adsorbent dose (g/100 mL)",
    "qt_mg_g": "qₜ (mg/g)",
    "rl": "Separation factor R_L",
    # Box-Behnken / RSM reference tables (Pair 6)
    "source": "Source", "sum_of_squares": "Sum of squares", "df": "df",
    "mean_square": "Mean square", "F_value": "F value", "p_value": "p (Prob > F)", "remark": "Remark",
    "variable_code": "Factor", "description": "Description", "unit": "Unit",
    "level_low": "Level −1 (low)", "level_center": "Level 0 (centre)", "level_high": "Level +1 (high)",
    "model_family": "Model family", "model_variant": "Variant", "parameter": "Parameter",
    "value": "Value", "unit_or_context": "Unit / context", "run_or_scope": "Run / scope",
    "term": "Term", "coefficient_units_form": "Coefficient form", "coefficient": "Coefficient",
    "ols_refit_coded_vs_actual": "OLS refit (coded units)",
    "paper_eq4_coded_interpretation": "Paper Eq. 4, read as coded (superseded check)",
    "removal_pct_model": "Removal % – published model", "residual_pct": "Residual, actual − model (%)",
    "A_coded": "A (coded)", "B_coded": "B (coded)", "C_coded": "C (coded)", "D_coded": "D (coded)",
    "design_point_type": "Design point type",
    # Pair 8 (Pomegranate AC – RB19): owner's own secondary check columns in the design matrix.
    "qe_model_mg_g": "qₑ – published model (mg/g)",
    "pred_from_published_eq4": "Removal % – alternate check (superseded)",
    "diff_eq4_vs_table4_pred": "Alternate check − published-model diff (%)",
    # Pair 9 (Bamboo biochar – Ciprofloxacin): the paper's own reported per-run residual
    # disagrees with this app's independent recompute at a few rows (flagged, not corrected).
    "residual_reported_pct": "Residual, actual − model (%) – paper's own column",
    "residual_match_flag": "Reported vs. recomputed residual match",
}

QE_SOURCE_LABELS = {
    "reported": "qe – reported (mg/g)",
    "calculated": "qe – calculated (mg/g) †",
}

# † = calculated by the project owner and stored in the CSV file.
# ‡ = derived by the app from the measured removal % (never stored in the CSV files).
MASS_BALANCE_NOTE = (
    "‡ Derived by the app from the measured removal % with the batch mass balance: "
    "Cₑ = C₀ × (1 − R/100) and qₑ = C₀ × (R/100) ÷ D, with D in g/L. "
    "Not stored in the CSV files."
)


# Columns that hold notes rather than numbers (kept and shown, never used in calculations).
TEXT_COLUMNS = ("data_status",)


class PairDataError(ValueError):
    """Raised when a pair's metadata or CSV files do not match the expected structure."""


def _norm(header: str) -> str:
    """Normalise a header for matching: trim and collapse internal whitespace."""
    return " ".join(str(header).split())


@dataclass
class DatasetPair:
    """A data-only pollutant–adsorbent pair loaded from a folder with pair.json."""

    folder: Path
    meta: Dict
    _cache: Dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    # ----- metadata -------------------------------------------------------
    @property
    def pair_id(self) -> str:
        return self.meta["pair_id"]

    @property
    def pair_number(self) -> int:
        return int(self.meta.get("pair_number", 999))

    @property
    def display_name(self) -> str:
        return self.meta["display_name"]

    @property
    def status(self) -> str:
        return self.meta.get("status", "data_only")

    @property
    def pollutants(self) -> Dict[str, str]:
        """Mapping of pollutant code in the CSV (e.g. 'CV') to full name."""
        return {code: info["name"] for code, info in self.meta["pollutants"].items()}

    @property
    def dataset_keys(self) -> List[str]:
        """Dataset keys with the primary (dosage) dataset first."""
        keys = list(self.meta["datasets"].keys())
        primary = self.meta.get("primary_dataset")
        if primary in keys:
            keys.remove(primary)
            keys.insert(0, primary)
        return keys

    def dataset_meta(self, key: str) -> Dict:
        return self.meta["datasets"][key]

    def file_path(self, key: str) -> Path:
        return self.folder / self.dataset_meta(key)["file"]

    def raw_text(self, key: str) -> str:
        """Raw file contents for a 'reference_raw' dataset (not a single rectangular table)."""
        return self.file_path(key).read_text(encoding="utf-8")

    # ----- loading --------------------------------------------------------
    def load_dataset(self, key: str) -> pd.DataFrame:
        """
        Return the dataset with standard column names.

        The original values are kept unchanged. Two columns may be added:
          * ``dose_g_L`` – dosage in g/L = dose (g) / (volume (mL) / 1000),
            only when the file gives dose in grams with a solution volume.
          * ``qe_source`` – 'reported' or 'calculated', from pair.json.
        """
        if key in self._cache:
            return self._cache[key].copy()

        dmeta = self.dataset_meta(key)
        # Some files (Pair 9) carry one leading "source,<citation>" line before the real
        # header row, rather than source as a trailing column (Pairs 7/8's style). An
        # optional "skiprows" count in pair.json skips that many physical lines before
        # parsing the header -- the file on disk is never touched, only how it's read.
        raw = pd.read_csv(self.file_path(key), skiprows=dmeta.get("skiprows", 0))
        # Columns the owner's file carries but this dataset does not use (kept in the file).
        drop = {_norm(c) for c in dmeta.get("drop_columns", [])}
        raw = raw[[c for c in raw.columns if _norm(c) not in drop]]
        col_map = {_norm(k): v for k, v in dmeta["columns"].items()}

        missing = [orig for orig in col_map if orig not in {_norm(c) for c in raw.columns}]
        if missing:
            raise PairDataError(
                f"{self.pair_id}/{dmeta['file']}: expected column(s) not found: {missing}. "
                f"Columns present: {list(raw.columns)}"
            )
        extra = [c for c in raw.columns if _norm(c) not in col_map]
        if extra:
            raise PairDataError(
                f"{self.pair_id}/{dmeta['file']}: column(s) not described in pair.json: {extra}"
            )

        df = raw.rename(columns={c: col_map[_norm(c)] for c in raw.columns})

        # One file can hold several studies: keep only this dataset's rows.
        rf = dmeta.get("row_filter")
        if rf:
            col = df[rf["column"]].astype(str)
            keep = pd.Series(True, index=df.index)
            if "prefix" in rf:
                keep &= col.str.startswith(rf["prefix"])
            if "suffix" in rf:
                keep &= col.str.endswith(rf["suffix"])
            if "contains" in rf:
                keep &= col.str.contains(rf["contains"], regex=False)
            df = df[keep].reset_index(drop=True)

        # A shared file column can hold numbers for this dataset's rows and notes for others.
        for col in dmeta.get("to_numeric", []):
            df[col] = pd.to_numeric(df[col], errors="raise")

        # Rows that only carry a grid for model curves (no measured value) are skipped.
        skip_cols = [c for c in dmeta.get("skip_rows_missing", []) if c in df.columns]
        if skip_cols:
            df = df.dropna(subset=skip_cols).reset_index(drop=True)

        # Single-pollutant pairs have no pollutant column in their files.
        if "pollutant" in df.columns:
            df["pollutant"] = df["pollutant"].astype(str).str.strip()
        else:
            df.insert(0, "pollutant", next(iter(self.pollutants)))

        # Fixed experimental conditions stated in the paper rather than in the file.
        for col, value in dmeta.get("constants", {}).items():
            if col not in df.columns:
                df[col] = value

        if "dose_g_L" not in df.columns and {"dose_g", "volume_mL"} <= set(df.columns):
            # Rounded to 12 decimals only to remove floating-point noise (0.1 not 0.0999999…).
            df["dose_g_L"] = (df["dose_g"] * 1000.0 / df["volume_mL"]).round(12)

        if "qe_mg_g" in df.columns:
            df["qe_source"] = dmeta.get("qe_source") or "unspecified"

        self._cache[key] = df
        return df.copy()

    def load_for_pollutant(self, key: str, pollutant: str) -> pd.DataFrame:
        """Rows of one dataset for one pollutant code, in file order."""
        df = self.load_dataset(key)
        return df[df["pollutant"] == pollutant].reset_index(drop=True)

    def column_source(self, key: str, col: str) -> str:
        """
        Where a column's values come from:
          'paper'            – experimental value read from the CSV, as published
          'calculated_owner' – calculated by the project owner, stored in the CSV
          'paper_conditions' – fixed condition stated in the paper text (pair.json "constants")
          'calculated_app'   – calculated by this app (unit conversion or mass balance)
        """
        dmeta = self.dataset_meta(key)
        file_cols = set(dmeta["columns"].values())
        if col in dmeta.get("constants", {}) and col not in file_cols:
            return "paper_conditions"
        if col not in file_cols:
            return "calculated_app"
        if col == "qe_mg_g" and dmeta.get("qe_source") == "calculated":
            return "calculated_owner"
        return "paper"

    def text_columns(self, key: str) -> List[str]:
        """Note/label columns of a dataset: kept, never used in calculations."""
        return list(TEXT_COLUMNS) + list(self.dataset_meta(key).get("text_columns", []))

    def with_mass_balance(self, key: str, pollutant: str) -> pd.DataFrame:
        """
        Rows of one dataset for one pollutant, plus Ce and qe derived from the
        measured removal % by the batch mass balance (same algebra as Pair 2):

            Ce = C0 × (1 − R/100)        qe = C0 × (R/100) / D   (D in g/L)

        Only possible when the dataset has C0, removal % and dosage in g/L.
        """
        df = self.load_for_pollutant(key, pollutant)
        if {"c0_mg_L", "removal_pct", "dose_g_L"} <= set(df.columns):
            df["ce_mass_balance_mg_L"] = df["c0_mg_L"] * (1.0 - df["removal_pct"] / 100.0)
            df["qe_mass_balance_mg_g"] = df["c0_mg_L"] * (df["removal_pct"] / 100.0) / df["dose_g_L"]
        return df

    # ----- validation -----------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of problems (empty list = all datasets valid)."""
        problems: List[str] = []
        known = set(self.pollutants)
        for key in self.dataset_keys:
            dmeta = self.dataset_meta(key)
            if dmeta.get("role") == "reference_raw":
                # Not a single rectangular table (e.g. two stacked tables in one CSV);
                # shown as raw reference text, never loaded through load_dataset().
                if not self.file_path(key).exists():
                    problems.append(f"{dmeta['file']}: file not found.")
                continue
            try:
                df = self.load_dataset(key)
            except (PairDataError, FileNotFoundError) as exc:
                problems.append(str(exc))
                continue
            name = f"{dmeta['file']}"
            text_cols = [c for c in self.text_columns(key) if c in df.columns]
            if not dmeta.get("allow_empty") and df.drop(columns=text_cols).isna().any().any():
                problems.append(f"{name}: contains empty cells.")
            unknown = sorted(set(df["pollutant"]) - known)
            if unknown:
                problems.append(f"{name}: unknown pollutant code(s) {unknown}; add them to pair.json.")
            absent = sorted(known - set(df["pollutant"]))
            if absent:
                problems.append(f"{name}: no rows for pollutant(s) {absent}.")
            numeric = [c for c in df.columns if c not in ("pollutant", "qe_source", *text_cols)]
            for c in numeric:
                if not pd.api.types.is_numeric_dtype(df[c]):
                    problems.append(f"{name}: column '{c}' is not numeric.")
            if "removal_pct" in df.columns and pd.api.types.is_numeric_dtype(df["removal_pct"]):
                bad = df[(df["removal_pct"] < 0) | (df["removal_pct"] > 100)]
                if len(bad):
                    problems.append(f"{name}: removal % outside 0–100 in {len(bad)} row(s).")
            for axis in ("x", "y"):
                if dmeta.get(axis) and dmeta[axis] not in df.columns:
                    problems.append(f"{name}: plot {axis}-column '{dmeta[axis]}' not available.")
        return problems

    def display_table(self, key: str, pollutant: str, mass_balance: bool = False,
                      label_overrides: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Dataset rows for one pollutant with readable, unit-bearing headers."""
        df = (self.with_mass_balance(key, pollutant) if mass_balance
              else self.load_for_pollutant(key, pollutant)).drop(columns=["pollutant"])
        df = df.drop(columns=[c for c in self.text_columns(key) if c in df.columns])  # notes stay in the file
        if "dose_g" in df.columns and "dose_g_L" in df.columns:
            cols = [c for c in df.columns if c != "dose_g_L"]
            cols.insert(cols.index("dose_g") + 1, "dose_g_L")
            df = df[cols]
        renames = dict(STANDARD_LABELS)
        if "qe_source" in df.columns:
            src = df["qe_source"].iloc[0] if len(df) else "unspecified"
            renames["qe_mg_g"] = QE_SOURCE_LABELS.get(src, "qe (mg/g)")
            df = df.drop(columns=["qe_source"])
        renames.update(label_overrides or {})
        return df.rename(columns=renames)


def discover_pairs(data_dir: Optional[Path] = None) -> List[DatasetPair]:
    """Find every sub-folder of data/ containing pair.json, sorted by pair number."""
    base = Path(data_dir) if data_dir else DATA_DIR
    pairs = []
    for meta_file in sorted(base.glob("*/pair.json")):
        with open(meta_file, encoding="utf-8") as fh:
            meta = json.load(fh)
        for required in ("pair_id", "display_name", "pollutants", "datasets"):
            if required not in meta:
                raise PairDataError(f"{meta_file}: missing required key '{required}'.")
        pairs.append(DatasetPair(folder=meta_file.parent, meta=meta))
    return sorted(pairs, key=lambda p: (p.pair_number, p.pair_id))
