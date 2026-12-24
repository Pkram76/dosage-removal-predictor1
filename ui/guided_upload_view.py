"""
Guided CSV upload for a new pollutant-adsorbent pair (Dec 2026 "guided upload" feature).

This is a tool for the project owner to stage a new pair's data locally, with the
same checks Claude has been doing by hand for every pair so far (column mapping,
numeric/range sanity, mass balance). It never creates a prediction model -- it can
only save a "data_only" pair, exactly like a brand-new pair Claude would build by
hand. Turning data-only into a prediction model is still a conversation with
Claude, per CLAUDE.md's central objective ("a new pair gets no prediction model
until its dosage-removal data has been examined and the modelling approach agreed
with the owner").

It also does not touch git: saving writes files into this running app's local
`data/<pair_id>/` folder only. On a machine running the app locally (e.g. the
owner's own `streamlit run app.py`), that is the real project folder, so the new
pair appears immediately -- but it still needs to be reviewed, verified and
committed afterwards (ask Claude). On Streamlit Community Cloud the container's
filesystem is ephemeral, so anything saved there will NOT survive a restart or
redeploy; this tool is meant for local use before handing the result to Claude.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from data.csv_pairs import DATA_DIR, discover_pairs

# ---------------------------------------------------------------------------
# Standard column names this tool knows how to map to, with a few header
# substrings used to guess a default mapping so the owner isn't starting from
# a blank selectbox for every column.
# ---------------------------------------------------------------------------
MAPPING_TARGETS = [
    ("(skip - not used)", None),
    ("Pollutant code", "pollutant"),
    ("Adsorbent dosage (g/L)", "dose_g_L"),
    ("Adsorbent dose (g)", "dose_g"),
    ("Solution volume (mL)", "volume_mL"),
    ("Initial concentration C0 (mg/L)", "c0_mg_L"),
    ("Equilibrium concentration Ce (mg/L)", "ce_mg_L"),
    ("Removal (%)", "removal_pct"),
    ("qe (mg/g)", "qe_mg_g"),
    ("Contact time (min)", "contact_time_min"),
    ("pH", "pH"),
    ("Temperature (C)", "temperature_C"),
    ("Agitation speed (rpm)", "agitation_rpm"),
    ("Run / label (keep as text)", "run"),
    ("Data note (keep as text)", "data_status"),
]
LABEL_TO_STD = dict(MAPPING_TARGETS)
STD_TO_LABEL = {v: k for k, v in MAPPING_TARGETS if v is not None}

_GUESS_SUBSTRINGS = [
    ("removal", "removal_pct"), ("%", "removal_pct"),
    ("dose", "dose_g_L"), ("dosage", "dose_g_L"),
    ("qe", "qe_mg_g"),
    ("c0", "c0_mg_L"), ("initial conc", "c0_mg_L"), ("initial dye", "c0_mg_L"),
    ("ce", "ce_mg_L"), ("equilibrium conc", "ce_mg_L"),
    ("time", "contact_time_min"),
    ("ph", "pH"),
    ("temp", "temperature_C"),
    ("volume", "volume_mL"),
    ("rpm", "agitation_rpm"), ("agitation", "agitation_rpm"),
    ("dye", "pollutant"), ("pollutant", "pollutant"),
    ("run", "run"),
]


def _guess_mapping(header: str) -> Optional[str]:
    h = header.strip().lower()
    if h in ("removal_pct", "dose_g_l", "c0_mg_l", "ce_mg_l", "qe_mg_g", "contact_time_min"):
        return h.replace("_l", "_L")
    for substr, target in _GUESS_SUBSTRINGS:
        if substr in h:
            return target
    return None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "new_pair"


@dataclass
class _ValidationResult:
    level: str  # "ok", "warn", "fail"
    message: str


def _run_checks(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    tolerance_pct: float,
) -> List[_ValidationResult]:
    results: List[_ValidationResult] = []
    mapped = {v for v in mapping.values() if v}

    if "removal_pct" not in mapped:
        results.append(_ValidationResult("fail", "No column mapped to **Removal (%)** -- this is required."))
    if "dose_g_L" not in mapped and "dose_g" not in mapped:
        results.append(_ValidationResult(
            "fail",
            "No column mapped to **Adsorbent dosage** (either dose_g_L directly, or dose_g + volume_mL) "
            "-- dosage to removal % is the central relationship this app predicts, so it's required."
        ))
    if "c0_mg_L" not in mapped:
        results.append(_ValidationResult(
            "warn",
            "No column mapped to **Initial concentration C0** -- mass balance (qe) can't be cross-checked "
            "without it, and it won't be available as supporting/Advanced data."
        ))

    renamed = df.rename(columns={k: v for k, v in mapping.items() if v})
    renamed = renamed[[c for c in renamed.columns if c in mapped]]

    numeric_targets = [c for c in renamed.columns if c not in ("pollutant", "run", "data_status")]
    for col in numeric_targets:
        coerced = pd.to_numeric(renamed[col], errors="coerce")
        n_bad = coerced.isna().sum() - renamed[col].isna().sum()
        if n_bad > 0:
            results.append(_ValidationResult("fail", f"Column mapped to **{col}**: {n_bad} value(s) are not numeric."))
        n_empty = renamed[col].isna().sum()
        if n_empty > 0:
            results.append(_ValidationResult("warn", f"Column mapped to **{col}**: {n_empty} empty cell(s)."))

    if "removal_pct" in renamed.columns:
        r = pd.to_numeric(renamed["removal_pct"], errors="coerce")
        bad = ((r < 0) | (r > 100)).sum()
        if bad:
            results.append(_ValidationResult("fail", f"**removal_pct** is outside 0-100% in {bad} row(s)."))
        else:
            results.append(_ValidationResult("ok", "removal_pct is within 0-100% in every row."))

    n_dupe = renamed.duplicated().sum()
    if n_dupe:
        results.append(_ValidationResult("warn", f"{n_dupe} fully duplicate row(s) found (not necessarily a problem -- replicate runs look identical too)."))

    # Mass balance cross-check: qe_calc = C0 x (removal%/100) / dose_g_L, vs. the
    # file's own qe_mg_g column if present. This is the single check Claude has
    # done by hand for every published-model pair so far (it is what caught Pair
    # 6's mislabelled intercept via a different route, and confirmed Pairs 7/8's
    # qe columns independently).
    has_dose_g_l = "dose_g_L" in renamed.columns
    if not has_dose_g_l and {"dose_g", "volume_mL"} <= set(renamed.columns):
        renamed = renamed.copy()
        renamed["dose_g_L"] = pd.to_numeric(renamed["dose_g"], errors="coerce") * 1000.0 / pd.to_numeric(renamed["volume_mL"], errors="coerce")
        has_dose_g_l = True

    if has_dose_g_l and "c0_mg_L" in renamed.columns and "removal_pct" in renamed.columns:
        c0 = pd.to_numeric(renamed["c0_mg_L"], errors="coerce")
        dose = pd.to_numeric(renamed["dose_g_L"], errors="coerce")
        removal = pd.to_numeric(renamed["removal_pct"], errors="coerce")
        qe_calc = c0 * (removal / 100.0) / dose
        if "qe_mg_g" in renamed.columns:
            qe_file = pd.to_numeric(renamed["qe_mg_g"], errors="coerce")
            with np.errstate(divide="ignore", invalid="ignore"):
                pct_dev = (qe_calc - qe_file).abs() / qe_file.replace(0, np.nan) * 100.0
            n_flagged = (pct_dev > tolerance_pct).sum()
            max_dev = float(np.nanmax(pct_dev)) if pct_dev.notna().any() else 0.0
            if n_flagged:
                results.append(_ValidationResult(
                    "warn",
                    f"Mass balance: {n_flagged} row(s) have qe (mass balance) vs. the file's own qe_mg_g "
                    f"differing by more than {tolerance_pct:.0f}% (max {max_dev:.1f}%). This is exactly the "
                    f"kind of discrepancy worth checking by hand before this goes further (c.f. Pair 6's "
                    f"mislabelled intercept, Pair 3's reported-vs-mass-balance qe gap)."
                ))
            else:
                results.append(_ValidationResult("ok", f"Mass balance: qe (mass balance) matches the file's own qe_mg_g in every row (within {tolerance_pct:.0f}%)."))
        else:
            results.append(_ValidationResult(
                "ok",
                "Mass balance qe was computed from C0, dosage and removal % (no reported qe column to cross-check against)."
            ))

    return results


def _build_pair_json(
    pair_id: str,
    pair_number: int,
    display_name: str,
    adsorbent: str,
    citation: Optional[str],
    pollutant_code: str,
    pollutant_name: str,
    has_pollutant_col: bool,
    primary_filename: str,
    mapping: Dict[str, str],
    reference_files: List[str],
) -> Dict:
    """Pure (no-Streamlit) builder for a guided-upload pair.json, so it can be unit tested."""
    mapped_targets = set(mapping.values())
    datasets = {
        "primary": {
            "file": primary_filename,
            "role": "primary",
            "title": "Removal % vs adsorbent dosage (uploaded via guided upload)",
            "x": "dose_g_L" if "dose_g_L" in mapped_targets else ("dose_g" if "dose_g" in mapped_targets else None),
            "y": "removal_pct",
            "columns": mapping,
            "qe_source": "reported" if "qe_mg_g" in mapped_targets else None,
        }
    }
    for k, fname in enumerate(reference_files, start=2):
        datasets[f"reference_{k}"] = {
            "file": fname,
            "role": "reference_raw",
            "title": fname,
        }
    return {
        "schema_version": 1,
        "pair_id": pair_id,
        "pair_number": pair_number,
        "display_name": display_name,
        "adsorbent": adsorbent,
        "status": "data_only",
        "status_note": (
            "Data-only: added via the guided-upload tool, not yet reviewed by the project owner/Claude "
            "and no modelling approach has been agreed. No prediction model has been chosen for this pair."
        ),
        "citation": citation or None,
        "pollutant_column": "pollutant" if has_pollutant_col else None,
        "pollutants": {pollutant_code: {"name": pollutant_name}},
        "primary_dataset": "primary",
        "datasets": datasets,
    }


def render_guided_upload() -> None:
    st.subheader("🧪 Add a New Pair — Guided CSV Upload")
    st.info(
        "This never creates a prediction model. It only ever saves a **data-only** pair -- the same "
        "starting point every pair gets. Deciding on a modelling approach is still a conversation with "
        "Claude, per the project's central objective. What this tool *does* do is the mechanical scrutiny "
        "(column mapping, numeric/range checks, mass-balance cross-check) that has so far been done by "
        "hand for every pair."
    )
    st.caption(
        "Saved files land in this app's local `data/` folder only -- nothing is committed to git. "
        "On Streamlit Community Cloud that folder does not persist past a restart; use this locally, "
        "then ask Claude to review and commit the result."
    )

    existing_ids = {p.pair_id for p in discover_pairs()}
    existing_numbers = [p.pair_number for p in discover_pairs()]
    next_number = (max(existing_numbers) + 1) if existing_numbers else 1

    st.markdown("#### 1. Pair identity")
    c1, c2 = st.columns(2)
    with c1:
        display_name = st.text_input("Display name", placeholder="e.g. Banana Peel Biochar – Methylene Blue")
        adsorbent = st.text_input("Adsorbent", placeholder="e.g. Banana peel biochar")
    with c2:
        pollutant_code = st.text_input("Pollutant code (short, e.g. MB)", max_chars=12)
        pollutant_name = st.text_input("Pollutant full name", placeholder="e.g. Methylene Blue")
    citation = st.text_input("Citation (optional -- can be added later)", placeholder="Authors. Title. Journal. Year;vol(issue):pages. doi:...")
    default_slug = _slugify(f"{adsorbent}_{pollutant_code}") if adsorbent and pollutant_code else ""
    pair_id = st.text_input("Internal pair ID (folder name, auto-filled)", value=default_slug)

    st.markdown("#### 2. Upload the dosage-removal CSV (primary dataset)")
    primary_file = st.file_uploader("Primary CSV (must include dosage and removal % columns)", type=["csv"], key="guided_primary")

    if primary_file is None:
        st.caption("Upload a file to continue.")
        return

    raw_bytes = primary_file.getvalue()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        return

    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"{len(df)} rows, {len(df.columns)} columns.")

    st.markdown("#### 3. Map each column")
    st.caption("Pick what each of the owner's original column headers means. Unmapped/'(skip)' columns are left out of the saved pair entirely.")
    mapping: Dict[str, str] = {}
    labels = [label for label, _ in MAPPING_TARGETS]
    cols_per_row = 2
    col_items = list(df.columns)
    for i in range(0, len(col_items), cols_per_row):
        row = st.columns(cols_per_row)
        for j, header in enumerate(col_items[i:i + cols_per_row]):
            guess = _guess_mapping(header)
            guess_label = STD_TO_LABEL.get(guess, "(skip - not used)")
            default_idx = labels.index(guess_label) if guess_label in labels else 0
            chosen = row[j].selectbox(f"`{header}`", labels, index=default_idx, key=f"map_{header}")
            target = LABEL_TO_STD[chosen]
            if target:
                mapping[header] = target

    mapped_targets = list(mapping.values())
    dupes = {t for t in mapped_targets if mapped_targets.count(t) > 1}
    if dupes:
        st.error(f"More than one column is mapped to: {', '.join(sorted(dupes))}. Each standard name can only be used once.")
        return

    has_pollutant_col = "pollutant" in mapped_targets

    st.markdown("#### 4. Checks")
    tolerance_pct = st.number_input("Mass-balance flag tolerance (%)", min_value=1.0, max_value=50.0, value=15.0, step=1.0)
    if st.button("▶️ Run checks", type="primary"):
        st.session_state["guided_checks"] = _run_checks(df, mapping, tolerance_pct)

    checks: List[_ValidationResult] = st.session_state.get("guided_checks", [])
    if checks:
        for r in checks:
            icon = {"ok": "✅", "warn": "⚠️", "fail": "❌"}[r.level]
            getattr(st, {"ok": "success", "warn": "warning", "fail": "error"}[r.level])(f"{icon} {r.message}")

    n_fail = sum(1 for r in checks if r.level == "fail")
    n_warn = sum(1 for r in checks if r.level == "warn")

    st.markdown("#### 5. Optional: additional reference-only files")
    st.caption("ANOVA tables, factor-level tables, adsorbent characterization, etc. -- shown read-only, not used in any calculation.")
    extra_files = st.file_uploader("Reference-only CSVs (optional, any number)", type=["csv"], accept_multiple_files=True, key="guided_refs")

    st.markdown("#### 6. Save")
    ready_fields = all([display_name, adsorbent, pollutant_code, pollutant_name, pair_id])
    if not ready_fields:
        st.warning("Fill in display name, adsorbent, pollutant code/name and pair ID above before saving.")
    if pair_id in existing_ids:
        st.error(f"Pair ID '{pair_id}' already exists -- choose a different one.")
    if not checks:
        st.info("Run the checks above at least once before saving.")

    ack = True
    if n_warn and not n_fail:
        ack = st.checkbox("I've reviewed the warnings above and still want to save this pair.")

    can_save = ready_fields and pair_id not in existing_ids and bool(checks) and n_fail == 0 and ack
    if n_fail:
        st.error("Fix the failed checks above before saving (required column missing, non-numeric data, or removal % out of range).")

    if st.button("💾 Save as data-only pair", disabled=not can_save):
        folder = DATA_DIR / pair_id
        folder.mkdir(parents=True, exist_ok=False)
        primary_filename = "01_" + primary_file.name
        (folder / primary_filename).write_bytes(raw_bytes)

        ref_notes = []
        for k, ref_file in enumerate(extra_files or [], start=2):
            fname = f"{k:02d}_{ref_file.name}"
            (folder / fname).write_bytes(ref_file.getvalue())
            ref_notes.append(fname)

        pair_json = _build_pair_json(
            pair_id=pair_id,
            pair_number=next_number,
            display_name=display_name,
            adsorbent=adsorbent,
            citation=citation,
            pollutant_code=pollutant_code,
            pollutant_name=pollutant_name,
            has_pollutant_col=has_pollutant_col,
            primary_filename=primary_filename,
            mapping=mapping,
            reference_files=ref_notes,
        )
        (folder / "pair.json").write_text(json.dumps(pair_json, indent=2, ensure_ascii=False), encoding="utf-8")

        check_lines = "\n".join(f"- [{r.level.upper()}] {r.message}" for r in checks)
        readme = f"""DATA ADDED VIA: the app's guided CSV upload tool (not yet reviewed by Claude).
Pollutant: {pollutant_name} ({pollutant_code}). Adsorbent: {adsorbent}.
Citation: {citation or '[not supplied yet]'}

Files
-----
{primary_filename} - primary dosage-removal dataset, column mapping below.
{chr(10).join(ref_notes) if ref_notes else '(no additional reference files uploaded)'}

Column mapping (original header -> standard name)
---------------------------------------------------
{chr(10).join(f'{k} -> {v}' for k, v in mapping.items())}

Checks run by the guided upload tool (mass-balance tolerance {tolerance_pct:.0f}%)
------------------------------------------------------------------------------------
{check_lines}

Next step: this is a data-only pair. Ask Claude to independently verify it (mass
balance, any published coefficients) and decide on a modelling approach with you
before any prediction gets built -- and to commit this folder to git, since this
tool does not do that.
"""
        (folder / "README_data_notes.txt").write_text(readme, encoding="utf-8")

        st.success(
            f"Saved to `data/{pair_id}/` as pair #{next_number} (data-only, no model). "
            "Ask Claude to review and commit it next."
        )
        st.session_state.pop("guided_checks", None)
        st.rerun()
