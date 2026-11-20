# CLAUDE.md — Adsorption Dosage-Removal Predictor

Notes for Claude (and any coding assistant) working in this folder.

## Who does what
- The project owner is a **chemistry student, not a programmer**. They own the science
  (data, choice of models, interpretation). Claude owns the code, git, tests and tooling.
- Explain changes in plain language with the chemistry meaning, not code jargon.
- Before changing anything that could change a **number** (a formula, fitting bound,
  initial guess, solver tolerance, benchmark constant), explain why and get the owner's OK.
  Pure code housekeeping (tests, UI, refactors with identical results) does not need approval.

## Inviolable rules
1. **Never modify, move or delete the two reference notebooks** in the project root:
   - `c28_complete_verified_workflow_six_point.ipynb`
   - `Silversol_Pb_workflow.ipynb`
   Pristine copies live in `.notebooks_backup/` and must stay byte-identical.
2. **Two separate engines — never merge them:**
   - C28 + Methylene Blue: isotherm-driven. Fit Langmuir/Freundlich/Sips to (Ce, qe), then
     solve `C0 = Ce + D·qe(Ce)` with `brentq` (xtol=rtol=1e-12).
   - Silversol + Pb(II): dose-response. Fit `R(D,C0) = (a − b(C0−100)/400)(1 − e^(−kD))` to
     removal %, derive Ce and qe algebraically. The paper's digitized Ce/qe values fail mass
     balance (Kumar et al. 2010) — do not fit isotherms to them.
3. Sips form is `Qs·(Ks·Ce)^ns / (1 + (Ks·Ce)^ns)` — Ks inside the power.
4. `app.py` must reach systems only through `models.registry.get_system(...)`.

## Status (Nov 2026)
- Stages 1–5 (engine extraction, data, unit tests, notebook parity) done.
- Stage 6 (Streamlit app: `app.py`, `ui/`) built.
- Full history and every benchmark number: `handoff/PROJECT_KNOWLEDGE_ARCHIVE.md`.

## Running things
- Tests: `python -m pytest -q` (61 tests). Run them after every code change.
- App: `streamlit run app.py`
- Owner's machine: Windows, Python 3.11, folder inside OneDrive (git lock files can
  clash with OneDrive sync — retry if git reports a lock).

## Reproducibility
- The Sips fit (6 points, 3 parameters) is sensitive to the SciPy version: SciPy 1.18
  gives Qs = 216.1004379 vs the notebook's 216.100429 and fails `test_cell7_...` at 5 places.
  Scientific libraries are therefore **pinned exactly** in `requirements.txt` to the versions
  the notebooks were verified with. Don't upgrade them without re-running parity tests.

## Ideas queued (owner to prioritise)
- Adjusted R² and AIC/AICc for fair model comparison (2 vs 3 parameters on 6 points).
- Parameter confidence intervals from the `curve_fit` covariance; prediction bands.
- More isotherms (Temkin, Redlich–Peterson).
- CSV upload for new pollutant–adsorbent pairs via the registry.
- Deploy on Streamlit Community Cloud.
