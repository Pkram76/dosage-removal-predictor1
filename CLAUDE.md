# CLAUDE.md — Adsorption Dosage-Removal Predictor

Notes for Claude (and any coding assistant) working in this folder.

## Who does what
- The project owner is a **chemistry student, not a programmer**. They own the science
  (data, choice of models, interpretation). Claude owns the code, git, tests and tooling.
- Explain changes in plain language with the chemistry meaning, not code jargon.
- Before changing anything that could change a **number** (a formula, fitting bound,
  initial guess, solver tolerance, benchmark constant), explain why and get the owner's OK.
  Pure code housekeeping (tests, UI, refactors with identical results) does not need approval.

## Working cadence (owner, 13 Dec 2026)
- From now on: **one solid feature plus one new pair per week**, instead of several small
  changes scattered through the week — easier to see a week's worth of work land at once.
  (Week of 14 Dec 2026 did two features instead of one, by the owner's own choice that week;
  Pair 8, the pair for that week, followed on 19 Dec 2026 — see the pairs table below. Week of
  24 Dec 2026 did the two remaining "Ideas queued" features together, again the owner's choice.
  Pair 9 (26 Dec 2026) came in outside the usual weekly cadence and was deployed straight to
  `all-pairs`/`pollusorb` by the owner's own explicit instruction, rather than sitting on an
  unmerged feature branch pending live review like Pairs 3–6/8 — a separate, in-progress
  feature branch (`feature/more-isotherms-and-guided-upload`) is handling an auto-add system
  meant to replace this manual per-pair process from Pair 10 onward; that branch now also
  carries Pair 9, merged in locally so the owner can see both together, but Pair 9 itself
  already shipped to `all-pairs`/pollusorb independently of this branch's own merge, which
  still waits on the three "next week" items below.)

## Central objective (owner's statement, 21 Nov 2026)
- The project predicts **removal % from adsorbent dosage**, across many
  pollutant–adsorbent pairs. Dosage → removal % is always the principal graph/output.
- Initial concentration, contact time and isotherm data are **supporting** data for
  analysis and visualisation. Never turn them into extra prediction inputs or separate
  modelling objectives without the owner's explicit decision.
- A new pair gets **no prediction model** until its dosage–removal data has been
  examined and the modelling approach agreed with the owner.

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
- Working branch: **`all-pairs`** (owner, 27 Nov 2026) holds Pairs 1–7 and is what Streamlit
  Cloud deploys; add every future pair here. `feature/pair3-oak-cupule`, `feature/pair4-rumex-mo`,
  `feature/pair6-breadfruit-biochar-cr` and `feature/uncertainty-and-model-stats` are contained in
  it and kept as history (uncertainty/model-stats work merged 10 Dec 2026; Pair 6 merged 2 Dec
  2026, owner reviewed live first). Pair 7 (11 Dec 2026) was merged straight into `all-pairs` per
  the owner's explicit instruction, since that branch **is** the main pollusorb app in practice —
  a change from Pairs 3–6, which stayed on unmerged feature branches pending live review.
- The C28 reference notebook in the root has an old local edit; owner decided (27 Nov 2026) to
  keep it as is. Leave it uncommitted and untouched; the pristine copy is in `.notebooks_backup/`.
- Deployment target: Streamlit Community Cloud, branch `all-pairs`, main file `app.py`.

## Pairs
| # | Pair | Where | Status |
|---|---|---|---|
| 1 | C28 – Methylene Blue | `data/c28_data.py`, `models/c28_system.py` | Verified model (isotherm route) |
| 2 | Silversol – Pb(II) | `data/silversol_data.py`, `models/silversol_system.py` | Verified model (dose-response route) |
| 3 | Oak cupule AC – Crystal Violet & Naphthol Blue Black (Alkhabbas et al., IJERPH 2023) | `data/oak_cupule_cv_nbb/` | Data-only |
| 4 | Rumex abyssinicus – Methyl Orange (Abewaa et al., Heliyon 2023) | `data/rumex_abyssinicus_mo/`, `models/quadratic_surrogate.py` | Quadratic surrogate (owner's choice, 23 Nov 2026) |
| 5 | Forsterite (Mg₂SiO₄) nanoparticles – Evans Blue (Magdy et al., Sci Rep 2024) | `data/forsterite_ebd/`, `models/published_isotherms.py` | Data-only, interactive (merged 30 Nov 2026) |
| 6 | Breadfruit leaf biochar – Congo Red (Bhatlu et al., Adsorption Sci. & Technol. 2023) | `data/breadfruit_biochar_cr/`, `models/published_bbd_model.py` | Published RSM-BBD model, evaluated as reported (owner's choice, 2 Dec 2026) |
| 7 | Iron-modified activated carbon – Acid Red 14 (Barjasteh-Askari et al., Heliyon 2021) | `data/fe_ac_acid_red14/`, `models/published_bbd_model.py` | Published RSM-CCD model, evaluated as reported (merged 11 Dec 2026) |
| 8 | Pomegranate-residual activated carbon – Reactive Blue 19 (Radaei et al., J Environ Health Sci Eng 2014) | `data/pomegranate_ac_rb19/`, `models/published_bbd_model.py` | Published RSM-CCD model, evaluated as reported (added 19 Dec 2026, on feature branch pending owner review) |
| 9 | Chemically activated bamboo biochar – Ciprofloxacin (Wakejo et al., Adsorption Sci. & Technol. 2022:2699530) | `data/bamboo_biochar_cip/`, `models/published_bbd_model.py` | Published RSM-CCD model, evaluated as reported (merged straight into `all-pairs`/pollusorb 26 Dec 2026, per the owner's explicit instruction) |

### Pair 6 notes (published response-surface model)
- Unlike Pair 4, this paper gives a real, validated quadratic model (its "Eq. 4") in actual
  units over 4 factors (A = C₀, B = dosage, C = pH, D = time). Nothing is fitted by the app;
  the equation is evaluated exactly as published (`models/published_bbd_model.py`, mirroring
  how `models/published_isotherms.py` treats Pair 5's isotherm curves).
- Owner's choice (2 Dec 2026): dosage stays the only adjustable slider by default (central
  objective); C₀/pH/time are fixed at the design's centre point, changeable only in an
  "Advanced" expander — not separate prediction inputs.
- **Data-quality fix, not a code bug:** the owner's `6_model_coefficients.csv` lists the
  intercept under the term label "A" (−17.78963) and omits the true linear-A coefficient.
  Recovered by refitting the same quadratic form by OLS to the owner's own 29-run table
  (`2_bbd_experiments.csv`): R² = 0.97079 vs. measured removal (paper reports 0.9708),
  R² > 0.999 vs. the file's own `predicted_removal_pct` column, every other coefficient
  matches the file exactly. Recovered: intercept = −17.78963, A = 2.28584. The original CSV
  is untouched; `pair.json` → `published_model.coefficients` holds the corrected set, with
  the derivation recorded in `coefficient_source_note`. `7_ols_refit_coded.csv` was an
  earlier, now-superseded coded-space sanity check kept for reference.
- `4_fit_statistics.csv` (two stacked tables, different headers, one CSV) and
  `5_isotherm_kinetic_parameters.csv` (some data rows carry one extra trailing comma beyond
  the header's column count) don't fit the single-rectangular-table loader. Added a new
  dataset role, `"reference_raw"` (`data/csv_pairs.py`, `ui/surrogate_view.render_reference_raw_tab`),
  for a reference file shown read-only without going through the generic column-mapped
  loader — generic, available to any future pair with similar files.
- Model behaviour: never negative over the full design space; ~20 % of the space (always at
  its extreme corners) predicts slightly above 100 %, same harmless overshoot as Pair 4,
  handled the same way (capped display + note).

### Uncertainty bands and model-comparison stats (owner, 10 Dec 2026)
- New shared module `models/uncertainty.py`: `mc_param_draws` (fixed-seed Monte Carlo parameter
  sampler, `seed=20261210`, so bands never jitter between reruns), `percentile_band` (5th/95th
  percentile → "90% band", the convention used everywhere this appears), `adjusted_r2`,
  `aic_aicc` (AIC/AICc, corrected for few data points relative to parameter count).
- **Pairs 1 (C28) & 2 (Silversol):** a 90% band drawn around the *active/currently-selected*
  curve only (not every candidate model or C₀ level), via Monte Carlo draws from
  `refit_models()`'s `curve_fit` covariance — available in the Interactive Visualizations tab
  behind a "Show uncertainty band" checkbox, on by default. Pair 1's audit table also gained
  `k (params)`, `Adj. R²` and `AICc` columns so the 2-parameter isotherms (Langmuir, Freundlich)
  are compared fairly against the 3-parameter Sips on only 6 points — this and the next item are
  the "Adjusted R² and AIC/AICc" item from Ideas queued, now done.
- **Pair 4 (quadratic surrogate):** same band mechanism (covariance tracked in
  `QuadraticSurrogate.__post_init__`) plus an `AICc` column in its stats table, comparable across
  the three one-variable surrogates since they all have 3 parameters.
- **Pair 6 (published RSM-BBD model):** *not* a refit — per the owner's instruction, the band
  uses the paper's own already-reported residual standard deviation (`std_dev=1.97`,
  `residual_df=14`, from `4_fit_statistics.csv` / `3_anova.csv`, cross-checked:
  `sqrt(3.88) = 1.97`), converted to a t-based 90% interval. Recorded in `pair.json` →
  `published_model.std_dev_reported` / `.residual_df` / `.std_dev_source_note`. Consistent with
  this pair's "evaluated as reported, nothing fitted by the app" principle.
- **Bug found and fixed along the way:** `app.py`'s `get_cached_refit(_system)` had no hashable
  argument (`_system` is underscore-prefixed, so Streamlit's `@st.cache_data` skips it when
  hashing) — every pair shared one cache entry, so whichever system's refit ran first in the
  session was silently reused for every other pair afterward. Caught live when Pair 2's band
  didn't render (it was using Pair 1's cached isotherm-fit dict). Fixed by adding a plain
  `system_id` argument so the cache key actually varies by system. This bug predates this
  session's changes but was only quietly exercised before (`get_cached_refit` was previously
  called only in "Re-fit Models Dynamically" mode) — worth knowing if the re-fit comparison
  table ever looked wrong for a pair touched after another one earlier in a session.
- Merged into `all-pairs` 10 Dec 2026 (was `feature/uncertainty-and-model-stats`, owner reviewed
  live first, same as Pair 6).

### Pair 7 notes (published response-surface model, Central Composite Design)
- Unlike Pair 6's Box-Behnken design, this paper (Barjasteh-Askari et al. 2021, Heliyon 7:e07191,
  PMCID PMC8188370) uses a **Central Composite Design** (CCD, rotatable, α=2: 16 factorial + 8
  axial + 6 centre = 30 runs) and gives its quadratic model ("Eq. 4") in **coded units**, as a
  **reduced** term set (linear A,B,C,D; interactions only AC, AD, BC; quadratic only B², C², D² —
  no A², AB, BD or CD). Factors: A = initial AR14 concentration (mg/L), B = pH, C = adsorbent
  dose (g/L, already — no unit conversion needed, unlike Pair 6's g/100 mL), D = contact time
  (min). `principal_factor` is "C" (dosage, central objective), not "B" as in Pair 6.
- **`models/published_bbd_model.py` and `ui/published_model_view.py` were generalised, not
  duplicated**, to support this: an optional `"terms"` list in `pair.json` lets a pair declare a
  reduced term set (Pair 6 still implicitly requires all 14, since it declares no `"terms"` key);
  an optional `"coding"` dict (`{factor: {"center", "half"}}`) switches `predict()` to evaluate in
  coded units (Pair 6 has none, so stays in actual units, unchanged); per-factor `"step"`/`"fmt"`
  and a `"dose_to_g_L"` multiplier in `pair.json` replace what used to be hardcoded, Pair-6-only
  dicts in the view; the view now computes model predictions on the fly via `predict_df()` rather
  than requiring a pre-stored `removal_pct_model` column (Pair 7's CCD file doesn't have one; Pair
  6's does, and the two now agree closely rather than the view trusting the file's own column).
  Re-ran Pair 6's tests after this refactor: all pass unchanged, same numbers.
- **Data verification (no transcription bug found, unlike Pair 6):** independently refit the
  same reduced quadratic by OLS on the owner's own 30-run table (`01_ccd_experimental_design_runs.csv`):
  every coefficient matched the paper's `02_rsm_quadratic_model.csv` to within ±0.005 (its own
  rounding), R² = 0.96894 matched both the paper's reported 0.969 and the extractor's own
  independent check (0.9689). Mass balance (Cₑ, qₑ in file 01) also independently confirmed
  consistent with `removal_pct`/`c0_mg_L`/`dose_g_L` to within rounding.
- **No reported residual standard deviation available** (unlike Pair 6, whose paper prints
  "Std. Dev." directly): `02_rsm_quadratic_model.csv`'s fit-statistics rows give F, p, R²,
  Adjusted R², Predicted R² and Adequate Precision, but no Std. Dev. or ANOVA mean-square. The
  90% band therefore uses a value this app computes — the standard deviation of (actual − model)
  evaluating the paper's own, independently-verified Eq. 4 against the paper's own 30 runs
  (3.3057, df = 30 − 11 = 19) — clearly labelled in `pair.json` → `published_model.std_dev_source_note`
  as computed by the app from the paper's own equation and data, not a paper-reported figure and
  not a new fit. Matches the extractor's own independent check (RMSE 3.31) closely.
- **Model behaviour differs from Pair 6/4's overshoot:** this reduced coded-units model can go
  *below 0 %* as well as above 100 % at the extreme corners of the design space (as low as about
  −49 % at A=150 mg/L, B=pH 10, C=0.1 g/L, D=5 min) — confirmed numerically, not a bug in the
  refit. The default dosage-only sweep at the design centre stays within [0, 100] throughout. The
  app now caps display at both ends (0% and 100%) with a matching warning either way; this
  below-0% case didn't exist for Pair 6 so the view previously only had the >100% half of it.
- **Minor internal discrepancy in the owner's own source files, not yet resolved:** the isotherm
  study's stated C₀ range is "30–150 mg/L" in `03_kinetic_isotherm_parameters.csv`'s own
  `Isotherm_conditions` row, but "50–150 mg/L" in `04_thermodynamic_parameters.csv`'s `conditions`
  row, for what appears to be the same (or a related) isotherm/temperature study. Neither file was
  changed; flagged here for the owner to check against the paper if it matters later (files 03–05
  are reference-only in this app — not used by the dosage-removal model — so this doesn't affect
  any prediction).
- `02_rsm_quadratic_model.csv`, `03_kinetic_isotherm_parameters.csv`, `04_thermodynamic_parameters.csv`
  and `05_adsorbent_characterization.csv` are all `role: "reference_raw"` (each is a single
  rectangular table, but with a "value" column that mixes numbers and free text by row type —
  simpler and safer to show as reference text than to force through the strict column-mapped
  loader). Only `01_ccd_experimental_design_runs.csv` (the dosage-removal data) is a normal
  column-mapped dataset.

### Pair 8 notes (published response-surface model, Central Composite Design)
- Citation (owner, 19 Dec 2026): Radaei E, Alavi Moghaddam MR, Arami M. Removal of reactive
  blue 19 from aqueous solution by pomegranate residual-based activated carbon: optimization
  by response surface methodology. J Environ Health Sci Eng. 2014;12(1):65.
  doi:10.1186/2052-336X-12-65
- **Data came pre-packaged like Pair 7's**, not raw dosage-removal points needing a modelling
  decision: a 31-run rotatable CCD (16 factorial + 8 axial + 7 centre, alpha = 2) for pH,
  adsorbent dose, initial RB19 concentration and contact time, the paper's own full 15-term
  coded-units quadratic model (constant + 4 linear + 4 quadratic + all 6 interactions — the
  full set, like Pair 6, not a reduced set like Pair 7), its ANOVA table, factor levels/dye/
  adsorbent properties, and a reported optimum + three confirmatory runs. Following the same
  principle as Pairs 6/7 ("evaluated as reported, nothing fitted by the app"), built this as a
  `published_model` pair reusing the existing generalised `models/published_bbd_model.py` and
  `ui/published_model_view.py` — **no changes needed to either** beyond one unrelated fix below.
  Factors: A = pH, B = adsorbent dose (the central objective/principal factor), C = initial
  RB19 concentration, D = contact time — matching the paper's own x1–x4 labelling.
- **Independent verification (no transcription bug found, like Pair 7):** refit the same full
  15-term quadratic by OLS on the owner's own 31-run table (`01_rsm_design_matrix_31runs.csv`):
  every coefficient matched the paper's `02_regression_coefficients_coded.csv` to within ±0.002
  (its own 4-decimal rounding), R² = 0.99168 matched both the paper's reported 0.9917
  (`05_optimum_and_validation.csv`) and the ANOVA table's own Regression-SS/Total-SS = 0.99168
  (`03_anova.csv`), and the refit's predictions matched the file's own `removal_pred_pct` column
  to within 0.008 (rounding only). Evaluating the equation at the reported optimum (pH 11, dose
  1.025 g/L, C₀ 100 mg/L, time 6.8 min) gives 98.08 %, matching the paper's stated 98.1 %. Mass
  balance (qe = C₀ × removal% ÷ dose) matched the file's own `qe_exp_mgg_derived` column to
  within 0.004 mg/g.
- **Residual standard deviation** for the 90% band comes from the paper's own ANOVA table
  (Residual error, Adj MS = 2.86, DF = 16 → std dev = √2.86 = 1.6912), the same approach as
  Pair 6 (Pair 7 had no such figure and the app had to compute one itself).
- **Model behaviour:** over the full coded design cube the equation ranges from about 19.5 % to
  124.2 % at the extreme corners (same harmless over/undershoot pattern as Pairs 6/7); the
  default dosage-only sweep at the design centre stays within [44.7, 80.9] % throughout.
- **One small, unrelated bug fixed along the way:** `ui/published_model_view.py` read
  `spec['pred_r2_reported']` by direct dict indexing, so any published-model pair without a
  reported Predicted R² (this paper's own fit-statistics table gives R² and Adjusted R² but no
  Predicted R² — Pairs 6 and 7's papers happened to report one, this one doesn't) crashed the
  page outright. Made the line optional — it simply omits the Predicted R² clause when absent —
  pure UI housekeeping, no existing pair's displayed numbers changed.
- **One remaining open item for the owner, not blocking anything technical:** the exact
  adsorbent description — used "Pomegranate-residual activated carbon" as given; let Claude
  know if a more specific name (e.g. the activation method) should replace it.
- Added on a new branch (`feature/pair8-pomegranate-ac-rb19` off `all-pairs`), left **unmerged**
  pending live review — same convention as Pairs 3–6 (Pair 7 was the one exception, merged
  immediately per explicit instruction).

### Week of 24 Dec 2026: more isotherms + guided CSV upload
Both remaining items from "Ideas queued" done in the same week, by the owner's own choice
(again a deviation from one-feature-per-week, same as the 14 Dec week).

#### More isotherms (Pair 1 extra candidates + Pair 5 infrastructure)
- **Pair 1 (C28 – Methylene Blue):** added Temkin and Redlich-Peterson as two new formulas
  in `models/isotherms.py`, and a new `C28MethyleneBlueSystem.fit_extra_candidates()` method
  that fits both to the same 6 verified (Ce, qe) points as Langmuir/Freundlich/Sips. Shown as
  a second table in the Scientific Audit & Reference tab ("Additional candidate isotherms"),
  with the same k/R²/Adj. R²/AICc columns as the main table.
  - **Deliberately kept out of `_MODEL_SPECS` / `supported_models`:** they have no
    notebook-verified benchmark (`c28_complete_verified_workflow_six_point.ipynb`'s Cell 7
    never fit them, and that notebook is inviolable), so they don't appear in the "Select
    Equilibrium Model" prediction dropdown and can't be chosen for `predict_point()` — it
    still raises `ValueError` for them, same as before this feature existed. **Sips remains
    the model used for every prediction in the app, unchanged.** Adding these two rows
    changes no existing benchmark number; it only adds two new comparison rows.
  - Worth knowing for the next modelling conversation: on raw R² both new candidates actually
    beat Sips on this 6-point dataset (Temkin R² = 0.9693 with only 2 parameters vs. Sips'
    0.9630 with 3; Redlich-Peterson R² = 0.9693 with 3 parameters, same as Sips's parameter
    count). The table flags this but does not act on it — switching the active model is a
    modelling decision for the owner, not something this table changes on its own.
- **Pair 5 (Forsterite – Evans Blue):** `models/published_isotherms.py` generalised to
  support a `"redlich_peterson"` form (reusing `models/isotherms.py`'s new function), so a
  Redlich-Peterson curve can be added to Pair 5's isotherm tab the moment the owner supplies
  the paper's reported A/B/beta constants — same "evaluate the paper's own constants, fit
  nothing" principle as the pair's existing Langmuir/Freundlich/Temkin curves. **No Pair 5
  data was touched**: the paper's Table 2 (as extracted into `pair.json`) has no
  Redlich-Peterson entry, and none was invented — `pair.json → isotherm_models` still only
  has the three forms it always had.
- 160 tests total (159 pass; same one pre-existing SciPy-version mismatch) —
  `tests/test_more_isotherms.py`.

#### Guided CSV upload
- New sidebar entry "➕ Add a New Pair (Guided Upload)" (`ui/guided_upload_view.py`), first
  raised as a queued idea back in November and finally built once the owner flagged the real
  concern with it: a guided upload only earns its keep if it does the same scrutiny Claude has
  been doing by hand for every pair (mass balance, range/numeric sanity) rather than skipping it.
  So the tool:
  - Lets the owner upload the primary dosage-removal CSV, map each of its original column
    headers to a standard name (with a best-guess default per header), and optionally attach
    extra reference-only CSVs (ANOVA tables, properties, etc., stored `role: "reference_raw"`,
    never loaded through the column-mapped path).
  - Runs the same checks `data/csv_pairs.py`'s `validate()` already enforces (numeric dtype,
    removal % in 0–100, empty cells) **plus the one check `validate()` doesn't do**: a
    mass-balance cross-check (qe from C₀ × removal% ÷ dose vs. the file's own reported qe,
    flagged past a configurable tolerance) — this is exactly the check that caught Pair 6's
    mislabelled intercept and confirmed Pairs 3/7/8's qe columns, now automated.
  - **Can only ever save a `status: "data_only"` pair — it has no code path to create a
    prediction model.** Deciding on a modelling approach stays a conversation with Claude, per
    the central objective ("a new pair gets no prediction model until its dosage–removal data
    has been examined and the modelling approach agreed with the owner"). Saving is blocked
    while any check is failing, and requires an explicit acknowledgement checkbox if only
    warnings remain.
  - Writes directly into this running app's local `data/<pair_id>/` folder (original file
    bytes unchanged, a generated `pair.json`, and a `README_data_notes.txt` recording the
    column mapping and every check result) — **does not touch git**, consistent with "Claude
    owns git." On the owner's own machine (`streamlit run app.py` locally) this is the real
    project folder, so the new pair shows up immediately; on Streamlit Community Cloud the
    container's filesystem is ephemeral, so anything saved there is lost on restart/redeploy —
    the tool's own banner says so. Either way, the new pair still needs Claude's review
    (independent verification, same as every pair so far) and a commit before it's real.
  - `tests/test_guided_upload.py` includes an integration test that builds a `pair.json` the
    same way the tool does and loads it through the real `data/csv_pairs.discover_pairs()` /
    `DatasetPair.validate()` / `load_dataset()` pipeline — not just checking the tool's own
    logic in isolation.
- **Owner-only gate (owner, 24 Dec 2026 — "the add option should only show to me, not anyone
  who accesses the site"):** the "Add a New Pair" entry is **hidden from the sidebar dropdown
  entirely** unless a password has been both configured and typed in that browser session.
  - Password lives in `.streamlit/secrets.toml` (already `.gitignore`d, never committed/pushed)
    under the key `guided_upload_password`. A committed template,
    `.streamlit/secrets.toml.example`, has the setup steps for both the local app (copy the
    file, drop the `.example`, fill in a real password, restart) and Streamlit Community Cloud
    (paste the same line into the app's Settings → Secrets box).
  - **Safe default: no configured password = the page is hidden from everyone, owner included**
    — it never "falls open." A small "🔒 Owner tools" box always sits at the bottom of the
    sidebar (harmless to show — just a password field, says nothing about what it unlocks) for
    typing the password once per browser session; `app.py`'s `_owner_session_unlocked()` checks
    it both when building the sidebar's option list and again before actually rendering the
    guided-upload page, so a stale selection can't slip through either.
  - `tests/test_owner_gate.py` confirms the page is absent with no secrets.toml at all (the
    normal state of this repo), stays absent after a wrong password, and only appears/renders
    after the correct one.
- Added on a new branch (`feature/more-isotherms-and-guided-upload` off `all-pairs`), left
  **unmerged** pending live review — same convention as Pairs 3–6 and the 14 Dec features.
- 164 tests total (163 pass; same one pre-existing SciPy-version mismatch) after the owner-gate
  addition — `tests/test_owner_gate.py`.

### Pair 9 notes (published response-surface model, Central Composite Design)
- Citation (owner, 26 Dec 2026): Wakejo YA, et al. Adsorption of ciprofloxacin from aqueous
  solution using chemically modified bamboo biochar: optimization by response surface
  methodology. Adsorption Science & Technology. 2022;2022:2699530. doi:10.1155/2022/2699530.
- **Owner's extraction flags more paper-internal inconsistencies than any pair so far** (its
  own CSVs carry `note`/`verification_note` columns calling most of them out already) -- this
  app resolves the ones that touch the dosage-removal model and leaves the rest (kinetics,
  isotherms, thermodynamics -- reference-only, never used for prediction) exactly as printed:
  - A 30-run rotatable CCD (16 factorial + 8 axial + 6 centre, alpha=2) for A = initial CIP
    concentration (mg/L), B = adsorbent dose (g/L, the central objective/principal factor),
    C = pH, D = contact time (min) -- matching the paper's own labelling. The paper's own
    coded-units quadratic ("Eq. 19") is a **reduced 9-term set**: linear A,B,C,D; interactions
    only AB, BD, CD; quadratic only B², C² (no A², D², AC, AD or BC) -- same shape of reduction
    as Pair 7, different terms kept.
  - **Independent verification matched the coefficients, but not the paper's own reported fit
    stats:** OLS-refitting Eq. 19 on the paper's own 30 runs (`01_ccd_design_runs.csv`) matches
    every coefficient to within ±0.005 (rounding) -- but gives R²=0.9904, Adj.R²=0.9861, not the
    paper's printed 0.9876/0.982. Cause found: the paper's own ANOVA table's 10 listed term
    sums-of-squares add to 4695.98, not its own stated Model SS of 4671.16 (`03_anova_and_model.csv`,
    already flagged there by the extraction). This app uses its own refit figures (which match
    the extraction's independently "verified_in_this_extraction" values exactly), not the
    paper's. Strong cross-check: evaluating this refit at the paper's own reported
    validation-optimum (pH 7.5, dose 0.5 g/L, C₀ 20 mg/L, time 46.257 min) gives 96.03% removal,
    matching the paper's stated 96.02% almost exactly.
  - **A real transcription error found and fixed (data-quality fix, not a code bug), like
    Pair 6's intercept:** `02_factor_levels_and_conditions.csv` prints factor D's (contact
    time) centre-point as 30.0 min, but this contradicts its own low/high values (18.75/46.25,
    whose midpoint is 32.5) and every centre-point run in `01_ccd_design_runs.csv` (all report
    D=32.5 at D_coded=0.0). `pair.json → published_model.coding` uses the verified 32.5, not
    the table's literal 30.0 -- confirmed correct by the optimum-prediction cross-check above
    (using 30.0 would not reproduce 96.02%). The same file's star(-alpha) value for factor B
    (0.125 g/L) is also inconsistent with the run data (run 27: B=0.25 at B_coded=-2.0,
    consistent with low=0.5/high=1.0/centre=0.75); the app uses the verified 0.25.
  - **Residual standard deviation** for the 90% band comes from this app's own OLS refit
    (1.504 over 20 residual degrees of freedom), cross-checked against the paper's own ANOVA
    Residual mean square (2.26, √2.26=1.503) -- same cross-checked approach as Pairs 6/8.
  - **Two individual rows' residuals don't reconcile:** the design-matrix file's own reported
    per-run residual disagrees with this extraction's independent recompute at runs 2 and 7
    (flagged `MISMATCH` in a `residual_match` column) -- both columns are kept and shown,
    nothing is hidden or silently corrected.
  - **Model behaviour:** over the full coded design cube the equation ranges from about -15%
    to +116% at the extreme corners (same harmless over/undershoot pattern as Pairs 6-8); the
    default dosage-only sweep at the design centre stays within [61.0, 99.5]% throughout.
  - **A new small, generic code change (pure housekeeping, no owner approval needed):** this
    pair's primary CSV carries one leading `source,<citation>` line before its real header row
    (a different style from Pairs 7/8, which put `source` as a trailing column instead) --
    `data/csv_pairs.py`'s `load_dataset()` gained an optional `"skiprows"` count in a dataset's
    `pair.json` entry (default 0, so every existing pair's behaviour is unchanged) to skip such
    a line without ever touching the file on disk. Pair 9's `ccd_runs` dataset sets
    `"skiprows": 1`.
- Added on a new branch (`feature/pair9-bamboo-biochar-cip` off `all-pairs`). **Per the owner's
  explicit instruction (26 Dec 2026), this one goes straight onto `localhost` and the deployed
  `pollusorb` site** rather than waiting on a feature-branch live review like Pairs 3-6/8 --
  see the working-cadence note below. Starting with Pair 10, new pairs are expected to go
  through the (not-yet-built) auto-add system instead of this manual process. **On this branch,
  Pair 9 is folded in alongside the guided-upload/owner-gate work (merged 26 Dec 2026) purely
  so the owner can see both together on localhost** — Pair 9 itself already shipped to
  `all-pairs`/pollusorb independently; this branch's own merge into `all-pairs` still waits on
  the three "next week" items under "Ideas queued" below.

### Week of 14 Dec 2026: cross-pair overview page + two-factor sensitivity contour
- **Cross-pair overview page** (`ui/overview_view.py`): a new "📋 Overview — All Pairs" entry,
  first/default in the sidebar's system/pair dropdown. One table + one bar chart comparing all
  7 pairs: pollutant(s), adsorbent, modeling approach, best measured removal % (max of each
  pair's own `removal_pct` data), and model fit quality (R², read from each pair's own
  already-computed numbers — benchmark R² for Pairs 1/2, surrogate R² for Pair 4, `r2_reported`
  for Pairs 6/7). Pairs 3 and 5 honestly show "No prediction model" rather than a invented
  number, since the owner decided those two get no model. Purely a summary/navigation aid —
  computes nothing new, just reads what each pair/system already reports about itself.
- **Two-factor sensitivity contour** (`ui/published_model_view.py`, Pairs 6 & 7 only): a new
  expander under the Published Model tab letting the owner pick any two of the four factors
  and see a removal % contour/heatmap across both at once (the other two factors held at
  whatever the main sliders above are currently set to), instead of only ever sweeping dosage
  alone. Generic across both published-model pairs (reuses `model.factors`/`model.predict`,
  no pair-specific code), with a marker showing the current selection on the contour.
- 125 tests total then (124 pass; same one pre-existing SciPy-version mismatch). Now 139 after
  Pair 8 (138 pass; same one pre-existing SciPy-version mismatch) — see "Pair 8 notes" above.

### Adding a new pair (data-only)
1. Create `data/<adsorbent>_<pollutants>/` and copy the owner's CSV files in **unchanged**.
2. Add `pair.json` (copy `data/oak_cupule_cv_nbb/pair.json`): map every original column
   header to a standard name, set `primary_dataset` to the dosage file, and set
   `qe_source` to `reported` or `calculated` for each dataset.
3. Add a test with the files' SHA-256 checksums (see `tests/test_csv_pairs.py`).
4. No `app.py` change is needed: `data/csv_pairs.discover_pairs()` finds it automatically.
- `.gitattributes` stores CSVs byte-exact (no line-ending conversion).
- Pair 3 data notes: three files give dose in g (100 mL), `fourth_variable.csv` gives g/L;
  dosage.csv reported qe is 0–13 % below mass-balance qe; CV isotherm.csv disagrees
  with concentration.csv at high Ce (660 vs 471 mg/g near Ce ≈ 35) — owner to check source.
- Pair 3 citation (owner, 2 Dec 2026): Alkhabbas M, Al-Ma'abreh AM, Edris G, Saleh T, Alhmood H.
  Adsorption of Anionic and Cationic Dyes on Activated Carbon Prepared from Oak Cupules: Kinetics
  and Thermodynamics Studies. Int J Environ Res Public Health. 2023;20(4):3280.
  doi:10.3390/ijerph20043280

### Pair 5 notes (data-only)
- Owner: "as interactive as possible, don't force interactivity". No dosage model: the dosage
  curve is a step (75–80 % up to 0.8 g/L, 100 % at 1 g/L) and the paper's Langmuir + mass
  balance does not reproduce the removal studies (C0 study implies qe 71–80 mg/g > qmax 42.3).
- One file holds several studies; `pair.json` splits rows by `point_id` (`row_filter`).
  Extra analyses: pH and agitation speed. Isotherm tab draws the paper's Langmuir,
  Freundlich and Temkin curves from Table 2 constants (nothing fitted) with a Ce slider.
- qe labels: `qe_source: file` (neutral on graphs); `qe_provenance` shows Reported /
  Calculated † in the Data Sources table only (owner, 30 Nov 2026).
- Paper issues: Fig. 14 vs Fig. 15 kinetic points disagree; kinetic qt ≈ 5 mg/g vs ≈ 10 from
  the removal-vs-time data (conditions unstated); PSO k2 is negative in Table 3 (no curve drawn).

### Pair 4 notes (quadratic surrogate)
- Paper has a BBD optimisation but no regression equation. Owner chose a quadratic surrogate,
  "reasonably close to reported values while interactive".
- Implemented as three separate 1-variable quadratics (dosage = principal, C0, contact time),
  each fitted to the owner's CSV study, sliders limited to the measured range.
- A 4-factor quadratic on the paper's Table 4 (`bbd_runs_table4.csv`, transcribed by Claude)
  was rejected: LOO R² 0.14 and 81 % at the reported 98.5 % optimum; Table 4 also contradicts
  the paper's one-variable dosage graph.
- Contact-time quadratic exceeds 100 % (62–84 min); the app caps display at 100 % with a warning.
- Owner asked (23 Nov) to hide in the app: the "not a prediction input" captions, the Table 4
  transcription note, the ‡ bullet and "by the project owner" in the Data Sources tab.
  The owner's "reported/interpolated" `data_status` column stays in the files but is hidden.
- Dosage-study pH 6 / 60 min confirmed by the owner (28 Nov 2026); C0 20 mg/L and 100 mL are confirmed by qe.
  The Pair 4 CSV values come from the owner's extraction of the paper and are taken as correct.

## Running things
- Tests: `python -m pytest -q` (`pytest.ini` limits collection to `tests/`; run and check the
  count printed — it has moved with every pair and feature this merge brings together).
  Run them after every code change. Test-only packages: `requirements-dev.txt`.
- App: `streamlit run app.py`; on the owner's laptop double-click `run_app.bat`, which also
  turns on polling + reload-on-save (needed for OneDrive) for that run only.
  There is deliberately no `.streamlit/config.toml`, so the cloud uses Streamlit defaults.
- Owner's machine: Windows, Python 3.11, folder inside OneDrive (git lock files can
  clash with OneDrive sync — retry if git reports a lock).

## Reproducibility
- The Sips fit (6 points, 3 parameters) is sensitive to the SciPy version: SciPy 1.18
  gives Qs = 216.1004379 vs the notebook's 216.100429 and fails `test_cell7_...` at 5 places.
  Scientific libraries are therefore **pinned exactly** in `requirements.txt` to the versions
  the notebooks were verified with. Don't upgrade them without re-running parity tests.
- `requirements.txt` also pins `streamlit==1.67.0` and `plotly==7.1.0` (owner's laptop,
  28 Nov 2026), because unpinned Streamlit releases have broken Community Cloud apps.
  Deploy with **Python 3.11** (Advanced settings; cannot be changed without redeploying).

## Ideas queued (owner to prioritise)
- ~~Adjusted R² and AIC/AICc for fair model comparison (2 vs 3 parameters on 6 points).~~ Done
  10 Dec 2026 — see "Uncertainty bands and model-comparison stats" above.
- ~~Parameter confidence intervals from the `curve_fit` covariance; prediction bands.~~ Done
  10 Dec 2026 — same section.
- ~~More isotherms (Temkin, Redlich–Peterson).~~ Done 24 Dec 2026 — see "More isotherms
  (Pair 1 extra candidates + Pair 5 infrastructure)" below.
- ~~Guided CSV upload for new pollutant–adsorbent pairs via the registry.~~ Done 24 Dec
  2026 — see "Guided CSV upload" below.
- ~~Cross-pair overview/comparison page (owner: "upcoming weeks").~~ Done 14 Dec 2026 —
  see "Week of 14 Dec 2026" above.
- Deploy on Streamlit Community Cloud.
- **Auto-scrutiny + auto-modelling for new pairs (owner, 24 Dec 2026 — "next week, we need
  to find a way to do both the mechanical scrutiny in the csv files and also choose the
  modelling approach, so that the application does the assigning and graph representation
  itself provided the values are enough to plot all the graphs and figures which can be
  plotted from it. That will save manual work for you").** Not started. The mechanical-
  scrutiny half already exists (guided upload's checks above); this would go further and have
  the app itself pick a modelling approach and auto-generate the relevant graphs/figures
  whenever a new pair's data is sufficient to support them.
  - **Worth raising with the owner before building:** this sits in direct tension with the
    central objective's existing rule that *"a new pair gets no prediction model until its
    dosage–removal data has been examined and the modelling approach agreed with the owner"* —
    every pair so far (isotherm-fit vs. dose-response vs. quadratic-surrogate vs.
    published-equation) needed a judgment call Claude made by reading the paper and the data
    together (e.g. Pair 4's surrogate was chosen specifically because a 4-factor fit failed
    validation; Pair 5 got no model at all because the paper's own isotherm didn't reproduce
    the removal data). An automatic assigner would need either a narrow, pre-agreed decision
    rule (e.g. "if a pair ships a paper-reported response-surface equation, treat it as
    `published_model`, like Pairs 6–8") that the owner explicitly signs off on in advance, or
    it would quietly make the modelling-approach call the principle currently reserves for a
    live conversation. Decide which with the owner before writing any code.
  - **Plan for next week (owner, 24 Dec 2026):** the owner will set the real
    `guided_upload_password` themselves (locally and/or on Streamlit Community Cloud); then
    Claude and the owner work out the narrow, pre-agreed decision rule above and get the
    owner's explicit sign-off on it before any code is written; and the "🔒 Owner tools"
    sidebar box itself (not just the guided-upload page behind it) should become fully hidden
    from anyone who isn't the owner, not just harmless-looking-but-visible as it is now —
    needs a design that doesn't just move the "is this really hidden" question up one level
    (e.g. a URL query-parameter gate, rather than always rendering a password box for every
    visitor). **Merging `feature/more-isotherms-and-guided-upload` into `all-pairs` waits until
    all of this is done** — owner's explicit instruction, 24 Dec 2026.
