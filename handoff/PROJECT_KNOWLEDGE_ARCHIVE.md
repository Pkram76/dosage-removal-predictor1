# PROJECT KNOWLEDGE ARCHIVE: ADSORPTION DOSAGE-REMOVAL PREDICTOR

**Document Version:** 1.0 (Comprehensive Technical & Scientific Handoff)  
**Creation Date:** 2026-11-17  
**Project Root Directory:** `c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor`  
**Python Environment:** Python 3.11.3 (`C:\Users\psudh\AppData\Local\Programs\Python\Python311\python.exe`)  
**Core Dependencies Installed:** NumPy 2.4.6, SciPy 1.17.1, Pandas 3.0.6, Matplotlib 3.11.1, OpenPyXL 3.1.5  
**Core Dependencies to Install for Stage 6:** Streamlit (`>=1.30.0`), Plotly (`>=5.18.0`), Pytest (`>=7.4.0`)  
**Authoritative Reference Notebooks (NEVER MODIFY):**  
1. `c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor\c28_complete_verified_workflow_six_point.ipynb`  
2. `c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor\Silversol_Pb_workflow.ipynb`  
**Pristine Backup Directory:** `c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor\.notebooks_backup\`  
**Current Progress:** Stages 1–5 are 100% COMPLETE, AUDITED, AND VERIFIED. (Stage 6 Streamlit implementation is pending).  
**Test Suite Status:** 61 tests passing across 5 test modules (100% pass rate, 0 failures, 0 errors, execution time ~0.66s).

---

## 1. EXECUTIVE SUMMARY & HANDOFF NOTICE

### 1.1 Purpose of this Archive
This document preserves the complete technical, scientific, computational, and architectural knowledge accumulated across five verified development stages of the Adsorption Dosage-Removal Predictor project. It is authored specifically to enable any incoming coding assistant or engineer to continue development from **Stage 6 (Streamlit Interface Implementation)** without requiring the user to re-explain previous discussions, prompt histories, mathematical models, debugging discoveries, or architectural decisions.

### 1.2 Core Mandates & Inviolable Rules
1. **Zero Modifications to Reference Notebooks:** The two Jupyter notebooks located in the project root (`c28_complete_verified_workflow_six_point.ipynb` and `Silversol_Pb_workflow.ipynb`) are the **sole authoritative scientific references**. Under no circumstances may either file be edited, overwritten, relocated, or deleted. Byte-level equality with `.notebooks_backup/` must be maintained at all times.
2. **Two Separate Calculation Engines:** The two pollutant-adsorbent pairs operate on fundamentally different scientific paradigms and **must never be forced into a single unified mathematical workflow**:
   - **C28 Methylene Blue:** *Isotherm-Driven Engine* — fits equilibrium $(C_e, q_e)$ data via nonlinear regression, then solves the batch mass-balance equation $C_0 = C_e + D \cdot q_e(C_e)$ using Brent's method root-finding.
   - **Silversol Pb(II):** *Dose-Response Algebraic Engine* — fits empirical 2D concentration-aware removal curves directly to $(D, C_0, R\%)$ data, then derives equilibrium $C_e$ and $q_e$ algebraically.
3. **No Unapproved Approximations:** No mathematical formula, numerical solver tolerance, or fitting bound may be altered or "optimized" without explicit justification and user approval.
4. **Preset-Only Initial Version:** Arbitrary CSV/Excel upload from users is explicitly excluded from the initial release. The app focuses strictly on the two benchmark systems (C28 and Silversol). However, the software architecture utilizes an extensible registry pattern (`BaseAdsorptionSystem`) so new systems can be plugged in seamlessly in future versions.
5. **Interactive Plotting with Plotly:** The Streamlit application will use Plotly for interactive visualization (zoom, pan, hover tooltips, curve exploration). Original Matplotlib notebook plots remain intact as historical references.
6. **Pre-computed Benchmark Parameters by Default:** The application serves verified, full-precision pre-computed benchmark parameters by default for instant UI responsiveness. An optional, non-destructive re-fitting feature allows users to re-run SciPy nonlinear curve fitting on demand and view comparison audit tables.

---

## 2. COMPLETE DEVELOPMENT HISTORY (STAGES 1 TO 5)

The project follows a rigorous 9-stage implementation plan designed to eliminate risk of scientific drift during refactoring:

### Stage 1: Extraction of Notebook Calculations into Pure Python Modules (COMPLETED & APPROVED)
- **Objective:** Extract pure mathematical isotherm equations, numerical solvers, and regression metrics from both notebooks into clean, decoupled Python modules without presentation or notebook state dependencies.
- **Created Modules:**
  - `models/__init__.py`: Package root exporting core isotherm functions, solvers, and metric calculators.
  - `models/isotherms.py`: Implements `langmuir`, `freundlich`, `sips`, `saturation`, and `shared_saturation`.
  - `models/solvers.py`: Implements `solve_batch_mass_balance_brent`, `solve_dose_response_mass_balance`, and `solve_isotherm_grid`.
  - `models/metrics.py`: Implements `calculate_regression_metrics` ($R^2$, RMSE, MAE, MAPE, SSE, TSS, residuals).

### Stage 2: Preservation of Pair-Specific Datasets, Parameters, and Engines (COMPLETED & APPROVED)
- **Objective:** Encapsulate pair-specific datasets, constants, and computational sequences into independent, immutable object-oriented structures without cross-contamination.
- **Created Modules:**
  - `data/__init__.py`: Data package root.
  - `data/c28_data.py`: Encapsulates C28 Methylene Blue 6-point isotherm data in immutable `MappingProxyType` and provides `get_c28_experimental_dataframe()`.
  - `data/silversol_data.py`: Encapsulates Silversol Pb(II) experimental data (removal %, digitized $C_e/q_e$, midpoints) in `MappingProxyType` and provides `get_silversol_experimental_dataframe()`.
  - `models/base.py`: Defines the `BaseAdsorptionSystem` abstract base class establishing required interfaces (`system_id`, `display_name`, `get_experimental_data`, `get_benchmark_parameters`, `refit_models`, `predict_point`, `predict_batch`, `validate_inputs`).
  - `models/c28_system.py`: Implements `C28MethyleneBlueSystem` using the isotherm-driven engine with Brent's root finder.
  - `models/silversol_system.py`: Implements `SilversolPbSystem` using the dose-response algebraic engine.
  - `models/registry.py`: Dynamic registry providing `register_system`, `get_system`, and `get_all_systems`.

### Stage 3: Independent Unit Testing of Mathematical Functions (COMPLETED & APPROVED)
- **Objective:** Establish mathematical correctness of extracted functions independently of the application and notebooks through analytical proofs, hand calculations, asymptotic limits, and boundary conditions.
- **Created Test Files (49 unit tests, 100% pass):**
  - `tests/test_isotherms.py` (21 tests): Half-saturation analytical proofs, asymptotic monolayer limits, unit-concentration identities, zero-concentration behavior.
  - `tests/test_solvers.py` (15 tests): Analytical solution of linear isotherm batch mass balance, mass conservation invariants ($|C_0 - (C_e + D \cdot q_e)| < 10^{-12}$), boundary condition behavior ($D=0$, $R=0\%$, $R=100\%$).
  - `tests/test_metrics.py` (13 tests): Perfect fit identity ($R^2=1$, error=0), mean baseline identity ($R^2=0$, $SSE=TSS$), synthetic hand-calculated dataset benchmarks, zero-observation MAPE protection.

### Stage 4: Notebook Output Parity Verification & Audit (COMPLETED & AUDITED)
- **Objective:** Verify that extracted modules reproduce the exact scientific outputs of the original notebooks.
- **Created Files:**
  - `tests/test_c28_parity.py`: Verifies C28 Cells 1, 7, 11, and 15 (first 9 rows and mass conservation across all 900 cases).
  - `tests/test_silversol_parity.py`: Verifies Silversol Cells 4&5, 7, 12, 14, and 18.
  - `scratch/generate_comparison_tables.py`: Diagnostic script generating full-precision delta tables.
  - Artifact `stage4_phase_a_audit_report.md`: Independent read-only audit confirming that reference values in tests originate from actual notebook cell JSON outputs. Identified 3 coverage gaps for Stage 5.

### Stage 5: Discrepancy Investigation, Correction & Integration Readiness (COMPLETED & APPROVED)
- **Objective:** Perform root-cause analysis on all discrepancies, correct genuine implementation issues, expand parity testing to full domain, and assess readiness for Streamlit integration.
- **Key Accomplishments:**
  - Established complete Discrepancy Inventory (DISC-01 to DISC-07).
  - Resolved DISC-02: Corrected Silversol CV benchmark metric values in `models/silversol_system.py` from intermediate values to exact unrounded execution floats of Cell 18, achieving bit-exact match ($\Delta = 0.00 \times 10^0$).
  - Resolved DISC-03: Added `test_cell15_entire_900_cases_exact_numerical_parity` to `tests/test_c28_parity.py`, confirming bit-for-bit parity ($\Delta = 0.00 \times 10^0$) across all 900 cases of the batch grid.
  - Resolved DISC-04: Added `test_cell21_csv_export_parity` to verify pandas CSV serialization fidelity.
  - Total test suite expanded to 61 tests (100% pass, 0 failures, 0 errors).
  - Artifact `stage5_investigation_and_readiness_report.md`: Formally verified that the computational and data layers are 100% ready for Stage 6.

---

## 3. IMPORTANT PREVIOUS DECISIONS, INSTRUCTIONS & PROMPTS

### 3.1 Architectural Decisions
1. **Decision on Preset-Only Mode:** The user decided that the application must focus exclusively on the two verified benchmark systems (C28 and Silversol). Arbitrary CSV/Excel user uploads are deferred to future versions to avoid opening the app to unverified experimental protocols.
2. **Decision on Plotly:** Plotly was selected for all application visualizations to provide zooming, panning, and rich hover tooltips. The original Matplotlib plotting in the notebooks is preserved untouched.
3. **Decision on Default vs Refitted Parameters:** Pre-computed benchmark parameters are served as immutable defaults. Non-destructive re-fitting is available as an optional user action that displays a side-by-side comparison table without overwriting benchmark constants.
4. **Decision on Notebook Placement:** Original notebooks stay in the project root directory. They are not moved into a `notebooks/` subfolder because external paths, references, and user workflows rely on their current root locations.
5. **Decision on `Silversol_Pb.xlsx`:** The user questioned whether `Silversol_Pb.xlsx` needed recreation. The investigation proved that `Silversol_Pb.xlsx` was an intermediate scratch file; the notebook itself defines its experimental data directly within Python dictionaries/DataFrames in Cells 4 & 5. Recreating the Excel file was discarded as unnecessary and potentially error-introducing.

### 3.2 Operational Constraints
- **Powershell Syntax:** Commands executed in the sandbox run in PowerShell. Multiple commands must be separated by `;` (semicolon), NOT `&&`.
- **OneDrive Sync Lock:** The project directory is in OneDrive (`c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor`). Git branch creation or ref locking can intermittently fail with permission errors if OneDrive is syncing `.git/`. All local backups are maintained in `.notebooks_backup/`.
- **Sandbox Rules:** Tests, file processing, and builds run in standard sandboxed mode (`BypassSandbox: false`). Package installation (`pip install`) runs with bypass sandbox. Local servers (like Streamlit) running inside the sandbox are only reachable from the command session that started them; to allow browser access, Streamlit must run with `BypassSandbox: true`.

---

## 4. SCIENTIFIC FOUNDATION & DETAILED SYSTEM WORKFLOWS

### 4.1 System 1: C28 Activated Carbon — Methylene Blue (Isotherm-Driven)
- **Authoritative Notebook:** `c28_complete_verified_workflow_six_point.ipynb`
- **Adsorbate:** Methylene Blue (cationic thiazine dye, $\text{C}_{16}\text{H}_{18}\text{ClN}_3\text{S}$)
- **Adsorbent:** C28 commercial activated carbon
- **Raw Experimental Data (Cell 1):**
  Six equilibrium concentration points $C_e$ (mg/L) and corresponding solid-phase capacities $q_e$ (mg/g):
  - Point 0: $C_e = 1.0$ mg/L, $q_e = 19.9$ mg/g
  - Point 1: $C_e = 2.0$ mg/L, $q_e = 56.0$ mg/g
  - Point 2: $C_e = 16.6$ mg/L, $q_e = 82.0$ mg/g
  - Point 3: $C_e = 90.5$ mg/L, $q_e = 112.6$ mg/g
  - Point 4: $C_e = 169.9$ mg/L, $q_e = 140.2$ mg/g
  - Point 5: $C_e = 308.5$ mg/L, $q_e = 146.1$ mg/g
- **Scientific Methodology:**
  1. Fit three classic isotherm models (Langmuir, Freundlich, Sips) to $(C_e, q_e)$ using non-linear least squares (`scipy.optimize.curve_fit`).
  2. Compute goodness-of-fit metrics ($R^2$, RMSE, SSE). Sips provides the best fit ($R^2 = 0.963$, $RMSE = 8.70$ mg/g), followed by Freundlich ($R^2 = 0.951$) and Langmuir ($R^2 = 0.897$).
  3. Predict removal performance for arbitrary user inputs $(C_0, D)$ by solving the batch adsorption conservation of mass equation:
     $$C_0 = C_e + D \cdot q_e(C_e)$$
     Since $q_e(C_e)$ is a non-linear isotherm function, this cannot be solved analytically. It is solved numerically using Brent's method (`scipy.optimize.brentq`) over the bounded bracket $[0, C_0]$ with convergence tolerances `xtol=1e-12, rtol=1e-12`.
  4. Once equilibrium $C_e$ is found, equilibrium capacity is evaluated directly: $q_e = \text{isotherm}(C_e)$, and removal percentage is calculated:
     $$\text{Removal } (\%) = 100 \times \left(1 - \frac{C_e}{C_0}\right)$$

### 4.2 System 2: Nano-Silversol-Coated Carbon — Lead Pb(II) (Dose-Response Algebraic)
- **Authoritative Notebook:** `Silversol_Pb_workflow.ipynb`
- **Adsorbate:** Lead $\text{Pb}^{2+}$ heavy metal
- **Adsorbent:** Activated carbon coated with colloidal nano-silversol
- **Source Study:** Kumar et al. (2010), *Journal of Hazardous Materials*
- **Raw Experimental Observations (Cell 4 & 5):**
  Six experimental conditions tested across 3 initial concentrations ($C_0 = 100, 300, 500$ mg/L) and 2 dosages ($D = 5, 35$ g/L):
  - Row 0: $C_0 = 100$ mg/L, $D = 5$ g/L $\rightarrow$ Observed Removal $= 68.4\%$
  - Row 1: $C_0 = 100$ mg/L, $D = 35$ g/L $\rightarrow$ Observed Removal $= 92.4\%$
  - Row 2: $C_0 = 300$ mg/L, $D = 5$ g/L $\rightarrow$ Observed Removal $= 65.8\%$
  - Row 3: $C_0 = 300$ mg/L, $D = 35$ g/L $\rightarrow$ Observed Removal $= 91.1\%$
  - Row 4: $C_0 = 500$ mg/L, $D = 5$ g/L $\rightarrow$ Observed Removal $= 63.1\%$
  - Row 5: $C_0 = 500$ mg/L, $D = 35$ g/L $\rightarrow$ Observed Removal $= 89.6\%$

### 4.3 The Kumar et al. (2010) Mass-Balance Discrepancy (CRITICAL SCIENTIFIC FACT)
- **The Finding:** Kumar et al. (2010) reported digitized $C_e$ and $q_e$ values alongside experimental removal percentages. In Cell 7 of `Silversol_Pb_workflow.ipynb`, a strict mass-balance validation check was performed:
  - If $C_0 = 100$ mg/L, $D = 5$ g/L, and Removal $= 68.4\%$, mass balance strictly requires:
    $$C_{e,\text{derived}} = 100 \times (1 - 0.684) = 31.6\text{ mg/L}$$
    $$q_{e,\text{derived}} = \frac{100 \times 68.4}{100 \times 5} = 13.68\text{ mg/g}$$
  - However, the digitized values reported in the paper tables were $C_e = 10.2$ mg/L and $q_e = 2.75$ mg/g.
  - Computing removal from the digitized $C_e$ yields: $100 \times (100 - 10.2)/100 = 89.8\%$, a discrepancy of $+21.4$ percentage points!
  - At $C_0 = 500$ mg/L, $D = 5$ g/L, the $q_e$ discrepancy reaches $-65.4$ mg/g!
- **Scientific Impact & Decision:**
  The author of `Silversol_Pb_workflow.ipynb` proved that the digitized $C_e$ and $q_e$ numbers published in the 2010 paper are corrupted by typographical or extraction errors. **Fitting an isotherm model (Langmuir/Freundlich) to the paper's $C_e/q_e$ data is scientifically invalid.**
  Instead, the notebook models the **experimental removal percentage directly** as a 2D empirical dose-response saturation function:
  $$R(D, C_0) = \left(a - b \frac{C_0 - 100}{400}\right) \left(1 - e^{-k D}\right)$$
  Equilibrium $C_e$ and $q_e$ are then derived algebraically from the predicted removal:
  $$C_e = C_0 \left(1 - \frac{R}{100}\right), \quad q_e = \frac{C_0 \cdot R}{100 \cdot D}$$
  This preserves exact mass balance ($C_0 = C_e + D \cdot q_e$) by definition!

---

## 5. MATHEMATICAL EQUATIONS, DEFINITIONS & TOLERANCES

### 5.1 Isotherm Equations (`models/isotherms.py`)

#### Langmuir Isotherm
$$q_e = \frac{Q_{max} \cdot K_L \cdot C_e}{1 + K_L \cdot C_e}$$
- $C_e$: Equilibrium liquid concentration [mg/L], $C_e \ge 0$
- $Q_{max}$: Theoretical maximum monolayer adsorption capacity [mg/g]
- $K_L$: Langmuir equilibrium adsorption constant related to affinity [L/mg]

#### Freundlich Isotherm
$$q_e = K_F \cdot C_e^{1 / n_F}$$
- $K_F$: Freundlich capacity factor $[(\text{mg/g})(\text{L/mg})^{1/n_F}]$
- $n_F$: Heterogeneity factor (dimensionless). $n_F > 1$ represents favorable adsorption.

#### Sips Isotherm (Langmuir-Freundlich Hybrid)
$$q_e = \frac{Q_s \cdot (K_s \cdot C_e)^{n_s}}{1 + (K_s \cdot C_e)^{n_s}}$$
- **CRITICAL IMPLEMENTATION DETAIL:** In notebook Cell 3, the affinity constant $K_s$ is **inside the power term**: `term = (ks * ce)**ns`.
- $Q_s$: Sips maximum monolayer saturation capacity [mg/g]
- $K_s$: Sips equilibrium affinity constant [L/mg]
- $n_s$: Sips heterogeneity exponent (dimensionless). When $n_s = 1$, the Sips equation reduces identically to the Langmuir model.

#### 1D Saturation Model (Silversol Separate Baselines)
$$R(D) = R_{max} \left(1 - e^{-k D}\right)$$
- $D$: Adsorbent dosage [g/L], $D \ge 0$
- $R_{max}$: Maximum asymptotic removal percentage [%]
- $k$: Dose-response rate constant [L/g]

#### 2D Concentration-Aware Shared Saturation Model (Silversol Shared Model)
$$R(D, C_0) = \left(a - b \frac{C_0 - 100}{400}\right) \left(1 - e^{-k D}\right)$$
- $a$: Maximum removal asymptote at base concentration $C_0 = 100$ mg/L [%]
- $b$: Drop in asymptotic removal capacity as $C_0$ increases from 100 to 500 mg/L [%]
- $k$: Shared dose-response rate constant across all concentrations [L/g]
- Validated Domain: $D \in [5, 35]$ g/L, $C_0 \in [100, 500]$ mg/L.

### 5.2 Solver Equations (`models/solvers.py`)

#### Brent Root-Finding for Isotherm-Driven Mass Balance
Solves for $C_e \in [0, C_0]$:
$$f(C_e) = C_e + D \cdot q_e(C_e) - C_0 = 0$$
- Bracket validation: $f(0) = -C_0 < 0$ and $f(C_0) = D \cdot q_e(C_0) \ge 0$. Sign change is mathematically guaranteed for non-negative $D$ and $q_e$.
- Solver: `scipy.optimize.brentq(f, 0.0, float(c0), xtol=1e-12, rtol=1e-12)`
- Conservation residual: $|C_0 - (C_e + D \cdot q_e)| < 10^{-14}$ mg/L.

#### Algebraic Mass-Balance Solver
Given predicted removal percentage $R$ [%]:
$$C_e = C_0 \left(1 - \frac{R}{100}\right)$$
$$q_e = \frac{C_0 \cdot R}{100 \cdot D}$$

### 5.3 Regression & Statistical Metrics (`models/metrics.py`)
- Residuals: $e_i = y_i - \hat{y}_i$
- Sum of Squared Errors: $SSE = \sum_{i=1}^N (y_i - \hat{y}_i)^2$
- Total Sum of Squares: $TSS = \sum_{i=1}^N (y_i - \bar{y})^2$
- Coefficient of Determination: $R^2 = 1 - \frac{SSE}{TSS}$
- Root Mean Squared Error: $RMSE = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$
- Mean Absolute Error: $MAE = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$
- Mean Absolute Percentage Error: $MAPE = \frac{100}{N} \sum_{i=1}^N \left|\frac{y_i - \hat{y}_i}{y_i}\right|$ (protected against $y_i = 0$ by returning `np.nan`).

---

## 6. EXACT NUMERICAL BENCHMARK VALUES (FULL PRECISION)

These values are stored as immutable constants in `models/c28_system.py` and `models/silversol_system.py`.

### 6.1 C28 Methylene Blue Benchmark Data

#### Nonlinear Regression Parameters (Cell 7)
- **Langmuir:**
  - $Q_{max} = 134.824410473177$ mg/g
  - $K_L = 0.18083104411772052$ L/mg
  - $R^2 = 0.8970757805128456$
  - $RMSE = 14.504949514838612$ mg/g
  - $SSE = 1262.361390499256$ (mg/g)²
- **Freundlich:**
  - $K_F = 38.63691775884664$
  - $n_F = 4.1640489839544035$
  - $R^2 = 0.9507653761747806$
  - $RMSE = 10.032159800701168$ mg/g
  - $SSE = 603.8654619472382$ (mg/g)²
- **Sips:**
  - $Q_s = 216.10042858034825$ mg/g
  - $K_s = 0.01861015276189635$ L/mg
  - $n_s = 0.42899512046258587$
  - $R^2 = 0.9629780006764504$
  - $RMSE = 8.69931618776602$ mg/g
  - $SSE = 454.0686138616194$ (mg/g)²

#### Point Predictions & Residuals across All 6 Experimental Points (Cell 11)
| Point | $C_e$ (mg/L) | $q_e$ (mg/g) | Langmuir Pred | Langmuir Resid | Freundlich Pred | Freundlich Resid | Sips Pred | Sips Resid |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.0 | 19.9 | 20.646848 | -0.746848 | 38.636918 | -18.736918 | 33.122937 | -13.222937 |
| 1 | 2.0 | 56.0 | 35.809823 | 20.190177 | 45.634688 | 10.365312 | 42.345612 | 13.654388 |
| 2 | 16.6 | 82.0 | 101.133429 | -19.133429 | 75.859940 | 6.140060 | 81.387868 | 0.612132 |
| 3 | 90.5 | 112.6 | 127.060357 | -14.460357 | 113.996978 | -1.396978 | 120.082066 | -7.482066 |
| 4 | 169.9 | 140.2 | 130.574384 | 9.625616 | 132.612774 | 7.587226 | 134.200808 | 5.999192 |
| 5 | 308.5 | 146.1 | 132.450172 | 13.649828 | 153.037998 | -6.937998 | 146.758732 | -0.658732 |

#### Batch Grid Specification (Cell 15)
- Grid: 100 evenly spaced $C_0$ values from 30.0 to 600.0 mg/L (`np.linspace(30.0, 600.0, 100)`).
- Dosages: $D \in [0.5, 1.0, 2.0]$ g/L.
- Total cases: $100 \times 3 \times 3 = 900$ rows.
- Top 3 cases (Case 0–2, $D=0.5, C_0=30.0$):
  - Langmuir: $C_e = 3.567046$ mg/L, $q_e = 52.865908$ mg/g, Removal $= 88.109847\%$
  - Freundlich: $C_e = 3.644964$ mg/L, $q_e = 52.710071$ mg/g, Removal $= 87.850119\%$
  - Sips: $C_e = 3.783467$ mg/L, $q_e = 52.433065$ mg/g, Removal $= 87.388442\%$
- Bottom case (Case 899, Sips, $D=2.0, C_0=600.0$):
  - Sips: $C_e = 306.716855$ mg/L, $q_e = 146.641572$ mg/g, Removal $= 48.880524\%$

---

### 6.2 Silversol Pb(II) Benchmark Data

#### Shared Concentration-Aware Model Parameters & Metrics (Cell 12 & 18)
- $a = 93.21042139380761\%$
- $b = 4.355997407009881\%$
- $k = 0.2564890685285085$ L/g
- $R^2 = 0.9963760432314541$ (Notebook display: `0.9964`)
- $RMSE = 0.7676060136262453\%$ (Notebook display: `0.7676`)
- $MAE = 0.6338104523097126\%$ (Notebook display: `0.6338`)
- $MAPE = 0.8505164741355095\%$ (Notebook display: `0.8505%`)

#### Separate Baselines Parameters (Cell 12)
- $C_0 = 100$ mg/L: $R_{max} = 92.40738$, $k = 0.26957$
- $C_0 = 300$ mg/L: $R_{max} = 91.11164$, $k = 0.25616$
- $C_0 = 500$ mg/L: $R_{max} = 89.61780$, $k = 0.24355$
- Fit metrics: $R^2 = 1.0000$, $RMSE = 0.0000$, $MAE = 0.0000$, $MAPE = 0.0000\%$ (zero residual degrees of freedom).

#### Leave-One-Dose-Level-Out Cross-Validation (Cell 18)
- Fixed rate parameter: $k = 0.2564890685285085$
- $R^2 = 0.9839512694328122$ (Notebook display: `0.9840`)
- $RMSE = 1.6153854321666314\%$ (Notebook display: `1.6154`)
- $MAE = 1.3199411269425891\%$ (Notebook display: `1.3199`)
- $MAPE = 1.6838517051676560\%$ (Notebook display: `1.6839%`)
- Held-out CV predictions: $[66.805, 94.664, 65.793, 90.997, 64.781, 87.331]\%$

#### Predictions across All 6 Experimental Points (Cell 14)
| Row | $C_0$ (mg/L) | $D$ (g/L) | Exp Rem (%) | Pred Rem (%) | Pred $C_e$ (mg/L) | Pred $q_e$ (mg/g) | Residual (pp) |
|---|---|---|---|---|---|---|---|
| 0 | 100 | 5 | 68.4 | 67.358 | 32.642 | 13.472 | +1.042 |
| 1 | 100 | 35 | 92.4 | 93.199 | 6.801 | 2.663 | -0.799 |
| 2 | 300 | 5 | 65.8 | 65.784 | 102.649 | 39.470 | +0.016 |
| 3 | 300 | 35 | 91.1 | 91.021 | 26.937 | 7.802 | +0.079 |
| 4 | 500 | 5 | 63.1 | 64.210 | 178.950 | 64.210 | -1.110 |
| 5 | 500 | 35 | 89.6 | 88.843 | 55.784 | 12.692 | +0.757 |

---

## 7. CODEBASE ARCHITECTURE & MODULE SPECIFICATION

The repository layout conforms strictly to the approved architectural design:

```
dosage-removal-predictor/
├── c28_complete_verified_workflow_six_point.ipynb   # Reference 1 (NEVER MODIFY)
├── Silversol_Pb_workflow.ipynb                      # Reference 2 (NEVER MODIFY)
├── .notebooks_backup/                               # Pristine backup copies
│   ├── c28_complete_verified_workflow_six_point.ipynb
│   └── Silversol_Pb_workflow.ipynb
├── data/                                            # Pair-specific immutable datasets
│   ├── __init__.py
│   ├── c28_data.py
│   └── silversol_data.py
├── models/                                          # Core mathematical and system models
│   ├── __init__.py
│   ├── base.py
│   ├── isotherms.py
│   ├── solvers.py
│   ├── metrics.py
│   ├── c28_system.py
│   ├── silversol_system.py
│   └── registry.py
├── tests/                                           # Independent unit and parity test suites
│   ├── __init__.py
│   ├── test_isotherms.py
│   ├── test_solvers.py
│   ├── test_metrics.py
│   ├── test_c28_parity.py
│   └── test_silversol_parity.py
├── scratch/                                         # Non-production diagnostic utilities
│   ├── generate_comparison_tables.py
│   ├── inspect_all_cells.py
│   ├── inspect_notebooks.py
│   └── verify_stage2.py
└── handoff/                                         # Handoff documentation
    └── PROJECT_KNOWLEDGE_ARCHIVE.md                # THIS DOCUMENT
```

### 7.1 Detailed Module Roles

- `models/base.py`: Declares `BaseAdsorptionSystem(ABC)`. Enforces that every system must implement:
  - `system_id -> str`
  - `display_name -> str`
  - `pollutant_name -> str`
  - `adsorbent_name -> str`
  - `calculation_engine -> str`
  - `get_experimental_data() -> pd.DataFrame`
  - `get_benchmark_parameters() -> Dict[str, Any]`
  - `refit_models() -> Dict[str, Any]`
  - `predict_point(c0, dosage, **kwargs) -> Dict[str, float]`
  - `predict_batch(c0_values, dosages, **kwargs) -> pd.DataFrame`
  - `validate_inputs(c0, dosage) -> Dict[str, Any]` (returns `{'is_valid': bool, 'warnings': list, 'errors': list}`)
- `models/registry.py`: Dynamic registry dictionary `_SYSTEM_REGISTRY` mapping string IDs (`c28_mb`, `silversol_pb`) to system instances. Automatically pre-registers both systems on import.
- `models/c28_system.py`: Encapsulates C28 Methylene Blue logic. Supports model switching between Langmuir, Freundlich, and Sips (default is Sips).
- `models/silversol_system.py`: Encapsulates Silversol Pb(II) logic. Enforces validated domain $[5, 35]$ g/L and $[100, 500]$ mg/L with non-blocking user warnings.
- `data/c28_data.py` & `data/silversol_data.py`: Raw values wrapped in Python's `types.MappingProxyType` to prevent accidental in-memory mutation.

---

## 8. DEBUGGING EXPERIENCES, ERRORS ENCOUNTERED & RESOLUTIONS

| Issue Encountered | Root Cause | Resolution Implemented |
|---|---|---|
| **Git ref locking failure on branch creation** | OneDrive sync locks `.git/` files on Windows. | Worked on `main` branch; created manual pristine backup in `.notebooks_backup/` and verified byte identity with `filecmp.cmp`. |
| **Sips parity test tolerance failure** | Rounded display parameters in notebook (`Qs=216.100429, Ks=0.018610, ns=0.428995`) vs full double precision internal floats. | Extracted full double precision parameters into `_BENCHMARK_PARAMETERS`; verified `round(pred, 6)` parity. |
| **Sips affinity constant formula divergence** | Inverted formula variant $q_e = \frac{Q_s K_s C_e^{n_s}}{1 + K_s C_e^{n_s}}$ vs notebook's $(K_s C_e)^{n_s}$. | Notebook Cell 3 explicitly uses `term = (ks * ce)**ns`. Aligned formula in `models/isotherms.py` to match notebook. |
| **Silversol separate fits `OptimizeWarning`** | 2 observations fit to 2 parameters ($N=2, P=2$) yields 0 residual degrees of freedom. | Warning is statistically expected and matches notebook execution exactly; documented and preserved. |
| **Silversol CV RMSE/MAPE $3.28 \times 10^{-5}$ delta** | Intermediate run constants captured in Stage 2 benchmark dictionary rather than exact execution floats. | Updated `models/silversol_system.py` benchmark dictionary with exact execution floats from Cell 18; delta reduced to $0.00 \times 10^0$. |
| **1D Saturation asymptotic test failure** | At $D=10^6$, $\exp(-200000) = 0.0$ in IEEE-754, so $R = R_{max}$ exactly; `assertLess` failed. | Checked `assertLess` at $D=40.0$ and `assertLessEqual` at $D=10^6$. |
| **C28 891/900 batch rows untested by value** | Notebook HTML output truncated batch DataFrame at 9 rows; CSV missing from repo. | Added `test_cell15_entire_900_cases_exact_numerical_parity` executing Cell 15 solver; verified $0.00 \times 10^0$ delta across all 900 cases. |

---

## 9. STAGE 5 OUTPUT FILES & THEIR SIGNIFICANCE

Stage 5 modified or created four specific files, each serving a critical role:

1. **`models/silversol_system.py` (Modified):**
   - Corrected lines 49–55 (`_BENCHMARK_PARAMETERS['CV (Leave-one-dose-out)']`).
   - Replaced intermediate CV metric values with exact unrounded execution floats from Cell 18 (`R²: 0.9839512694328122`, `RMSE: 1.6153854321666314`, `MAE: 1.3199411269425891`, `MAPE: 1.6838517051676560%`).
   - **Significance:** Achieved bit-exact parity ($\Delta = 0.00 \times 10^0$) between default benchmark constants and the output of `refit_models()`.
2. **`tests/test_c28_parity.py` (Modified):**
   - Added `test_cell15_entire_900_cases_exact_numerical_parity`: computes the full 900-case grid using Cell 15 solver logic and verifies `np.testing.assert_allclose` with `atol=1e-11` against `predict_batch()`.
   - Added `test_cell21_csv_export_parity`: verifies that pandas CSV export reproduces exact column schemas and values without corruption.
   - **Significance:** Upgraded C28 verification from partial 9-row sample to 100% full-domain value parity.
3. **`scratch/generate_comparison_tables.py` (Modified):**
   - Aligned diagnostic reference values with full-precision Cell 18 execution floats.
   - **Significance:** Diagnostic tool now reports `VERIFIED MATCH` across 100% of parameters and metrics for both systems.
4. **`stage5_investigation_and_readiness_report.md` (Created in Brain Artifacts):**
   - Location: `C:\Users\psudh\.gemini\antigravity\brain\dda985fb-fea7-4fb0-ad32-afa8902628c7\stage5_investigation_and_readiness_report.md`.
   - Comprehensive 11-section publication-grade report detailing the discrepancy inventory, root-cause analyses, regression checks, and readiness assessment across 6 dimensions.
   - **Significance:** Formal scientific proof that the mathematical engine is frozen, verified, and ready for UI integration.

---

## 10. REMAINING LIMITATIONS & KNOWN BOUNDARIES

1. **Empirical Domain Boundaries:**
   - C28 recommended domain: $C_0 \in [30, 600]$ mg/L, $D \in [0.1, 5.0]$ g/L.
   - Silversol validated domain: $C_0 \in [100, 500]$ mg/L, $D \in [5, 35]$ g/L. The Silversol shared saturation equation is empirical; extrapolation beyond these ranges must trigger visible warning callouts in the UI.
2. **Missing Workspace CSV:**
   - Notebook Cell 21 exported `c28_mass_balance_predictions.csv`, which was never committed to git. In Stage 5, we verified that `system.predict_batch().to_csv()` produces the exact expected structure and values in-memory. The Streamlit app will generate this CSV dynamically on-the-fly for user download.
3. **Packages to Install:**
   - `streamlit`, `plotly`, and `pytest` are not yet installed in the current Python environment. They must be installed as the first step of Stage 6.

---

## 11. COMPLETE SPECIFICATIONS & ACTION PLAN FOR STAGE 6 (STREAMLIT IMPLEMENTATION)

When the user authorizes Stage 6, the incoming assistant must implement the following tasks:

### 11.1 Step 1: Dependencies & Environment Setup
1. Create `requirements.txt` in the project root:
   ```txt
   streamlit>=1.30.0
   plotly>=5.18.0
   numpy>=1.24.0
   pandas>=2.0.0
   scipy>=1.10.0
   pytest>=7.4.0
   openpyxl>=3.1.0
   ```
2. Install dependencies using PowerShell:
   ```powershell
   & "C:\Users\psudh\AppData\Local\Programs\Python\Python311\python.exe" -m pip install streamlit plotly pytest
   ```

### 11.2 Step 2: Streamlit Application Architecture (`app.py`)
Create `app.py` in the project root with the following structure:

1. **Page Configuration:**
   - Wide layout: `st.set_page_config(page_title="Adsorption Dosage-Removal Predictor", layout="wide")`
2. **Sidebar Controls:**
   - **System Selector:** Dropdown between:
     - `c28_mb`: "C28 Activated Carbon — Methylene Blue (Isotherm-Driven)"
     - `silversol_pb`: "Nano-Silversol Coated Carbon — Lead Pb(II) (Dose-Response)"
   - **Parameter Mode Selector:** Radio toggle between:
     - "Pre-computed Benchmark Parameters (Default)"
     - "Re-fit Models on Experimental Data"
   - **Model Selection (C28 only):** Radio toggle between "Sips (Recommended / Best Fit)", "Langmuir", "Freundlich".
   - **Input Parameter Sliders:**
     - Initial Concentration $C_0$ [mg/L]
     - Adsorbent Dosage $D$ [g/L]
     - Default slider ranges and steps dynamically configured from `system.validate_inputs()`.
3. **Main Dashboard Panels (Tabs):**
   - **Tab 1: Single-Point Prediction & Real-Time Performance**
     - Metric cards: Equilibrium Concentration $C_e$ [mg/L], Adsorption Capacity $q_e$ [mg/g], Removal Percentage $R$ [%].
     - Non-blocking alerts: If inputs fall outside recommended domain, display `st.warning("Input is outside validated experimental domain... Extrapolation risk.")`.
     - Comparison of experimental vs predicted point.
   - **Tab 2: Isotherm / Dose-Response Visualization (Plotly)**
     - For C28: Equilibrium isotherm curves ($q_e$ vs $C_e$) showing experimental data points alongside fitted Langmuir, Freundlich, and Sips curves.
     - For Silversol: Dose-response removal curves ($R\%$ vs Dosage $D$) across concentrations ($100, 300, 500$ mg/L) with experimental scatter points.
     - Interactive marker tracking current slider position $(C_0, D)$.
   - **Tab 3: Batch Simulation & Data Export**
     - Batch simulation across 100 $C_0$ values and standard dosages.
     - Interactive data preview table (`st.dataframe`).
     - One-click CSV download button (`st.download_button`) serving the exact format verified in `test_cell21_csv_export_parity`.
   - **Tab 4: Scientific Audit & Model Comparison Table**
     - Displays parameter values ($Q_{max}, K_L, K_F, n_F, Q_s, K_s, n_s$ or $a, b, k$).
     - Statistical goodness-of-fit table ($R^2$, RMSE, MAE, MAPE, SSE).
     - Full scientific explanation of the calculation engine and experimental methodology.
     - For Silversol: Educational expander detailing the Kumar et al. (2010) mass-balance discrepancy and why removal percentage was modeled directly.

### 11.3 Step 3: Streamlit Performance & Caching Rules
- Use `@st.cache_data` on `system.predict_batch(...)` and `system.refit_models()` to ensure the UI updates instantaneously when adjusting point prediction sliders.
- Do NOT cache `system.predict_point(...)` because it executes in $< 1$ ms.
- Ensure all calls to systems go strictly through `models.registry.get_system(...)`. Do NOT import pair-specific classes directly into `app.py`.

---

## 12. SUMMARY OF VERIFIED EVIDENCE & ARTIFACT LOCATIONS

1. **Stage 1–3 Tests:** `tests/test_isotherms.py`, `tests/test_solvers.py`, `tests/test_metrics.py` (49 tests, 100% pass).
2. **Stage 4 Parity Tests:** `tests/test_c28_parity.py`, `tests/test_silversol_parity.py` (12 tests, 100% pass).
3. **Stage 4 Audit Report:** `C:\Users\psudh\.gemini\antigravity\brain\dda985fb-fea7-4fb0-ad32-afa8902628c7\stage4_phase_a_audit_report.md`
4. **Stage 5 Investigation & Readiness Report:** `C:\Users\psudh\.gemini\antigravity\brain\dda985fb-fea7-4fb0-ad32-afa8902628c7\stage5_investigation_and_readiness_report.md`
5. **Full Comparison Diagnostic Script:** `scratch/generate_comparison_tables.py`
6. **Byte-Level Notebook Backup:** `.notebooks_backup/c28_complete_verified_workflow_six_point.ipynb` and `.notebooks_backup/Silversol_Pb_workflow.ipynb` (verified identical to root notebooks).

---
*Archive compiled and verified for seamless project continuity.*
