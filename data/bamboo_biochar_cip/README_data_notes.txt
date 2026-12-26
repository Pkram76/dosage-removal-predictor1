DATA EXTRACTED FROM: Wakejo YA, et al. (2022), "Adsorption of ciprofloxacin from aqueous
solution using chemically modified bamboo biochar: optimization by response surface
methodology", Adsorption Science & Technology, 2022:2699530. DOI 10.1155/2022/2699530.
Owner's extraction includes a verification_note / note column on nearly every file, flagging
places where the paper's own tables are internally inconsistent -- these are preserved below
and in pair.json, not silently fixed.

Files
-----
01_ccd_design_runs.csv - complete CCD matrix (30 runs): A=initial CIP conc (mg/L), B=adsorbent
    dose (g/L), C=pH, D=contact time (min); coded columns A_coded..D_coded; removal_actual_pct
    (measured) and removal_predicted_pct (paper's own Eq. 19 prediction, in actual %); two
    residual columns -- the paper's own reported residual, and this extraction's independent
    recompute (actual-pred) -- which disagree at 2 of 30 rows (runs 2 and 7, flagged
    "MISMATCH" in residual_match); qe/Ce derived from mass balance (qe = C0*removal%/dose).
    Design is a rotatable Central Composite Design, alpha=2: 16 factorial + 8 axial + 6 centre.
02_factor_levels_and_conditions.csv - CCD factor low/centre/high/axial levels + fixed
    conditions (temperature 25 C, shaking 200 rpm, volume 100 mL, adsorbent = MBC: FeCl3+KOH
    modified bamboo biochar pyrolyzed 700 C). NOTE: this file's own centre_0 value for factor D
    (contact time) is printed as 30.0 min, which is inconsistent with its own low/high values
    (18.75/46.25, midpoint 32.5) and with every centre-point run in file 01 (all report D=32.5
    at D_coded=0.0) -- the app uses the verified 32.5, not this file's literal 30.0 (see
    pair.json -> published_model.coding_source_note). This file's star(-alpha) value for
    factor B (0.125 g/L) is likewise inconsistent with the axial runs in file 01 (e.g. run 27,
    B=0.25 at B_coded=-2.0, consistent with low=0.5/high=1.0/centre=0.75); the app uses 0.25.
03_anova_and_model.csv - ANOVA table, the paper's coded-units reduced quadratic (Eq. 19, 9
    terms) and its actual-units equation (Eq. 20). Two issues flagged by the extraction and
    left as printed, not corrected: (1) the 10 listed ANOVA term sums-of-squares add to
    4695.98, not the table's own stated Model SS of 4671.16 (gap 24.82) -- this app's own
    independent OLS refit of Eq. 19 against file 01's 30 runs resolves which figures are
    reliable (R2=0.9904, Adj.R2=0.9861, matching the extraction's "verified_in_this_extraction"
    values, not the paper's printed 0.9876/0.982); (2) Eq. 20 (the "actual units" equation) does
    not reproduce the paper's own Predicted column at all -- not used anywhere in this app;
    only the verified coded Eq. 19 model (via the coding in pair.json) is used for prediction.
04_kinetics_isotherm_thermodynamics.csv - kinetics (PFO/PSO/intraparticle/Elovich), isotherms
    (Langmuir/Freundlich/Temkin/Dubinin-Radushkevich), thermodynamics. Reference only -- not
    used by the dosage-removal model. Several paper-internal inconsistencies flagged by the
    extraction (PFO/PSO qe_exp values appear swapped between blocks; Freundlich 1/n doesn't
    match the paper's stated n; the thermodynamics dG/dH/dS table doesn't satisfy
    dG = dH - T*dS, likely a decimal-point error) -- left as printed, not corrected.
05_screening_reusability_validation.csv - biochar screening (4 biochars; only MBC is the
    adsorbent used in the CCD), desorption-eluent screening, 5-cycle reusability, RSM
    validation (predicted optimum 96.02% vs. 3 confirmatory runs, mean 96.11%), and one-factor
    checks at CIP = 10 and 40 mg/L. Reference only.
