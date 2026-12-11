DATA EXTRACTED FROM: Barjasteh-Askari F., Davoudi M., Dolatabadi M., Ahmadzadeh S. (2021),
"Iron-modified activated carbon derived from agro-waste for enhanced dye removal from aqueous
solutions", Heliyon 7(6):e07191. DOI 10.1016/j.heliyon.2021.e07191; PMCID PMC8188370.
Main-text tables + Supplementary file (mmc1.docx, Table S1-S5, Fig S1-S2 captions).

Files
-----
01_ccd_experimental_design_runs.csv  - complete CCD matrix (30 runs) with measured removal %
    + derived Ce and qe. Design is CENTRAL COMPOSITE DESIGN (rotatable, alpha=2), NOT Box-Behnken.
    16 factorial + 8 axial + 6 center points. Batch volume V = 50 mL (Methods 2.5).
    Ce and qe are computed by the extractor from removal %, C0 and dose (Eq. 2-3), NOT reported per run.
02_rsm_quadratic_model.csv - Eq. 4 coded coefficients + reported fit statistics.
    Reduced model: no X1^2 term; interactions only X1X3, X1X4, X2X3 (X1X2, X2X4, X3X4 dropped).
    Verified by extractor: re-computing Eq. 4 on the 30 Table S1 runs gives R2 = 0.968
    (paper reports 0.9690), so the equation and the run table are mutually consistent.
03_kinetic_isotherm_parameters.csv - Table 3 (kinetics) + Table 4 (isotherms).
    Kinetic conditions: C0=100.00 mg/L, dose 0.25 g/L, pH 4.50, t = 0-40 min (Figure S1).
    Isotherm conditions: C0 = 30-150 mg/L, dose 0.25 g/L, pH 4.50, t_eq = 40 min (Figure S2).
    Raw qe-Ce time/concentration series are shown only in Figures S1-S2, not tabulated.
04_thermodynamic_parameters.csv - Table 5 (per-temperature KL, dG0) + derived dH0, dS0
    (Table S5: ln KL vs 1/T regression slope 5034.8, intercept -0.4023, R2 0.9548; KL at 278 K excluded).
05_adsorbent_characterization.csv - Table 2 (BET/t-plot) + EDX composition + synthesis conditions.
