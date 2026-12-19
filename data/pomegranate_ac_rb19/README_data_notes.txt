DATA EXTRACTED FROM: Radaei E, Alavi Moghaddam MR, Arami M. (2014), "Removal of reactive blue 19
from aqueous solution by pomegranate residual-based activated carbon: optimization by response
surface methodology", Journal of Environmental Health Science & Engineering 12(1):65.
DOI 10.1186/2052-336X-12-65; PMCID PMC4392526.
Pollutant: Reactive Blue 19 (RB19). Adsorbent: pomegranate-residual activated carbon.

Files
-----
01_rsm_design_matrix_31runs.csv - complete Central Composite Design (CCD) matrix, 31 runs
    (16 factorial + 8 axial + 7 centre points, rotatable, alpha = 2), with measured removal %,
    the paper's own published-model prediction and residual, derived qe, and a secondary
    "pred_from_published_eq4" check column (differs from the main model at the factorial
    points -- kept as the owner's own reference, not used by the app; same role as Pair 6's
    now-superseded OLS/coded-reading check columns).
02_regression_coefficients_coded.csv - full 15-term coded-unit quadratic model: constant,
    4 linear terms, 4 quadratic terms, all 6 two-factor interactions, with SE, T, P and
    significance at 0.05. Three terms (x3^2, x4^2, and most interactions) are reported as
    not significant, but the paper's own equation keeps all 15 terms -- evaluated here
    exactly as given, nothing dropped or refitted (same principle as Pair 6).
03_anova.csv - ANOVA for the quadratic model: Regression/Linear/Square/Interaction breakdown,
    Residual error (DF=16, Adj MS=2.86), Lack-of-fit vs. Pure error, Total.
04_variables_levels_and_properties.csv - coded factor levels (-alpha/-1/0/+1/+alpha) for
    pH, adsorbent dose, initial dye concentration and contact time; RB19 molecular formula/
    lambda_max/MW; adsorbent BET surface area and BJH pore volume/diameter; and the stated
    experimental conditions (activation agent, carbonization, agitation speed).
05_optimum_and_validation.csv - the paper's numerically optimised conditions (pH 11, dose
    1.025 g/L, C0 100 mg/L, time 6.8 min), model-predicted vs. experimental removal % at
    that point, three confirmatory runs, and the overall R2/Adjusted R2.

Independent verification (Claude, this session)
-------------------------------------------------
Refit the same full 15-term quadratic by OLS, in coded units, on the owner's own 31-run
table: every coefficient matched the paper's value to within +/-0.002 (the paper's own
4-decimal rounding); R2 = 0.99168 matched both the paper's reported 0.9917 and the ANOVA
table's own Regression-SS / Total-SS = 0.99168; the refit's predicted values matched the
file's own removal_pred_pct column to within 0.008 (rounding only); and evaluating the
equation at the reported optimum (pH 11, dose 1.025 g/L, C0 100 mg/L, time 6.8 min) gives
98.08 %, matching the paper's stated model-predicted 98.1 %. Mass balance
(qe = C0 x removal% / dose) matched the file's own qe_exp_mgg_derived column to within
0.004 mg/g. No data-quality issue found (unlike Pair 6's mislabelled intercept) -- the
coefficient set is used exactly as supplied.

Residual standard deviation for the app's 90% uncertainty band is sqrt(2.86) = 1.6912
(ANOVA Residual error Adj MS, DF=16) -- read directly off the paper's own ANOVA table,
same approach as Pair 6 (Pair 7 had no such figure available and the app had to compute
one itself).

Over the full design space (coded cube [-2,2]^4) the published equation ranges from about
19.5 % to 124.2 % -- the same harmless overshoot/undershoot pattern as Pairs 6 and 7 at
their extreme corners; the default dosage-only sweep at the design centre (pH 7, C0 300
mg/L, time 5 min) stays within [44.7, 80.9] % throughout.

