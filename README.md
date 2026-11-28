# Adsorption Dosage–Removal Predictor

A Streamlit app for predicting and exploring **pollutant removal (%) as a function of
adsorbent dosage** for several pollutant–adsorbent pairs, built from published batch
adsorption studies.

| # | Pair | What the app offers |
|---|---|---|
| 1 | Methylene Blue on C28 activated carbon | Isotherm-based prediction (Langmuir, Freundlich, Sips + batch mass balance) |
| 2 | Pb(II) on nano-silversol-coated activated carbon | Concentration-aware dose–response prediction (Kumar et al., 2010) |
| 3 | Crystal Violet & Naphthol Blue Black on oak cupule activated carbon | Interactive experimental data module (dosage, initial concentration, contact time, isotherm) |
| 4 | Methyl Orange on *Rumex abyssinicus* biosorbent | Quadratic surrogate fitted to the dosage, initial-concentration and contact-time studies (Abewaa et al., 2023) |

Removal % vs adsorbent dosage is the principal output for every pair; initial
concentration, contact time and isotherm data are shown as supporting analyses.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest -q`.

## Project layout

- `app.py`: Streamlit entry point
- `models/`: prediction engines (isotherm route, dose-response route, quadratic surrogate)
- `data/`: benchmark data for Pairs 1–2; one folder per CSV-based pair (`pair.json` + original CSV files)
- `ui/`: page components and Plotly figures
- `tests/`: unit and notebook-parity tests

New CSV-based pairs are added as a folder under `data/` with a `pair.json` description;
the app discovers them automatically.
