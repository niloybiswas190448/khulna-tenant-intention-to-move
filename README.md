# Dwelling, tenancy and neighbourhood: tenants' intention to move in Khulna, Bangladesh

Data and code for the article

> **Dwelling, tenancy and neighbourhood: Correlates of tenants' intention to move in Khulna, Bangladesh**
> Niloy Biswas and Kazi Saiful Islam. *Habitat International* (under review). Citation details will be added on publication; see `CITATION.cff`.

## Study

A cross-sectional, face-to-face survey of renting households in Khulna City Corporation (ArcGIS Survey123, 29 February to 2 March 2024). The outcome is agreement with the item *"Often feel like leaving this house"*, collapsed to three ordered categories (disagree / neutral / agree). Correlates enter cumulative-logit models in four blocks:

| Model | Block added |
|---|---|
| M1 | Household characteristics (head's education, head's income band) |
| M2 | + Dwelling conditions (persons per bedroom, reported housing problems, perceived overcrowding in the house) |
| M3 | + Rental arrangements and insecurity (monthly rent, rent dissatisfaction, rental agreement type, perceived eviction risk) |
| M4 | + Neighbourhood conditions (service problems, distance to services, monsoon unlivability, relative economic disadvantage) |

Inference uses ward-clustered standard errors (31 wards) and a wild cluster score bootstrap (Rademacher weights, B = 9,999, seed 20240229) with test-inversion confidence intervals. The analytic sample is 663 households. Results are associations in cross-sectional data and do not support causal claims.

Note on block assignment: in `code/core.py` the dictionary `BLOCKS` lists perceived overcrowding under the neighbourhood block (the original specification). The article treats it as a dwelling attribute; the block tests for that assignment are computed in `code/reanalysis.py` and stored in `outputs/results.json` under `T3_overcrowd_dwelling`. The M4 coefficients are identical under either assignment, because M4 contains all variables.

## Repository layout

```
data/       de-identified survey data, codebook and missing-data report
code/       analysis scripts (all paths are relative to the repository root)
outputs/    result files produced by the code (JSON)
figures/    draw.io sources + PNG/PDF of Figures 1, 2, 9 and the graphical abstract;
            figures/generated/ is created when the chart scripts run (not tracked)
cleaning/   redacted cleaning script, cleaning log, raw-to-clean dictionary, QC summary
```

## Data

| File | Content |
|---|---|
| `data/Housing_Survey_Analysis_Ready.csv` | 713 records x 200 columns. Cleaned categorical answers plus numeric `*_score` and dummy columns. Input to all analysis scripts. |
| `data/Housing_Survey_Clean_Categorical.csv` | 713 records x 100 columns. The same answers, categorical labels only. |
| `data/Codebook.csv` | Variable dictionary: survey question, section, type, measurement level, coding and missing-value codes for every column. |
| `data/Missing_Data_Report.csv` | Missing, "Don't know", "Not applicable" and "Not available" counts per variable. |

Answers such as "Not Applicable", "Don't Know" and "No income" are kept as their own categories and are never recoded to zero. The 713 records reduce to 663 in the analysis after excluding heads with no or not-applicable income and records missing a service item (see `analytic()` in `code/core.py`).

### De-identification

The public files were derived from the cleaned survey data by removing everything that could identify a respondent:

- removed: respondent names (Bangla and transliterated), phone numbers and phone flags, road names, house numbers or names, Survey123 creator and editor fields, creation and edit timestamps, and every open-ended text field (the "other, specify" fields, the toilet "other" comment, the free-text additional comments and the raw multi-select strings);
- `record_id` replaced with a new sequential identifier (`R0001` to `R0713`) in the original row order;
- `enumerator_id` (student IDs) recoded to anonymous codes `E01` to `E35`;
- the interview date is kept as `survey_date` (date only, no time).

Ward number and all coded answers used in the analysis are retained. The rows of the cleaning log and the raw-to-clean dictionary that held names, road names, open-ended answers or Bangla-script raw values were also removed. The raw survey export is not shared.

## How to reproduce

1. Install Python 3.14 and the pinned packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Check that the main model reproduces from the public data (a few seconds):
   ```
   python code/run_all.py --quick
   ```
   This refits M4 and compares it with `outputs/results.json`. Expected: n = 663 households in 31 wards, AIC 733.8, odds ratios of 2.84 for reported housing problems and 2.21 for rent dissatisfaction, ending with `REPRODUCED`.
3. Run the whole pipeline:
   ```
   python code/run_all.py
   ```
   Steps, in order:

   | Script | What it does | Writes |
   |---|---|---|
   | `verify_m4.py` | M4 refit check | (prints) |
   | `reanalysis.py` | M4 with test-inversion bootstrap CIs, ward jackknife, average marginal effects (999 ward-pairs bootstrap), block tests under three block assignments, road-item sensitivity, ridge M4, cross-validated calibration slope | `outputs/results.json` |
   | `sens.py` | Random-intercept model (S1), S4, S5/S5b, extended controls (S9), partial proportional odds (S10), ward removal | `outputs/sens.json` |
   | `extra3.py` | Cluster-robust rows S11 and S12 | `outputs/extra3.json` |
   | `extra.py`, `extra2.py`, `extra4.py` | Table rows S3, S7, S8; road item and drainage/waste entered separately; Brier score and standardised probabilities | (prints) |
   | `figs.py`, `fig6.py` | Statistical figures | `figures/generated/` |

   The wild cluster bootstrap makes `reanalysis.py` the slowest step. Each script can also be run on its own, for example `python code/sens.py`.

Supporting modules: `core.py` (variable construction, cumulative-logit likelihood, CR1 cluster-robust covariance), `infer.py` (wild cluster score bootstrap and jackknife), `paths.py` (repository paths), `pubstyle.py` (chart styling). Framework figures are authored directly in draw.io (`figures/*.drawio`).

## Outputs

- `outputs/results.json`: M4 odds ratios with bootstrap, cluster-robust and jackknife intervals (`M4`), log-likelihood and AIC, average marginal effects (`AME`), nested-model block tests (`T3_*`), road-item checks, ridge estimates, calibration slope.
- `outputs/sens.json`: sensitivity analyses, including the ward random-intercept variance, ICC and median odds ratio (`S1_var`).
- `outputs/extra3.json`: cluster-robust estimates for S11 and S12.

## Licence

- Code (`code/`, `cleaning/*.py`): MIT licence, see `LICENSE`.
- Data (`data/`, `cleaning/*.csv`, `cleaning/*.json`, `outputs/`): Creative Commons Attribution 4.0 International, see `DATA_LICENSE.md`.

## Citation

Please cite the article (details to be added on publication) and this repository; see `CITATION.cff`.

```
Biswas, N., & Islam, K. S. (in review). Dwelling, tenancy and neighbourhood: Correlates of
tenants' intention to move in Khulna, Bangladesh. Habitat International. [DOI to be added]
```

## Contact

Niloy Biswas (corresponding author), Urban and Rural Planning Discipline, Khulna University, Khulna 9208, Bangladesh. E-mail: niloyurp48@gmail.com

Kazi Saiful Islam, Urban and Rural Planning Discipline, Khulna University, Khulna 9208, Bangladesh.

## Figures

`figures/` holds the framework figures (Figures 1, 2 and 9) and the graphical abstract as editable draw.io sources (`.drawio`), 600 dpi PNG and vector PDF. Open the `.drawio` files at <https://app.diagrams.net> or in the draw.io desktop app. Charts (Figures 3–8, S1–S3) are regenerated by the scripts in `code/` into `figures/generated/`.
