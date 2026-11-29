# Cleaning materials

The raw survey export contains respondent names, phone numbers, road names and house numbers. **The raw identifiable data are not shared**, so the cleaning script cannot be re-run from this repository. It is included to document every cleaning rule.

| File | Content |
|---|---|
| `Housing_Survey_Cleaning_Script_REDACTED.py` | The cleaning script used to turn the raw export into the cleaned files. Look-up tables whose entries held names, road or house names, or open-ended answers have been emptied (marked `REDACTED`). Bangla text that remains is questionnaire wording and answer options only. |
| `Cleaning_Log.csv` | Category-level standardisation (spelling, capitalisation, prefix removal, translation of answer options). Three rows whose original values were Bangla answer-option strings were removed. |
| `Housing_Survey_Raw_to_Clean_Dictionary.csv` | Raw value to clean value mapping. Rows for names, road names, open-ended fields and Bangla raw strings were removed (88 of 184 rows kept). |
| `QC_summary.json` | Aggregate quality-control counts from the cleaning run (no record-level information). |

After cleaning, the files in `data/` were de-identified as described in the main README ("De-identification").
