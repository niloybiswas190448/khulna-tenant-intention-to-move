# =====================================================================
# PUBLIC (REDACTED) COPY
# The raw survey file contains respondent names, phone numbers, road names
# and house numbers and is NOT shared. Look-up tables whose entries held
# names, road/house names or open-ended answers have been emptied below
# (marked REDACTED). The script documents the cleaning rules; it cannot be
# run without the raw file. The public data in data/ were produced by this
# script followed by de-identification (see README.md, "Data").
# =====================================================================
"""
Housing / Rental Conditions Survey - Data Cleaning Script
============================================================
Author: Claude (data cleaning assistant), for Niloy Biswas
Input : Unclean_databas.csv (713 records, 107 raw columns, Khulna City housing survey)
Output: 
    Housing_Survey_Clean_Categorical.csv
    Housing_Survey_Analysis_Ready.csv
    Housing_Survey_Raw_to_Clean_Dictionary.csv
    Codebook.csv
    Cleaning_Log.csv
    Missing_Data_Report.csv
    Duplicate_QC_Report.csv

IMPORTANT NOTES ON METHOD
--------------------------
- The raw CSV is never modified. This script reads it fresh every run.
- No respondent's answer is invented, inferred, or "corrected" beyond
  documented spelling/formatting standardization and prefix-stripping
  of ArcGIS Survey123 choice codes (e.g. "Bld_age_16-20 years" -> "16-20 years").
  These are FORMAT transformations, not content changes: the underlying
  selected category is identical before and after.
- All raw values are preserved in the "categorical" and "raw dictionary"
  outputs. Only a few auxiliary *_score / dummy columns are add-on
  numeric representations of the same information for statistical use;
  the original categorical column is always kept alongside them.
- "Not Applicable", "Don't Know", "No Income", "Not Available" are NEVER
  converted to 0 or NaN - they are distinct, meaningful categories in
  this questionnaire (skip logic), and are preserved as their own string
  values throughout.
- Bangla-script categorical responses are mapped to the equivalent
  English option shown on the questionnaire screenshots. Bangla personal
  names / road names / house names are transliterated (not translated)
  into Latin script; the original Bangla is retained in a *_raw column.
"""

import pandas as pd
import numpy as np
import re
import json
import unicodedata

RAW_PATH = "/home/claude/Unclean_databas.csv"
OUT_DIR = "/home/claude/outputs"

def bn_norm(s):
    """Normalize Bangla text so visually-identical but differently-encoded sequences
    (e.g. YA U+09AF + NUKTA U+09BC vs the precomposed YYA U+09DF) compare equal.
    This is a text-encoding fix only - it never changes what the respondent said."""
    if not isinstance(s, str):
        return s
    s = unicodedata.normalize("NFC", s)
    fixes = {
        "\u09af\u09bc": "\u09df",  # YA+NUKTA -> YYA (য+় -> য়)
        "\u09a1\u09bc": "\u09dc",  # DA+NUKTA -> RRA (ড+় -> ড়)
        "\u09a2\u09bc": "\u09dd",  # DHA+NUKTA -> RHA (ঢ+় -> ঢ়)
        "\u0995\u09bc": "\u09bd",  # (rare) khanda-ta type combos, best effort
    }
    for bad, good in fixes.items():
        s = s.replace(bad, good)
    return s

def bn_lookup(v, mapping):
    """Look up v (raw string) in mapping using Bangla-normalized keys, returns (found, value)."""
    if pd.isna(v):
        return False, None
    key = bn_norm(v.strip())
    norm_map = {bn_norm(k): val for k, val in mapping.items()}
    if key in norm_map:
        return True, norm_map[key]
    return False, None

cleaning_log = []          # list of dicts: variable, original_value, cleaned_value, reason, rule
raw_to_clean_rows = []     # list of dicts: original_column, clean_column, original_value, clean_value, transformation_type, notes
manual_review = []         # list of strings

def log_clean(variable, original, cleaned, reason, rule):
    cleaning_log.append({
        "variable": variable, "original_value": original, "cleaned_value": cleaned,
        "reason": reason, "rule_applied": rule
    })

def log_raw2clean(orig_col, clean_col, orig_val, clean_val, ttype, notes=""):
    raw_to_clean_rows.append({
        "original_column": orig_col, "clean_column": clean_col,
        "original_value": orig_val, "clean_value": clean_val,
        "transformation_type": ttype, "notes": notes
    })

# =====================================================================
# LOAD RAW DATA (never modified)
# =====================================================================
raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig", dtype=str)  # read everything as string first to avoid silent float coercion
n_raw_rows, n_raw_cols = raw.shape

df = pd.DataFrame(index=raw.index)  # cleaned dataframe, built column by column

def get(col):
    return raw[col]

# =====================================================================
# SECTION 0 - ADMINISTRATIVE / METADATA
# =====================================================================
df["record_id"] = raw["globalid"]
df["creation_date"] = raw["CreationDa"]
df["edit_date"] = raw["EditDate"]
df["creator"] = raw["Creator"].replace(r"^\s*$", np.nan, regex=True)
df["editor"] = raw["Editor"].replace(r"^\s*$", np.nan, regex=True)
df["enumerator_id"] = raw["Student_ID"].astype(float).astype("Int64")
# NOTE: Student_ID is NOT a unique respondent identifier. 713 records map to only
# 35 distinct Student_ID values (~20 records each) => Student_ID identifies the
# enumerator/data-collecting student, not the respondent. record_id (globalid) is
# the unique respondent/record identifier (713 unique values, verified).

# =====================================================================
# SECTION 1 - INTRODUCTION AND ADDRESS
# =====================================================================

# ---- Respondent name: transliteration dictionary (Bangla -> English) ----
NAME_TRANSLIT = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
df["respondent_name_raw"] = raw["name_of_th"]
def translit_name(v):
    if pd.isna(v):
        return np.nan
    found, eng = bn_lookup(v, NAME_TRANSLIT)
    if found:
        log_raw2clean("name_of_th", "respondent_name_english", v, eng, "transliteration", "Bangla->Latin script, name meaning unchanged")
        return eng
    return v  # already Latin script
df["respondent_name_english"] = df["respondent_name_raw"].apply(translit_name)

# ---- Phone ----
def clean_phone(v):
    if pd.isna(v):
        return np.nan
    try:
        f = float(v)
    except ValueError:
        return np.nan
    i = int(f)
    return i
df["respondent_phone_raw"] = raw["cell_phone"]
phone_int = raw["cell_phone"].astype(float).astype("Int64")
df["respondent_phone"] = phone_int.replace(0, pd.NA)  # 0 = respondent declined to share (per questionnaire instructions)
phone_len = df["respondent_phone"].astype(str).str.len()
df["respondent_phone_flag"] = np.where(df["respondent_phone"].isna(), "Not provided",
                                 np.where(phone_len == 10, "Standard 10-digit BD mobile",
                                 np.where(phone_len == 13, "Includes country code (880) - plausible, not altered",
                                          "Non-standard length - possible data entry error, NOT corrected")))
n_phone_flagged = (df["respondent_phone_flag"].str.contains("possible data entry error")).sum()

df["ward_no"] = raw["Ward_no"].astype(float).astype("Int64")

# ---- Road name transliteration ----
ROAD_TRANSLIT = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
df["road_name_raw"] = raw["road_no_na"]
def translit_road(v):
    if pd.isna(v):
        return np.nan
    found, eng = bn_lookup(v, ROAD_TRANSLIT)
    if found:
        log_raw2clean("road_no_na", "road_name_english", v, eng, "transliteration", "Bangla->Latin script")
        return eng
    if re.search(r'[\u0980-\u09FF]', str(v)):
        manual_review.append(f"road_no_na: Bangla text not in transliteration dictionary, preserved as-is: {v!r}")
        return v  # preserved untranslated + flagged
    return v
df["road_name_english"] = df["road_name_raw"].apply(translit_road)

# ---- House no / name transliteration ----
HOUSE_TRANSLIT = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
df["house_no_raw"] = raw["house_no_n"].replace(r"^\s*$", np.nan, regex=True)
def translit_house(v):
    if pd.isna(v):
        return np.nan
    found, eng = bn_lookup(v, HOUSE_TRANSLIT)
    if found:
        return eng
    # REDACTED: special-case check on one house-name value removed for privacy
    if re.search(r'[\u0980-\u09FF]', str(v)):
        manual_review.append(f"house_no_n: Bangla text not in transliteration dictionary, preserved as-is: {v!r}")
        return v
    return v
df["house_no_english"] = df["house_no_raw"].apply(translit_house)

print("Section 1 (address/name) done.")
print("Manual review items so far:", len(manual_review))

# =====================================================================
# SECTION 2 - RENTAL AGREEMENT, RENT, RENT SATISFACTION
# =====================================================================

RENTAL_AGREEMENT_MAP = {
    "হাঁ": "Yes - formal deed made",
    "মৌখিক চুক্তির মাধ্যমে ভাড়া থাকছ": "Renting through verbal agreement",
    "দলিল করা সম্ভব না_": "Formal deed/document not possible",
}
def map_val(raw_col, mapping, clean_col, series):
    out = []
    for v in series:
        if pd.isna(v):
            out.append(np.nan); continue
        found, cv = bn_lookup(v, mapping)
        if found:
            if cv != v:
                log_clean(clean_col, v, cv, "Bangla category -> English label per questionnaire", "categorical translation")
                log_raw2clean(raw_col, clean_col, v, cv, "translation")
            out.append(cv)
        else:
            out.append(v)
    return out
df["rental_agreement"] = map_val("field_78", RENTAL_AGREEMENT_MAP, "rental_agreement", raw["field_78"])

df["monthly_rent_bdt"] = raw["house_rent"].astype(float)
# suspicious extremely low rents - flagged, NOT altered
low_rent_mask = df["monthly_rent_bdt"] < 500
for idx in df.index[low_rent_mask]:
    manual_review.append(f"record_id={df.loc[idx,'record_id']}: monthly_rent_bdt={df.loc[idx,'monthly_rent_bdt']} is implausibly low for monthly rent - preserved as-is, flagged for manual verification against original questionnaire/enumerator.")
df["monthly_rent_flag"] = np.where(df["monthly_rent_bdt"] < 500, "Suspicious - extremely low value, verify with source",
                             np.where(df["monthly_rent_bdt"] < 0, "Invalid - negative", "Plausible"))

RENT_SAT_MAP = {"Satistied": "Satisfied", "Severely dissatisfied": "Severely Dissatisfied",
                "Dissatisfied": "Dissatisfied", "Neutral": "Neutral", "Strongly Satisfied": "Strongly Satisfied"}
RENT_SAT_SCORE = {"Severely Dissatisfied": 1, "Dissatisfied": 2, "Neutral": 3, "Satisfied": 4, "Strongly Satisfied": 5}
_vals = []
for v in raw["field_62"]:
    if pd.isna(v):
        _vals.append(np.nan); continue
    cv = RENT_SAT_MAP.get(v.strip(), v)
    if cv != v:
        log_clean("rent_satisfaction", v, cv, "Spelling correction / capitalization standardization", "spelling fix")
        log_raw2clean("field_62", "rent_satisfaction", v, cv, "spelling_correction")
    _vals.append(cv)
df["rent_satisfaction"] = _vals
df["rent_satisfaction_score"] = df["rent_satisfaction"].map(RENT_SAT_SCORE)

df["desired_rent_bdt"] = raw["field_41"].astype(float)

print("Section 2 (rent) done.")

# =====================================================================
# SECTION 3 - CONSTRUCTION MATERIALS, BUILDING AGE, RESIDENCE DURATION
# =====================================================================

MATERIAL_MAP = {"Concreet / Brick": "Concrete / Brick", "Tin / metal_": "Tin / Metal", "Wood / Natural": "Wood / Natural", "Plastic": "Plastic"}
for raw_col, clean_col in [("Roof_mater", "roof_material"), ("Wall_mater", "wall_material"), ("Floor_mate", "floor_material")]:
    vals = []
    for v in raw[raw_col]:
        if pd.isna(v):
            vals.append(np.nan); continue
        cv = MATERIAL_MAP.get(v, v)
        if cv != v:
            log_clean(clean_col, v, cv, "Spelling correction (Concreet->Concrete) / trailing underscore removed", "spelling fix")
            log_raw2clean(raw_col, clean_col, v, cv, "spelling_correction")
        vals.append(cv)
    df[clean_col] = vals

BLDAGE_ORDER = ["Less than 5 years", "6-10 years", "11-15 years", "16-20 years", "More than 20 years", "Don't Know"]
BLDAGE_SCORE = {"Less than 5 years": 1, "6-10 years": 2, "11-15 years": 3, "16-20 years": 4, "More than 20 years": 5}
def strip_prefix(v, prefix):
    if pd.isna(v): return np.nan
    if v.startswith(prefix):
        return v[len(prefix):]
    return v
vals = []
for v in raw["approximat"]:
    cv = strip_prefix(v, "Bld_age_")
    if cv != v:
        log_raw2clean("approximat", "building_age", v, cv, "prefix_removed", "ArcGIS Survey123 choice-code prefix stripped; category unchanged")
    vals.append(cv)
df["building_age"] = vals
df["building_age_score"] = df["building_age"].map(BLDAGE_SCORE)  # Don't Know -> NaN score, category preserved separately

RESDUR_SCORE = {"Less than a year": 1, "less than 2 years": 2, "less than 3 years": 3, "less than 4 years": 4, "less than 5 years": 5, "more than 5 years": 6}
vals = []
for v in raw["how_long_a"]:
    cv = strip_prefix(v, "cur_locat_")
    if cv != v:
        log_raw2clean("how_long_a", "residence_duration", v, cv, "prefix_removed", "")
    vals.append(cv)
df["residence_duration"] = vals
df["residence_duration_score"] = df["residence_duration"].map(RESDUR_SCORE)

print("Section 3 (materials/age) done.")

# =====================================================================
# SECTION 4 - RENT INCREASE (multi-select), HOUSE CHANGES, FLOORS
# =====================================================================

WORD2NUM = {"None": 0, "One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5, "Six": 6, "Seven": 7, "Eight": 8, "Nine": 9}

# ---- Rent increase multi-select (field_80) ----
RENT_INC_TOKEN_MAP = {
    "ভাড়া_বাড়েনি": ("rent_increase_none", "Rent did not increase"),
    "প্রতি_বছর_ভাড়া_বেড়েছে": ("rent_increase_every_year", "Rent increased every year"),
    "দুই_বছরে_এক_বার_বেড়েছে": ("rent_increase_every_two_years", "Increased once every two years"),
    "কোন_কারণ_ছাড়া_হঠাৎ_ভাড়া_বাড়ানো_": ("rent_increase_sudden_no_reason", "Suddenly increased without reason"),
    "ভাড়া_অনেক_বেশী_বাড়ান_হয়েছে": ("rent_increase_excessive", "Increased excessively / very high amount"),
    "ভাড়া_বৃদ্ধি_দলিল_অনুযায়ী_হয়েছে": ("rent_increase_per_deed", "Increased according to rental deed/agreement"),
    "অতিরিক্ত_ভাড়া_না_দিতে_পারলে_বাস": ("rent_increase_evict_threat", "Told to vacate if unable to pay the extra rent"),
    "জানি_না": ("rent_increase_dont_know", "Don't Know"),
    "other": ("rent_increase_other_selected", "Other"),
}
RENT_INC_LABEL_ORDER = ["rent_increase_none","rent_increase_every_year","rent_increase_every_two_years",
                        "rent_increase_sudden_no_reason","rent_increase_excessive","rent_increase_per_deed",
                        "rent_increase_evict_threat","rent_increase_dont_know","rent_increase_other_selected"]

df["rent_increase_raw"] = raw["field_80"]
for col in RENT_INC_LABEL_ORDER:
    df[col] = 0
RENT_INC_TOKEN_MAP_NORM = {bn_norm(k): v for k, v in RENT_INC_TOKEN_MAP.items()}
rent_inc_english_labels = []
for i, v in enumerate(raw["field_80"]):
    labels_selected = []
    if pd.isna(v):
        rent_inc_english_labels.append(np.nan)
        continue
    tokens = [bn_norm(t.strip()) for t in v.split(",")]
    for t in tokens:
        if t in RENT_INC_TOKEN_MAP_NORM:
            colname, eng = RENT_INC_TOKEN_MAP_NORM[t]
            df.at[i, colname] = 1
            labels_selected.append(eng)
        else:
            manual_review.append(f"field_80 token not recognized (row {i}): {t!r}")
    joined = "; ".join(labels_selected)
    rent_inc_english_labels.append(joined)
    if joined != v:
        log_raw2clean("field_80", "rent_increase_english", v, joined, "multi_select_decode",
                      "Bangla multi-select decoded into binary indicator columns rent_increase_*")
df["rent_increase_english"] = rent_inc_english_labels

FIELD80_O_TRANSLATE = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
def translate_other_field(v, mapping, raw_col, clean_col):
    if pd.isna(v):
        return np.nan
    key = v.strip()
    if key == "":
        return np.nan
    found, cv = bn_lookup(v, mapping)
    if found:
        log_raw2clean(raw_col, clean_col, v, cv, "translation", "")
        return cv
    return key  # already English / free text preserved as-is
df["rent_increase_other_specify"] = raw["field_80_o"].apply(lambda v: translate_other_field(v, FIELD80_O_TRANSLATE, "field_80_o", "rent_increase_other_specify"))

# ---- House changes in last 5 years ----
vals = []
for v in raw["House_chan"]:
    if pd.isna(v):
        vals.append(np.nan); continue
    cv = strip_prefix(v, "House_change_")
    if cv == "None":
        cv = "0"
    if cv != v:
        log_raw2clean("House_chan", "house_changes_5yr", v, cv, "prefix_removed", "")
    vals.append(cv)
df["house_changes_5yr"] = vals  # "other" retained as category; numeric version below
df["house_changes_5yr_numeric"] = pd.to_numeric(pd.Series(vals).replace("other", np.nan), errors="coerce")
df["house_changes_5yr_other_specify"] = raw["House_ch_1"].apply(lambda v: np.nan if (pd.isna(v) or v.strip()=="") else v.strip())

# ---- Number of floors in building ----
vals = []
for v in raw["field_81"]:
    if pd.isna(v):
        vals.append(np.nan); continue
    vals.append(v)
df["num_floors_building"] = vals
df["num_floors_building_numeric"] = pd.Series(vals).map(WORD2NUM)  # "other" -> NaN, see *_other_specify
FIELD81_O_FIX = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
def clean_81o(v):
    if pd.isna(v) or v.strip()=="":
        return np.nan
    key=v.strip()
    found, cv = bn_lookup(v, FIELD81_O_FIX)
    if found:
        log_raw2clean("field_81_o","num_floors_other_specify", v, cv, "spelling_correction","")
        return cv
    return key
df["num_floors_other_specify"] = raw["field_81_o"].apply(clean_81o)

# ---- Floor where housing unit located ----
FLOOR_ORDER = {"Ground floor":0,"First":1,"Second":2,"Third":3,"Fourth":4,"Fifth":5,"Sixth":6,"Seventh":7,"Eighth":8}
vals=[]
for v in raw["floor_wher"]:
    cv = strip_prefix(v, "House_floor_")
    if cv!=v:
        log_raw2clean("floor_wher","floor_of_residence", v, cv, "prefix_removed","")
    vals.append(cv)
df["floor_of_residence"] = vals
df["floor_of_residence_score"] = pd.Series(vals).map(FLOOR_ORDER)

# ---- Rented units on same floor ----
vals=[]
for v in raw["how_many_r"]:
    cv = strip_prefix(v, "units_per_floor_")
    vals.append(cv)
df["units_per_floor"] = pd.to_numeric(pd.Series(vals), errors="coerce")

# ---- Where owner lives ----
vals=[]
for v in raw["where_does"]:
    if pd.isna(v):
        vals.append(np.nan); continue
    cv = strip_prefix(v, "Owner_live_")
    if cv!=v:
        log_raw2clean("where_does","owner_residence_location", v, cv, "prefix_removed","")
    vals.append(cv)
df["owner_residence_location"] = vals

print("Section 4 (rent increase / floors) done.")

# =====================================================================
# SECTION 5 - ROOMS, TOILET, KITCHEN, DRINKING WATER
# =====================================================================

vals=[]
for v in raw["number_of_"]:
    cv = strip_prefix(v, "Bedroom_")
    vals.append(cv)
df["num_bedrooms"] = vals
df["num_bedrooms_numeric"] = pd.Series(vals).map(WORD2NUM)

vals=[]
for v in raw["number_of1"]:
    cv = strip_prefix(v, "Balcony_")
    vals.append(cv)
df["num_balconies"] = vals
df["num_balconies_numeric"] = pd.Series(vals).map(WORD2NUM)

df["floor_area_sqft"] = raw["approxim_1"].astype(float)
df["floor_area_flag"] = np.where(df["floor_area_sqft"]==0, "Suspicious - zero sq.ft. recorded, likely non-response default rather than a true value", "Provided")
n_area_zero = int((df["floor_area_sqft"]==0).sum())

df["toilet_washroom_separated"] = raw["are_toilet"]

vals=[]
for v in raw["number_o_1"]:
    cv = strip_prefix(v, "Toilet_")
    vals.append(cv)
df["num_toilets"] = vals
df["num_toilets_numeric"] = pd.Series(vals).replace("Shared", np.nan).map(lambda x: WORD2NUM.get(x, np.nan) if pd.notna(x) else np.nan)

# ---- Toilet quality multi-select ----
TOILET_TOKEN_MAP = {
    "Toilet_quality_Very_Good": ("toilet_quality_very_good", "Very Good"),
    "Toilet_quality_One_Toilet_share": ("toilet_quality_shared_by_all", "One toilet shared by all members"),
    "Toilet_quality_Poor_ventilation": ("toilet_quality_poor_ventilation", "Poor ventilation"),
    "Less_specious": ("toilet_quality_not_spacious", "Less spacious"),
    "Poor_water_discharge_system": ("toilet_quality_poor_drainage", "Poor water discharge system"),
    "Toilet_quality_Toilet_Not_clean": ("toilet_quality_not_clean", "Not clean / difficult to maintain cleanliness"),
    "other": ("toilet_quality_other_selected", "Other (see comment)"),
}
TOILET_LABEL_ORDER = ["toilet_quality_very_good","toilet_quality_shared_by_all","toilet_quality_poor_ventilation",
                      "toilet_quality_not_spacious","toilet_quality_poor_drainage","toilet_quality_not_clean",
                      "toilet_quality_other_selected"]
df["toilet_quality_raw"] = raw["Toilet_qua"]
for col in TOILET_LABEL_ORDER:
    df[col] = 0
TOILET_TOKEN_MAP_NORM = {bn_norm(k): v for k, v in TOILET_TOKEN_MAP.items()}
toilet_eng = []
for i, v in enumerate(raw["Toilet_qua"]):
    if pd.isna(v):
        toilet_eng.append(np.nan); continue
    labels=[]
    for t in [bn_norm(x.strip()) for x in v.split(",")]:
        if t in TOILET_TOKEN_MAP_NORM:
            colname, eng = TOILET_TOKEN_MAP_NORM[t]
            df.at[i, colname] = 1
            labels.append(eng)
        else:
            manual_review.append(f"Toilet_qua token not recognized (row {i}): {t!r}")
    joined = "; ".join(labels)
    toilet_eng.append(joined)
    if joined != v:
        log_raw2clean("Toilet_qua","toilet_quality_english", v, joined, "multi_select_decode",
                      "Multi-select toilet quality decoded into binary indicator columns toilet_quality_*")
df["toilet_quality_english"] = toilet_eng
df["toilet_quality_other_comment"] = raw["field_52_o"].apply(lambda v: np.nan if (pd.isna(v) or v.strip()=="") else v.strip())
TOILET_COMMENT_TRANSLATE = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
def _translate_comment(v):
    if pd.isna(v):
        return v
    found, eng = bn_lookup(v, TOILET_COMMENT_TRANSLATE)
    return eng if found else v
df["toilet_quality_other_comment"] = df["toilet_quality_other_comment"].apply(_translate_comment)

vals=[]
for v in raw["Other_comm"]:
    cv = strip_prefix(v, "Kitchen_")
    vals.append(cv)
df["kitchen_type"] = vals

vals=[]
for v in raw["is_the_dri"]:
    if pd.isna(v):
        vals.append(np.nan); continue
    cv = strip_prefix(v, "Drinking_water_")
    cv = cv.replace("_", " ").title() if isinstance(cv,str) else cv
    vals.append(cv)
df["drinking_water_location"] = vals

print("Section 5 (rooms/toilet/kitchen) done.")

# =====================================================================
# SECTION 6 - AVAILABILITY / QUALITY OF SERVICES
# =====================================================================

QUALITY_SCORE = {"Very poor": 1, "Poor": 2, "Neutral": 3, "Good": 4, "Very good": 5}  # "Not available" -> NaN score (never 1-5)
QUALITY_STD = {"Very poor":"Very Poor","Poor":"Poor","Neutral":"Neutral","Good":"Good","Very good":"Very Good","Not available":"Not Available"}

SERVICE_COLS = [
    ("WASA_water", "wasa_water_quality"),
    ("Tube_well_", "tubewell_water_quality"),
    ("Waste_wate", "wastewater_drainage_quality"),
    ("Waste_disp", "waste_disposal_quality"),
    ("Electricit", "electricity_quality"),
    ("Internet", "internet_quality"),
    ("Elevator_l", "elevator_quality"),
    ("Parking", "parking_quality"),
    ("Security_C", "security_quality"),
]
for raw_col, clean_col in SERVICE_COLS:
    vals=[]
    for v in raw[raw_col]:
        if pd.isna(v):
            vals.append(np.nan); continue
        cv = QUALITY_STD.get(v, v)
        if cv != v:
            log_clean(clean_col, v, cv, "Capitalization standardized", "spelling/format fix")
        vals.append(cv)
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(QUALITY_SCORE)

# =====================================================================
# SECTION 7 - DISTANCE TO KEY FACILITIES
# =====================================================================

DIST_SCORE = {"Less than 1 km":1, "1 - 2 km":2, "2 - 3 km":3, "3 - 4 km":4, "4 - 5 km":5, "more than 5 km":6}
DIST_STD = {"not applicable":"Not Applicable"}
DIST_COLS = [
    ("Distance_t", "distance_tubewell_water"),
    ("Distance_M", "distance_major_road"),
    ("Distance_D", "distance_cbd"),
    ("Distance_b", "distance_bazaar"),
    ("Distance_s", "distance_school"),
    ("Distance_h", "distance_hospital"),
    ("Distance_e", "distance_employment"),
    ("Distance_1", "distance_bus_terminal"),
]
for raw_col, clean_col in DIST_COLS:
    vals=[]
    for v in raw[raw_col]:
        if pd.isna(v):
            vals.append(np.nan); continue
        cv = DIST_STD.get(v, v)
        if cv != v:
            log_clean(clean_col, v, cv, "Capitalization standardized ('not applicable' -> 'Not Applicable')", "format fix")
        vals.append(cv)
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(DIST_SCORE)

print("Section 6-7 (services/distance) done.")

# =====================================================================
# SECTION 8 - HOUSE SATISFACTION + LIKERT PERCEPTION BATTERIES
# =====================================================================

HOUSE_SAT_MAP = {
    "Very dis-satisfied": "Severely Dissatisfied",
    "Satisfaction_abt_house_Dis-sati": "Dissatisfied",
    "Neutral": "Neutral",
    "Satisfaction_abt_house_Satisfie": "Satisfied",
    "choice_5": "Very Satisfied",  # inferred slider position - see manual_review flag below
}
HOUSE_SAT_SCORE = {"Severely Dissatisfied":1,"Dissatisfied":2,"Neutral":3,"Satisfied":4,"Very Satisfied":5}
vals=[]
for v in raw["being_a_re"]:
    if pd.isna(v):
        vals.append(np.nan); continue
    cv = HOUSE_SAT_MAP.get(v, v)
    if cv != v:
        log_raw2clean("being_a_re","house_satisfaction", v, cv, "recode","")
    vals.append(cv)
df["house_satisfaction"] = vals
df["house_satisfaction_score"] = pd.Series(vals).map(HOUSE_SAT_SCORE)
n_choice5 = int((raw["being_a_re"]=="choice_5").sum())
if n_choice5 > 0:
    manual_review.append(f"house_satisfaction: {n_choice5} record(s) had raw value 'choice_5' (an internal Survey123 slider code rather than text label). "
                          f"By process of elimination against the questionnaire's 5-point scale (all other 4 positions already accounted for by other observed labels), "
                          f"this was mapped to 'Very Satisfied' (the 5th/rightmost slider position). This is an INFERENCE based on slider layout, not a directly stated label - flagged for verification.")

LIKERT_SCORE = {"Strongly disagree":1,"Disagree":2,"Neutral":3,"Agree":4,"Strongly agree":5}

LIVING_ENV_COLS = [
    ("Perception",  "perception_living_01_noise_nearby",        "Noise level nearby is high"),
    ("Percep_Liv",  "perception_living_02_smelly_air",          "Smelly air / breathing difficulty indoors"),
    ("Percep_L_1",  "perception_living_03_damp_environment",    "House environment is damp"),
    ("Percepti_1",  "perception_living_04_poor_ventilation",    "Poor air circulation / ventilation"),
    ("Percepti_2",  "perception_living_05_insufficient_light",  "Insufficient natural light indoors"),
    ("Percep_L_2",  "perception_living_06_feel_unsafe",         "Do not feel safe at home"),
    ("Percep_L_3",  "perception_living_07_uncomfortable",       "House is not comfortable at all"),
    ("Percepti_3",  "perception_living_08_too_small",           "House is too small for household needs"),
    ("Percepti_4",  "perception_living_09_bad_road_condition",  "Road condition near the house is very bad"),
    ("Percepti_5",  "perception_living_10_hear_neighbor_noise", "Neighbours' noise is audible inside the house"),
    ("Percepti_6",  "perception_living_11_lack_privacy",        "Interior of house is visible from outside"),
    ("Percepti_7",  "perception_living_12_too_few_bedrooms",    "Number of bedrooms is too few"),
    ("Percep_L_4",  "perception_living_13_needs_renovation",    "House needs renovation"),
]
# NOTE ON WORDING DIRECTION: all 13 items above are NEGATIVELY worded (agreement = worse
# living-environment perception). Per instructions, the ORIGINAL 1-5 agreement score is
# preserved unchanged in *_score. A separate *_quality_reverse column (6 - score) is
# additionally provided ONLY as a documented derived convenience variable so that a higher
# value consistently means "better perceived living environment" across the battery - this
# reversal is Claude's construction for analysis convenience, not part of the original data,
# and is clearly labelled as such.
for raw_col, clean_col, question_text in LIVING_ENV_COLS:
    vals=[]
    for v in raw[raw_col]:
        vals.append(v if pd.notna(v) else np.nan)
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(LIKERT_SCORE)
    df[clean_col+"_quality_reverse"] = df[clean_col+"_score"].apply(lambda s: 6-s if pd.notna(s) else np.nan)

AREA_COLS = [
    ("Perc_area_", "perception_area_01_want_to_leave",         "Often feel like leaving this house", "negative"),
    ("Perc_area1", "perception_area_02_stay_for_religion",     "Stay here because of religion", "context-dependent"),
    ("Perc_are_1", "perception_area_03_unlivable_monsoon",     "Area becomes unlivable during monsoon season", "negative"),
    ("Perc_are_2", "perception_area_04_risk_of_eviction",      "Could be told to vacate the house at any time", "negative"),
    ("Perc_are_3", "perception_area_05_relatives_nearby",      "Relatives live near this house", "positive"),
    ("Perc_are_4", "perception_area_06_women_feel_safe",       "Women/girls of the household feel safe in the area", "positive"),
    ("Perc_are_5", "perception_area_07_overcrowded_house",     "Too many people live in the house", "negative"),
    ("Perc_are_6", "perception_area_08_worse_economic_status", "Economic status is worse than others in the area", "negative"),
    ("Perc_are_7", "perception_area_09_everyone_poor",         "Everyone in the area is very poor", "negative"),
    ("Perc_are_8", "perception_area_10_gang_harassment",       "High level of harassment from local gangs/thugs", "negative"),
    ("Perc_are_9", "perception_area_11_drug_user_harassment",  "High level of harassment from drug users", "negative"),
    ("Perc_ar_10", "perception_area_12_bad_roads",             "Roads in the area are not good", "negative"),
]
# NOTE: this battery has MIXED wording direction (see 4th tuple element, stored in the
# codebook). No automatic reverse-coding is applied here since direction is not uniform -
# left as a decision for the analyst, per item, at the analysis stage.
for raw_col, clean_col, question_text, direction in AREA_COLS:
    vals = [v if pd.notna(v) else np.nan for v in raw[raw_col]]
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(LIKERT_SCORE)

print("Section 8 (satisfaction/perception) done.")

# =====================================================================
# SECTION 9 - HOUSEHOLD COMPOSITION (size, age, education, income, profession)
# =====================================================================

df["household_size"] = raw["how_many_p"].astype(float).astype("Int64")

AGE_ORDER = {"Less than 10 yrs.":1, "11-20 yrs.":2, "21-30 yrs":3, "31-40 yrs":4, "41-50 yrs":5, "51-60 yrs":6, "60+ yrs":7}
AGE_COLS = [("Age_HH_hea","age_head"), ("Age_HH_M2","age_member2"), ("Age_HH_M3","age_member3"),
            ("Age_HH_M4","age_member4"), ("Age_HH_M5","age_member5"), ("Age_HH_M6","age_member6"), ("Age_HH_M7","age_member7")]
for raw_col, clean_col in AGE_COLS:
    vals = list(raw[raw_col])
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(AGE_ORDER)  # "Not Applicable" -> NaN score, category preserved

EDU_ORDER = {"Illiterate":0, "1-5 yrs.":1, "6-10 yrs (SSC)":2, "11-12 yrs (HSC)":3, "13-16 yrs (BA/BSc)":4, "More than 16 yrs":5}
EDU_COLS = [("Edu_head","education_head"), ("edu_M2","education_member2"), ("edu_M3","education_member3"),
            ("edu_M4","education_member4"), ("edu_M5","education_member5"), ("edu_M6","education_member6"), ("edu_M7","education_member7")]
for raw_col, clean_col in EDU_COLS:
    vals = list(raw[raw_col])
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(EDU_ORDER)

df["num_income_earners"] = raw["how_many_i"]
df["num_income_earners_numeric"] = raw["how_many_i"].map(WORD2NUM)  # "other" -> NaN
INCOME_EARNERS_OTHER_TRANSLATE = {}  # REDACTED: entries contained respondent-identifying or open-ended survey text
df["num_income_earners_other_specify"] = raw["field_58_o"].apply(
    lambda v: np.nan if (pd.isna(v) or v.strip()=="") else INCOME_EARNERS_OTHER_TRANSLATE.get(v.strip(), v.strip()))

INCOME_ORDER = {"No income":0, "Less than 20K":1, "21-30K":2, "31-40K":3, "41-50K":4, "51-60K":5, "61-70K":6, "71-80K":7, "More than 80K":8}
INCOME_COLS = [("Income_hea","income_head"), ("Income_M2","income_member2"), ("Income_M3","income_member3"), ("Income_M4","income_member4")]
for raw_col, clean_col in INCOME_COLS:
    vals = list(raw[raw_col])
    df[clean_col] = vals
    df[clean_col+"_score"] = pd.Series(vals).map(INCOME_ORDER)  # "Not Applicable" -> NaN score; income is kept CATEGORICAL, never a numeric BDT value (per Part 7/10)

PROFESSION_MAP = {
    "Govt. Emp.": "Government Employee",
    "Non-govt / Semi-Govt. emp.": "Non-government / Semi-government Employee",
    "Self employed/ business": "Self-employed / Business",
    "Informal/small business": "Informal / Small Business",
    "Day labour/seasonal employee": "Day Labour / Seasonal Employee",
    "Not Applicable": "Not Applicable",
}
PROF_COLS = [("Profession","profession_head"), ("Professi_1","profession_member2"), ("Professi_2","profession_member3"), ("Professi_3","profession_member4")]
for raw_col, clean_col in PROF_COLS:
    vals=[]
    for v in raw[raw_col]:
        if pd.isna(v):
            vals.append(np.nan); continue
        cv = PROFESSION_MAP.get(v, v)
        if cv != v:
            log_clean(clean_col, v, cv, "Standardized profession-category wording/spelling per questionnaire", "categorical standardization")
            log_raw2clean(raw_col, clean_col, v, cv, "standardization")
        vals.append(cv)
    df[clean_col] = vals

df["additional_comments"] = raw["additional"].apply(lambda v: np.nan if (pd.isna(v) or v.strip()=="") else v.strip())

print("Section 9 (household composition) done.")

# =====================================================================
# SECTION 10 - LOGICAL CONSISTENCY / OUTLIER FLAGS (documented, not corrected)
# =====================================================================

# household_size vs number of member fields actually filled in (non-"Not Applicable")
age_cols_clean = [c for c,_ in AGE_COLS]
def count_defined_members(row):
    n = 1  # head always counts
    for _, clean_col in AGE_COLS[1:]:
        v = row[clean_col]
        if pd.notna(v) and v != "Not Applicable":
            n += 1
    return n
df["members_with_age_data"] = df.apply(count_defined_members, axis=1)
df["household_size_vs_agefields_flag"] = np.where(
    df["household_size"].astype("float") > df["members_with_age_data"],
    "household_size exceeds number of household-member fields with age data - flagged, NOT corrected",
    "Consistent"
)
n_hh_flag = int((df["household_size_vs_agefields_flag"]!="Consistent").sum())

# Ward number range check (Khulna City Corporation has 31 wards)
df["ward_no_flag"] = np.where(df["ward_no"].between(1,31), "Valid range (1-31)", "Outside expected 1-31 range - verify")
n_ward_flag = int((df["ward_no_flag"]!="Valid range (1-31)").sum())

# Negative / zero checks for count variables that should be positive
for col in ["monthly_rent_bdt","desired_rent_bdt","floor_area_sqft","household_size"]:
    n_neg = int((df[col] < 0).sum())
    if n_neg > 0:
        manual_review.append(f"{col}: {n_neg} negative value(s) found - flagged, NOT corrected.")

# =====================================================================
# SECTION 11 - DUPLICATE DETECTION (flagged only, NEVER auto-removed)
# =====================================================================

dup_subset = ["respondent_name_raw","respondent_phone_raw","ward_no","road_name_raw","house_no_raw"]
dup_mask_all = df.duplicated(subset=dup_subset, keep=False) & df["respondent_name_raw"].notna()
df["duplicate_group_flag"] = "Unique"
dup_report_rows = []
if dup_mask_all.sum() > 0:
    grp_id = 0
    for _, g in df[dup_mask_all].groupby(dup_subset, dropna=False):
        if len(g) > 1:
            grp_id += 1
            ids = list(g["record_id"])
            for rid in ids:
                df.loc[df["record_id"]==rid, "duplicate_group_flag"] = f"Possible duplicate group {grp_id} (identical name/phone/ward/road/house)"
            # check if fully identical rows (all raw columns)
            raw_rows = raw[raw["globalid"].isin(ids)]
            fully_identical = raw_rows.drop(columns=["globalid"]).nunique().eq(1).all()
            dup_report_rows.append({
                "group_id": grp_id, "record_ids": "; ".join(ids), "n_records": len(ids),
                "fully_identical_except_id": fully_identical,
                "recommendation": "Likely accidental duplicate submission - recommend manual removal of one copy" if fully_identical
                                   else "Same household identifiers but some fields differ - verify manually before any removal"
            })
dup_report_df = pd.DataFrame(dup_report_rows)

n_exact_dup_rows = int(raw.duplicated().sum())
n_dup_globalid = int(raw["globalid"].duplicated().sum())

print("Section 10-11 (consistency/duplicates) done.")
print("Household-size vs member-field mismatches:", n_hh_flag)
print("Ward-number out-of-range:", n_ward_flag)
print("Duplicate respondent groups found:", len(dup_report_rows))

# =====================================================================
# SECTION 12 - MISSING DATA REPORT
# =====================================================================
# For this report, "missing" = truly blank/NaN. "Don't Know", "Not Applicable",
# "No Income", "Not Available" are counted SEPARATELY and are NOT included in
# missing_count (per Part 11 - they are meaningful categories, not missingness).

NOT_APPLICABLE_TOKENS = {"Not Applicable", "not applicable", "Not applicable"}
DONT_KNOW_TOKENS = {"Don't Know", "don't know", "Dont know"}
NOT_AVAILABLE_TOKENS = {"Not Available", "Not available", "not available"}
OTHER_TOKENS = {"Other", "other"}

missing_report_rows = []
key_cols = [c for c in df.columns if c not in
            ["record_id","creation_date","edit_date","creator","editor","enumerator_id"]]
for c in key_cols:
    s = df[c]
    total = len(s)
    missing = int(s.isna().sum())
    dont_know = int(s.astype(str).isin(DONT_KNOW_TOKENS).sum()) if s.dtype==object else 0
    not_applicable = int(s.astype(str).isin(NOT_APPLICABLE_TOKENS).sum()) if s.dtype==object else 0
    not_available = int(s.astype(str).isin(NOT_AVAILABLE_TOKENS).sum()) if s.dtype==object else 0
    other_ct = int(s.astype(str).isin(OTHER_TOKENS).sum()) if s.dtype==object else 0
    missing_report_rows.append({
        "variable": c, "total_records": total, "missing_count": missing,
        "missing_percentage": round(100*missing/total,2),
        "dont_know_count": dont_know, "not_applicable_count": not_applicable,
        "not_available_count": not_available, "other_count": other_ct,
    })
missing_report = pd.DataFrame(missing_report_rows)
missing_report["over_5pct"]  = missing_report["missing_percentage"] > 5
missing_report["over_10pct"] = missing_report["missing_percentage"] > 10
missing_report["over_20pct"] = missing_report["missing_percentage"] > 20
missing_report["over_30pct"] = missing_report["missing_percentage"] > 30

# =====================================================================
# SECTION 13 - BUILD TWO FINAL DATASETS
# =====================================================================

# df = full superset (categorical labels + raw preserved + numeric/_score/_reverse/dummy columns).
# DATASET 1 (Clean_Categorical): human-readable version - drop the derived numeric/score/
# reverse/binary-dummy columns so it stays a clean, readable categorical dataset.
# DATASET 2 (Analysis_Ready): the full superset, ready for stats/regression/ML.

dummy_cols = RENT_INC_LABEL_ORDER + TOILET_LABEL_ORDER
derived_suffixes = ("_score", "_numeric", "_quality_reverse")
cols_to_drop_from_categorical = [c for c in df.columns
                                  if c.endswith(derived_suffixes) or c in dummy_cols]

df_analysis = df.copy()  # analysis-ready: full superset
df_categorical = df.drop(columns=cols_to_drop_from_categorical).copy()

# =====================================================================
# SECTION 14 - EXPORT
# =====================================================================
import os
os.makedirs(OUT_DIR, exist_ok=True)

df_categorical.to_csv(f"{OUT_DIR}/Housing_Survey_Clean_Categorical.csv", index=False)
df_analysis.to_csv(f"{OUT_DIR}/Housing_Survey_Analysis_Ready.csv", index=False)

cleaning_log_df = pd.DataFrame(cleaning_log)
cleaning_log_df_dedup = (cleaning_log_df
    .groupby(["variable","original_value","cleaned_value","reason","rule_applied"], dropna=False)
    .size().reset_index(name="n_records_affected")
    .sort_values(["variable","n_records_affected"], ascending=[True, False]))
cleaning_log_df_dedup.to_csv(f"{OUT_DIR}/Cleaning_Log.csv", index=False)
# full per-record log kept for complete traceability (every row, not just unique value pairs)
cleaning_log_df.to_csv(f"{OUT_DIR}/Cleaning_Log_FULL_per_record.csv", index=False)

raw2clean_df = pd.DataFrame(raw_to_clean_rows)
raw2clean_df_dedup = (raw2clean_df
    .groupby(["original_column","clean_column","original_value","clean_value","transformation_type","notes"], dropna=False)
    .size().reset_index(name="n_records_affected")
    .sort_values(["original_column","n_records_affected"], ascending=[True, False]))
raw2clean_df_dedup.to_csv(f"{OUT_DIR}/Housing_Survey_Raw_to_Clean_Dictionary.csv", index=False)
raw2clean_df.to_csv(f"{OUT_DIR}/Housing_Survey_Raw_to_Clean_Dictionary_FULL_per_record.csv", index=False)

missing_report.to_csv(f"{OUT_DIR}/Missing_Data_Report.csv", index=False)

dup_report_df.to_csv(f"{OUT_DIR}/Duplicate_QC_Report.csv", index=False)

with open(f"{OUT_DIR}/Manual_Review_Required.txt","w",encoding="utf-8") as f:
    f.write(f"MANUAL REVIEW REQUIRED - {len(manual_review)} items\n")
    f.write("="*70+"\n\n")
    for i, item in enumerate(manual_review,1):
        f.write(f"{i}. {item}\n\n")

# ---- Quality control summary ----
qc = {
    "raw_rows": n_raw_rows, "raw_columns": n_raw_cols,
    "cleaned_rows": len(df), "cleaned_columns_categorical": df_categorical.shape[1],
    "cleaned_columns_analysis": df_analysis.shape[1],
    "exact_duplicate_raw_rows": n_exact_dup_rows,
    "duplicate_globalid": n_dup_globalid,
    "duplicate_respondent_groups_flagged": len(dup_report_rows),
    "phone_numbers_flagged_nonstandard": int(n_phone_flagged),
    "phone_numbers_declined_zero": int((raw["cell_phone"].astype(float)==0).sum()),
    "floor_area_zero_flagged": n_area_zero,
    "monthly_rent_suspiciously_low_flagged": int(low_rent_mask.sum()),
    "household_size_vs_memberfields_flagged": n_hh_flag,
    "ward_no_out_of_range_flagged": n_ward_flag,
    "manual_review_items_total": len(manual_review),
    "cleaning_log_entries": len(cleaning_log),
    "raw_to_clean_dictionary_entries": len(raw_to_clean_rows),
}
with open(f"{OUT_DIR}/QC_summary.json","w") as f:
    json.dump(qc, f, indent=2)

print("\n\n===== QUALITY CONTROL SUMMARY =====")
for k,v in qc.items():
    print(f"{k}: {v}")

# =====================================================================
# SECTION 15 - CODEBOOK
# =====================================================================

CB = []  # list of dicts
def cb(var, orig, question, section, vtype, level, values, missing_code, notes=""):
    CB.append({"clean_variable": var, "original_column": orig, "survey_question": question,
               "section": section, "variable_type": vtype, "measurement_level": level,
               "allowed_values_or_coding": values, "missing_value_coding": missing_code, "notes": notes})

# --- Administrative ---
cb("record_id","globalid","(system generated)","Administrative","Identifier","Nominal","UUID string","None - always present","UNIQUE record identifier, verified 713/713 unique")
cb("creation_date","CreationDa","(system generated)","Administrative","Datetime","-","Timestamp","-","")
cb("edit_date","EditDate","(system generated)","Administrative","Datetime","-","Timestamp","-","")
cb("creator","Creator","(system generated)","Administrative","Text","-","-","Blank in 713/713 records","Not usable")
cb("editor","Editor","(system generated)","Administrative","Text","-","-","Blank in ~712/713 records","Not usable")
cb("enumerator_id","Student_ID","Student ID","Administrative","Identifier","Nominal","Integer student ID (recoded E01-E35 in the public data)","None","NOT a respondent ID - identifies the enumerator/data collector (35 distinct values across 713 records)")

# --- Address / respondent ---
cb("respondent_name_raw / respondent_name_english","name_of_th","Name of the respondent","Introduction & Address","Text","Nominal","Free text","Blank = respondent declined to disclose (per questionnaire instruction)","13 Bangla names transliterated to Latin script; raw retained")
cb("respondent_phone / respondent_phone_flag","cell_phone","Cell phone number of the respondent","Introduction & Address","Numeric/Text","Nominal","BD mobile number","0 recoded to missing (=declined, per questionnaire instruction)","9 numbers flagged non-standard length, NOT corrected")
cb("ward_no / ward_no_flag","Ward_no","Ward no","Introduction & Address","Numeric","Nominal/ID","1-31 (Khulna City Corporation wards)","None","")
cb("road_name_raw / road_name_english","road_no_na","Road no/name","Introduction & Address","Text","Nominal","Free text","Rare blanks","60 Bangla-script values transliterated; a few residual items flagged for manual review if not in dictionary")
cb("house_no_raw / house_no_english","house_no_n","House no/name","Introduction & Address","Text","Nominal","Free text","Blank/whitespace-only recoded to missing","30 Bangla values transliterated; 1 value (value redacted) uncertain, flagged")

# --- Rent / agreement ---
cb("rental_agreement","field_78","বাসার ভাড়ার জন্য কোন দলিল করেছিলেন?","House Characteristics 1","Categorical","Nominal","Yes - formal deed made / Renting through verbal agreement / Formal deed not possible","None","Bangla->English translated")
cb("monthly_rent_bdt / monthly_rent_flag","house_rent","House rent (BDT/per month)","House Characteristics 1","Numeric","Ratio","BDT/month","None","3 values <500 BDT flagged as suspicious, NOT altered")
cb("rent_satisfaction / rent_satisfaction_score","field_62","এই বাসা ভাড়াতে আপনি কতটা সন্তুষ্ট?","House Characteristics 2","Ordinal (Likert-style)","Ordinal","Severely Dissatisfied(1)...Strongly Satisfied(5)","None","'Satistied' spelling corrected to 'Satisfied'")
cb("desired_rent_bdt","field_41","বাসা ভাড়াটা কত হলে আপনার সুবিধা হয়?","House Characteristics 2","Numeric","Ratio","BDT/month","None","'Desired/affordable' rent, distinct from actual rent")

# --- Construction ---
for c,orig in [("roof_material","Roof_mater"),("wall_material","Wall_mater"),("floor_material","Floor_mate")]:
    cb(c, orig, "Construction Material of the house", "House Characteristics 2","Categorical","Nominal","Concrete/Brick, Tin/Metal, Wood/Natural, Plastic","None","Spelling standardized (Concreet->Concrete, trailing underscore removed)")
cb("building_age / building_age_score","approximat","Approximate age of the building","House Characteristics 2","Ordinal","Ordinal","Less than 5 yrs(1)...More than 20 yrs(5); Don't Know=no score","Don't Know is a valid category, not missing","Survey123 choice-code prefix stripped")
cb("residence_duration / residence_duration_score","how_long_a","How long are you staying at the current house?","House Characteristics 1","Ordinal","Ordinal","Less than a year(1)...more than 5 years(6)","None","")

# --- Rent increase / house changes ---
cb("rent_increase_raw / rent_increase_english / rent_increase_* (9 binary dummies)","field_80","বাসার ভাড়া বৃদ্ধি সংক্রান্ত (multi-select)","House Characteristics 1","Multi-select -> binary","Nominal (each dummy)","1=selected,0=not selected, per category","Blank = not answered","9 categories decoded: none / every_year / every_two_years / sudden_no_reason / excessive / per_deed / evict_threat / dont_know / other_selected")
cb("rent_increase_other_specify","field_80_o","Other - please specify (rent increase)","House Characteristics 1","Text","Nominal","Free text","Blank/whitespace = not applicable","9 Bangla free-text responses translated")
cb("house_changes_5yr / house_changes_5yr_numeric","House_chan","How many times did you change your house in the last 5 years?","House Characteristics 1","Categorical/Numeric","Ordinal","0,1,2,3,4,5,other","None","'other' kept categorical, not coerced to a number")
cb("house_changes_5yr_other_specify","House_ch_1","Please specify","House Characteristics 1","Text","Nominal","Free text","Blank = not applicable","")

# --- Floors / units ---
cb("num_floors_building / num_floors_building_numeric","field_81","How many floors are there in the house where you are living?","House Characteristics 1","Categorical/Numeric","Ordinal","One(1)...Eight(8), other","None","'other' kept categorical + separate specify field")
cb("num_floors_other_specify","field_81_o","Other (num floors) - please specify","House Characteristics 1","Text","Nominal","Free text","Blank = not applicable","A few obvious typos standardized (Groud->Ground); Bangla text translated")
cb("floor_of_residence / floor_of_residence_score","floor_wher","Floor, where the housing unit is located","House Characteristics 1","Ordinal","Ordinal","Ground floor(0)...Eighth(8)","None","")
cb("units_per_floor","how_many_r","How many RENTED apartments are there in that floor?","House Characteristics 1","Numeric","Ratio","1-6","None","")
cb("owner_residence_location","where_does","Where does the owner of the housing unit live?","House Characteristics 1","Categorical","Nominal","Same floor / Different floor-same building / Not in the building / No owner-Govt owned / I do not know","None","")

# --- Rooms / toilet / kitchen ---
cb("num_bedrooms / num_bedrooms_numeric","number_of_","Number of bedrooms in the housing unit","House Characteristics 2","Categorical/Numeric","Ordinal","One(1)...Five(5)","None","")
cb("num_balconies / num_balconies_numeric","number_of1","Number of Balconies in the housing unit","House Characteristics 2","Categorical/Numeric","Ordinal","None(0)...Four(4)","None","")
cb("floor_area_sqft / floor_area_flag","approxim_1","Approximate area of the housing unit (sq.ft.)","House Characteristics 2","Numeric","Ratio","sq.ft.","0 flagged as likely non-response default, NOT changed","199/713 = 0, suspicious")
cb("toilet_washroom_separated","are_toilet","Are toilet and washroom separated in the house?","House Characteristics 2","Categorical","Nominal","Yes/No","None","")
cb("num_toilets / num_toilets_numeric","number_o_1","Number of Toilets/washrooms in the housing unit","House Characteristics 2","Categorical/Numeric","Ordinal","One(1)...Four(4), Shared","'Shared' kept categorical, no numeric score","")
cb("toilet_quality_raw / toilet_quality_english / toilet_quality_* (7 binary dummies)","Toilet_qua","Quality of the Toilets/washrooms","House Characteristics 2","Multi-select -> binary","Nominal (each dummy)","1=selected,0=not","Blank = not answered","7 categories: very_good/shared_by_all/poor_ventilation/not_spacious/poor_drainage/not_clean/other_selected")
cb("toilet_quality_other_comment","field_52_o","Please provide additional comments (toilet)","House Characteristics 2","Text","Nominal","Free text","Blank = none provided","")
cb("kitchen_type","Other_comm","Type of kitchen available in the house","House Characteristics 2","Categorical","Nominal","Dedicated/Shared","None","")
cb("drinking_water_location","is_the_dri","Is the drinking water source in the house?","House Characteristics 2","Categorical","Nominal","Inside House/Outside House","None","")

# --- Services ---
SERVICE_QUESTIONS = {
    "wasa_water_quality":"WASA water quality","tubewell_water_quality":"Tubewell Water quality",
    "wastewater_drainage_quality":"wastewater disposal/Drainage facilities","waste_disposal_quality":"Waste disposal",
    "electricity_quality":"Electricity","internet_quality":"Internet connection","elevator_quality":"Elevator/Lift",
    "parking_quality":"Parking facility","security_quality":"Security System/CC camera/Watchman",
}
SERVICE_ORIG = dict(SERVICE_COLS)
inv_service = {v:k for k,v in SERVICE_ORIG.items()}
for clean_col, qtext in SERVICE_QUESTIONS.items():
    cb(f"{clean_col} / {clean_col}_score", inv_service[clean_col], qtext, "Availability of Services","Ordinal","Ordinal",
       "Not Available(no score)/Very Poor(1)/Poor(2)/Neutral(3)/Good(4)/Very Good(5)","'Not Available' is a valid category, never scored 1-5","Capitalization standardized")

# --- Distance ---
DIST_QUESTIONS = {
    "distance_tubewell_water":"Tubewell or Water supply","distance_major_road":"Major road","distance_cbd":"CBD (Dak Banglow area)",
    "distance_bazaar":"Bazzar","distance_school":"Schools/educational institutes","distance_hospital":"Hospital",
    "distance_employment":"Employment location/office","distance_bus_terminal":"Bus terminal",
}
DIST_ORIG = dict(DIST_COLS)
inv_dist = {v:k for k,v in DIST_ORIG.items()}
for clean_col, qtext in DIST_QUESTIONS.items():
    cb(f"{clean_col} / {clean_col}_score", inv_dist[clean_col], f"Approximate distance of the house from - {qtext}","Distance","Ordinal","Ordinal",
       "Less than 1km(1)...more than 5km(6); Not Applicable=no score","'Not Applicable' is a valid category","")

# --- Satisfaction / perception ---
cb("house_satisfaction / house_satisfaction_score","being_a_re","Being a resident, how satisfied are you of the house?","Perception","Ordinal (Likert-style)","Ordinal","Severely Dissatisfied(1)...Very Satisfied(5)","None","1 value ('choice_5') inferred as 'Very Satisfied' by elimination - flagged, moderate confidence")
for raw_col, clean_col, qtext in LIVING_ENV_COLS:
    cb(f"{clean_col} / {clean_col}_score / {clean_col}_quality_reverse", raw_col, qtext, "Perception about the living environment","Likert","Ordinal",
       "Strongly Disagree(1)...Strongly Agree(5)","None","NEGATIVELY WORDED - agreement = worse perception. _quality_reverse (6-score) is Claude's derived convenience variable, clearly separate from original")
for raw_col, clean_col, qtext, direction in AREA_COLS:
    cb(f"{clean_col} / {clean_col}_score", raw_col, qtext, "Perception about the area","Likert","Ordinal",
       "Strongly Disagree(1)...Strongly Agree(5)","None", f"Wording direction: {direction}. No auto reverse-coding applied (mixed-valence battery)")

# --- Household composition ---
cb("household_size","how_many_p","How many people are living in the housing unit?","Characteristics of the Household","Numeric","Ratio","Integer >=1","None","")
for raw_col, clean_col in AGE_COLS:
    cb(f"{clean_col} / {clean_col}_score", raw_col, f"Age of Household member ({clean_col})","Household Members","Ordinal","Ordinal",
       "Not Applicable(no score)/Less than 10(1).../60+(7)","'Not Applicable' valid for unused member slots","")
for raw_col, clean_col in EDU_COLS:
    cb(f"{clean_col} / {clean_col}_score", raw_col, f"Education of Household member ({clean_col})","Household Members","Ordinal","Ordinal",
       "Not Applicable(no score)/Illiterate(0).../More than 16yrs(5)","'Not Applicable' valid","")
cb("num_income_earners / num_income_earners_numeric","how_many_i","How many income earning members are there in the housing unit?","Household Members","Categorical/Numeric","Ordinal","One/Two/Three/Other","None","'Other' triggered by disability clause per questionnaire note")
cb("num_income_earners_other_specify","field_58_o","(Other - specify, income earners)","Household Members","Text","Nominal","Free text","Blank = not applicable","")
for raw_col, clean_col in INCOME_COLS:
    cb(f"{clean_col} / {clean_col}_score", raw_col, f"Income of household member ({clean_col}), BDT/month","Household Members","Ordinal (categorical, NOT numeric BDT)","Ordinal",
       "Not Applicable(no score)/No income(0)/Less than 20K(1).../More than 80K(8)","'Not Applicable' and 'No income' both valid, distinct categories","Per Part 7/10: kept categorical, never converted to a literal BDT number")
for raw_col, clean_col in PROF_COLS:
    cb(clean_col, raw_col, f"Profession of household member ({clean_col})","Household Members","Categorical","Nominal",
       "Government Employee / Non-government-Semi-government Employee / Self-employed-Business / Informal-Small Business / Day Labour-Seasonal Employee / Not Applicable","'Not Applicable' valid","Wording standardized per questionnaire")
cb("additional_comments","additional","Additional comments (if any)","Household Members","Text","Nominal","Free text","Blank = none given","")

# --- QC / flag columns (auto-generated, not from questionnaire) ---
cb("duplicate_group_flag","(derived)","-","QC","Flag","Nominal","Unique / Possible duplicate group N","-","See Duplicate_QC_Report.csv")
cb("household_size_vs_agefields_flag","(derived)","-","QC","Flag","Nominal","Consistent / mismatch note","-","Logical consistency check, Part 21")
cb("ward_no_flag","(derived)","-","QC","Flag","Nominal","Valid range (1-31) / Outside expected range","-","")

codebook_df = pd.DataFrame(CB)
codebook_df.to_csv(f"{OUT_DIR}/Codebook.csv", index=False)
print("\nCodebook entries:", len(codebook_df))
