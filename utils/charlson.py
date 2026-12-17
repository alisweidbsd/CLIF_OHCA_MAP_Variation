"""Comorbidities (notebook 02): manual Charlson Comorbidity Index and six extra flags.

From the original pipeline (python/02_comorbidities.py, 2026-11-05): Quan et al. 2005 ICD-10-CM /
ICD-9-CM prefix maps and weights, implemented by hand because the comorbidipy package scored some
acute MI codes as 0 (docs: known issue #3). The more severe category supersedes its milder
counterpart (diabetes, liver disease, cancer). Codes are matched as prefixes after removing dots
(kit: and spaces) and upper-casing. An encounter with no matching code scores 0.

Present on admission only (study decision 2026-12-10): a code counts only with poa_present = 1, so a
complication of the stay (e.g. shock liver) is not a baseline comorbidity in Table 1 or in the
landmark Cox adjustment. The original analysis used every discharge code.
"""

from __future__ import annotations

import pandas as pd

from utils.cohort import clean_codes

# Quan et al. 2005 ICD-10-CM mapping (condition: list of code prefixes)
CHARLSON_ICD10_MAP = {
    "mi":        ["I21", "I22", "I252"],
    "chf":       ["I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428", "I429", "I43", "I50", "P290"],
    "pvd":       ["I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558", "K559", "Z958", "Z959"],
    "cevd":      ["G45", "G46", "H340", "H341", "H342", "I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
    "dementia":  ["F00", "F01", "F02", "F03", "F051", "G30", "G311"],
    "copd":      ["I278", "I279", "J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47", "J60", "J61", "J62", "J63", "J64", "J65", "J66", "J67", "J684", "J701", "J703"],
    "rheumd":    ["M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"],
    "pud":       ["K25", "K26", "K27", "K28"],
    "mld":       ["B18", "K700", "K701", "K702", "K703", "K709", "K713", "K714", "K715", "K717", "K73", "K74", "K760", "K762", "K763", "K764", "K768", "K769", "Z944"],
    "diab":      ["E100", "E101", "E106", "E108", "E109", "E110", "E111", "E116", "E118", "E119", "E120", "E121", "E126", "E128", "E129",
                  "E130", "E131", "E136", "E138", "E139", "E140", "E141", "E146", "E148", "E149"],
    "diabwc":    ["E102", "E103", "E104", "E105", "E107", "E112", "E113", "E114", "E115", "E117",
                  "E122", "E123", "E124", "E125", "E127", "E132", "E133", "E134", "E135", "E137",
                  "E142", "E143", "E144", "E145", "E147"],
    "hp":        ["G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832", "G833", "G834", "G839"],
    "rend":      ["I120", "I131", "N032", "N033", "N034", "N035", "N036", "N037", "N052", "N053", "N054", "N055", "N056", "N057",
                  "N18", "N19", "N250", "Z490", "Z491", "Z492", "Z940", "Z992"],
    "canc":      ["C0", "C1", "C2", "C30", "C31", "C32", "C33", "C34", "C37", "C38", "C39", "C40", "C41",
                  "C43", "C45", "C46", "C47", "C48", "C49", "C50", "C51", "C52", "C53", "C54", "C55", "C56",
                  "C57", "C58", "C60", "C61", "C62", "C63", "C64", "C65", "C66", "C67", "C68", "C69", "C70",
                  "C71", "C72", "C73", "C74", "C75", "C76", "C81", "C82", "C83", "C84", "C85", "C88", "C90", "C91", "C92", "C93", "C94", "C95", "C96", "C97"],
    "msld":      ["I850", "I859", "I864", "I982", "K704", "K711", "K721", "K729", "K765", "K766", "K767"],
    "metacanc":  ["C77", "C78", "C79", "C80"],
    "aids":      ["B20", "B21", "B22", "B24"],
}

CHARLSON_ICD9_MAP = {
    "mi":        ["410", "412"],
    "chf":       ["39891", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491", "40493", "4254", "4255", "4256", "4257", "4258", "4259", "428"],
    "pvd":       ["0930", "4373", "440", "441", "4431", "4432", "4433", "4434", "4435", "4436", "4437", "4438", "4439", "4471", "5571", "5579", "V434"],
    "cevd":      ["36234", "430", "431", "432", "433", "434", "435", "436", "437", "438"],
    "dementia":  ["290", "2941", "3312"],
    "copd":      ["4168", "4169", "490", "491", "492", "493", "494", "495", "496", "500", "501", "502", "503", "504", "505", "5064", "5081", "5088"],
    "rheumd":    ["4465", "7100", "7101", "7102", "7103", "7104", "7140", "7141", "7142", "7148", "725"],
    "pud":       ["531", "532", "533", "534"],
    "mld":       ["07022", "07023", "07032", "07033", "07044", "07054", "0706", "0709", "570", "571", "5733", "5734", "5738", "5739", "V427"],
    "diab":      ["2500", "2501", "2502", "2503", "2508", "2509"],
    "diabwc":    ["2504", "2505", "2506", "2507"],
    "hp":        ["3341", "342", "343", "3440", "3441", "3442", "3443", "3444", "3445", "3446", "3449"],
    "rend":      ["40301", "40311", "40391", "40402", "40403", "40412", "40413", "40492", "40493", "582", "583", "585", "586", "5880", "V420", "V451", "V56"],
    "canc":      ["14", "15", "16", "170", "171", "172", "174", "175", "176", "179", "18", "190", "191", "192", "193", "194", "195", "200", "201", "202", "203", "204", "205", "206", "207", "208"],
    "msld":      ["4560", "4561", "4562", "5722", "5723", "5724", "5725", "5726", "5727", "5728"],
    "metacanc":  ["196", "197", "198", "199"],
    "aids":      ["042", "043", "044"],
}

CHARLSON_WEIGHTS = {
    "mi": 1, "chf": 1, "pvd": 1, "cevd": 1, "dementia": 1, "copd": 1,
    "rheumd": 1, "pud": 1, "mld": 1, "diab": 1,
    "diabwc": 2, "hp": 2, "rend": 2, "canc": 2,
    "msld": 3, "metacanc": 6, "aids": 6,
}

# Additional comorbidities not part of Charlson, selected based on prior OHCA
# literature (see README references)
ADDITIONAL_ICD10_MAP = {
    "hypertension":   ["I10", "I11", "I12", "I13", "I15"],
    "hyperlipidemia": ["E78"],
    "cad":            ["I20", "I25"],
    "afib":           ["I48"],
}
ADDITIONAL_ICD9_MAP = {
    "hypertension":   ["401", "402", "403", "404", "405"],
    "hyperlipidemia": ["272"],
    "cad":            ["414"],
    "afib":           ["4273"],
}


CHARLSON_FLAGS = list(CHARLSON_WEIGHTS)
EXTRA_FLAGS = ["hypertension", "hyperlipidemia", "cad", "afib"]


def match_category(code: str, mapping: dict) -> str | None:
    for category, prefixes in mapping.items():
        if any(code.startswith(p) for p in prefixes):
            return category
    return None


POA_YES = ("1", "y", "yes", "true")   # poa_present is 0/1 in CLIF 2.1; text forms accepted too
POA_WARN_SHARE = 0.5                   # notebook 02 warns when fewer cohort codes have poa_present filled in


def poa_yes(values: pd.Series) -> pd.Series:
    """True where poa_present says 'present on admission' (1, 1.0, 'Y', 'yes', 'true')."""
    as_number = (pd.to_numeric(values, errors="coerce") == 1).fillna(False)
    as_text = values.astype("string").str.strip().str.lower().isin(POA_YES).fillna(False)
    return (as_number | as_text).astype(bool)


def poa_recorded_share(hospital_diagnosis: pd.DataFrame) -> float | None:
    """Share of ICD-10-CM / ICD-9-CM diagnosis rows with poa_present filled in (None if no rows)."""
    icd = hospital_diagnosis[hospital_diagnosis["diagnosis_code_format"].isin(["ICD10CM", "ICD9CM"])]
    return float(icd["poa_present"].notna().mean()) if len(icd) else None


def prep_diagnoses(hospital_diagnosis: pd.DataFrame, cohort_ids) -> pd.DataFrame:
    """Cohort diagnosis codes present on admission, as (id, code, icd_version). Kit changes: codes
    lose spaces as well as dots; codes in any other format than ICD10CM / ICD9CM are left out (they
    used to be matched against the ICD-9 prefixes); only codes with poa_present = 1 count."""
    dx = hospital_diagnosis[hospital_diagnosis["encounter_id"].astype(str).isin(set(map(str, cohort_ids)))].copy()
    dx["icd_version"] = dx["diagnosis_code_format"].map({"ICD10CM": 10, "ICD9CM": 9})
    dx = dx[dx["icd_version"].notna() & poa_yes(dx["poa_present"])]
    dx = dx.rename(columns={"encounter_id": "id", "diagnosis_code": "code"})[["id", "code", "icd_version"]]
    dx["id"] = dx["id"].astype(str)
    dx["code"] = clean_codes(dx["code"])
    return dx


def compute_charlson(dx: pd.DataFrame) -> pd.DataFrame:
    """One row per encounter with >= 1 matching code: 0/1 per Charlson category and the score."""
    cat = [match_category(c, CHARLSON_ICD10_MAP if v == 10 else CHARLSON_ICD9_MAP)
           for c, v in zip(dx["code"], dx["icd_version"])]
    matched = dx.assign(charlson_category=cat).dropna(subset=["charlson_category"])
    if matched.empty:
        return pd.DataFrame(columns=["encounter_id", "comorbidity_score_manual", *CHARLSON_FLAGS])
    flags = matched.groupby(["id", "charlson_category"]).size().unstack(fill_value=0).gt(0).astype(int)
    for c in CHARLSON_WEIGHTS:
        if c not in flags.columns:
            flags[c] = 0
    # assign0 logic: the more severe category supersedes its less severe counterpart
    flags.loc[flags["diabwc"] == 1, "diab"] = 0
    flags.loc[flags["msld"] == 1, "mld"] = 0
    flags.loc[flags["metacanc"] == 1, "canc"] = 0
    flags["comorbidity_score_manual"] = sum(flags[c] * w for c, w in CHARLSON_WEIGHTS.items())
    return flags.reset_index().rename(columns={"id": "encounter_id"})


def extra_flags(dx: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"id": dx["id"].unique()})
    for c in EXTRA_FLAGS:
        m10 = (dx["icd_version"] == 10) & dx["code"].str.startswith(tuple(ADDITIONAL_ICD10_MAP[c]))
        m9 = (dx["icd_version"] == 9) & dx["code"].str.startswith(tuple(ADDITIONAL_ICD9_MAP[c]))
        out[c] = out["id"].isin(dx.loc[m10 | m9, "id"].unique()).astype(int)
    return out.rename(columns={"id": "encounter_id"})


def comorbidities(hospital_diagnosis: pd.DataFrame, cohort_ids) -> pd.DataFrame:
    """One row per cohort encounter: score, Charlson flags, extra flags and diabetes_any (0 if no code)."""
    dx = prep_diagnoses(hospital_diagnosis, cohort_ids)
    out = pd.DataFrame({"encounter_id": pd.Series(list(cohort_ids), dtype=str).unique()})
    ch = compute_charlson(dx)[["encounter_id", "comorbidity_score_manual", *CHARLSON_FLAGS]]
    out = out.merge(ch, on="encounter_id", how="left").merge(extra_flags(dx), on="encounter_id", how="left")
    cols = ["comorbidity_score_manual", *CHARLSON_FLAGS, *EXTRA_FLAGS]
    out[cols] = out[cols].fillna(0).astype(int)
    out["diabetes_any"] = ((out["diab"] == 1) | (out["diabwc"] == 1)).astype(int)
    return out
