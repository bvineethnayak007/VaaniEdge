import re
from typing import Dict, Any, Optional, Tuple

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40,
    "forty-two": 42, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}

MULTIPLIERS = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000}

CROP_LEXICON = {
    "rice": "Paddy / Rice",
    "paddy": "Paddy / Rice",
    "ragi": "Finger Millet (Ragi)",
    "sugarcane": "Sugarcane",
    "cotton": "Cotton",
    "maize": "Maize",
    "wheat": "Wheat",
    "jowar": "Sorghum (Jowar)",
    "turmeric": "Turmeric",
    "coffee": "Coffee",
    "arecanut": "Arecanut",
}

def parse_land_area(text: str) -> Tuple[Optional[float], float]:
    t = text.lower()
    m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:acres?|acre)", t)
    if m_num:
        return float(m_num.group(1)), 0.98
    m_half = re.search(r"\b([a-z-]+)\s+and\s+a\s+half\s+(?:acres?|acre)", t)
    if m_half and m_half.group(1) in WORD_NUMBERS:
        return WORD_NUMBERS[m_half.group(1)] + 0.5, 0.95
    m_word = re.search(r"\b([a-z-]+)\s+(?:acres?|acre)", t)
    if m_word and m_word.group(1) in WORD_NUMBERS:
        return float(WORD_NUMBERS[m_word.group(1)]), 0.92
    return None, 0.0

def parse_loan_amount(text: str) -> Tuple[Optional[int], float]:
    t = text.lower()
    m_dig = re.search(r"(\d+(?:\.\d+)?)\s*(thousand|lakh|lakhs|hundred)\b", t)
    if m_dig:
        return int(float(m_dig.group(1)) * MULTIPLIERS[m_dig.group(2)]), 0.97
    m_word = re.search(r"\b([a-z-]+)\s+(thousand|lakh|lakhs|hundred)\b", t)
    if m_word and m_word.group(1) in WORD_NUMBERS:
        return int(WORD_NUMBERS[m_word.group(1)] * MULTIPLIERS[m_word.group(2)]), 0.94
    m_raw = re.search(r"\b(\d{4,7})\s*(?:rupees|rs|inr|loan)", t)
    if m_raw:
        return int(m_raw.group(1)), 0.96
    return None, 0.0

def parse_survey_number(text: str) -> Tuple[Optional[str], float]:
    t = text.lower()
    m = re.search(r"survey\s*(?:no\.?|number)?\s*(\d+(?:\s*(?:/|by)\s*\d+)?)", t)
    if m:
        return re.sub(r"\s*by\s*", "/", m.group(1)).replace(" ", ""), 0.95
    return None, 0.0

def parse_crops(text: str) -> Tuple[list, float]:
    t = text.lower()
    found = []
    for kw, canon in CROP_LEXICON.items():
        if re.search(rf"\b{re.escape(kw)}\b", t) and canon not in found:
            found.append(canon)
    return (found, 0.96) if found else ([], 0.0)

def mask_aadhaar(text: str) -> Optional[str]:
    m = re.search(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b", text)
    return f"XXXX-XXXX-{m.group(3)}" if m else None

def extract_form_fields(translated_english: str, source_lang: str) -> Dict[str, Any]:
    fields, confidences = {}, {}
    land, lc = parse_land_area(translated_english)
    loan, loc = parse_loan_amount(translated_english)
    survey, sc = parse_survey_number(translated_english)
    crops, cc = parse_crops(translated_english)
    aadhaar = mask_aadhaar(translated_english)

    if land is not None:
        fields["land_area_acres"], confidences["land_area_acres"] = land, lc
    if loan is not None:
        fields["loan_amount_inr"], confidences["loan_amount_inr"] = loan, loc
    if survey is not None:
        fields["survey_number"], confidences["survey_number"] = survey, sc
    if crops:
        fields["crops"], confidences["crops"] = crops, cc
    if aadhaar:
        fields["aadhaar_masked"], confidences["aadhaar_masked"] = aadhaar, 0.99

    needs_review = any(c < 0.85 for c in confidences.values()) or len(fields) == 0
    return {
        "source_lang": source_lang,
        "english_transcript": translated_english,
        "extracted_fields": fields,
        "field_confidence": confidences,
        "needs_human_review": needs_review,
    }
