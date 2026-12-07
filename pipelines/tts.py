import os, sys, torch
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from languages.registry import get_language_config

_TTS_CACHE = {}

NATIVE_LABELS = {
    "kn": {
        "land": "ಜಮೀನು {val} ಎಕರೆ",
        "crop": "ಬೆಳೆ {val}",
        "loan": "ಸಾಲ {val} ರೂಪಾಯಿ",
        "survey": "ಸರ್ವೇ ನಂಬರ್ {val}",
        "crops_map": {"Paddy / Rice": "ಭತ್ತ", "Finger Millet (Ragi)": "ರಾಗಿ", "Sugarcane": "ಕಬ್ಬು", "Cotton": "ಹತ್ತಿ", "Maize": "ಮೆಕ್ಕೆಜೋಳ", "Wheat": "ಗೋಧಿ"},
        "digits": {"0": "ಸೊನ್ನೆ", "1": "ಒಂದು", "2": "ಎರಡು", "3": "ಮೂರು", "4": "ನಾಲ್ಕು", "5": "ಐದು", "6": "ಆರು", "7": "ಏಳು", "8": "ಎಂಟು", "9": "ಒಂಬತ್ತು", ".": "ದಶಮಾಂಶ", "/": "ಬೈ"},
    },
    "hi": {
        "land": "जमीन {val} एकड़",
        "crop": "फसल {val}",
        "loan": "ऋण {val} रुपये",
        "survey": "सर्वे नंबर {val}",
        "crops_map": {"Paddy / Rice": "धान", "Finger Millet (Ragi)": "रागी", "Sugarcane": "गन्ना", "Cotton": "कपास", "Maize": "मक्का", "Wheat": "गेहूं"},
        "digits": {"0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार", "5": "पांच", "6": "छह", "7": "सात", "8": "आठ", "9": "नौ", ".": "दशमलव", "/": "बटा"},
    },
    "te": {
        "land": "భూమి {val} ఎకరాలు",
        "crop": "పంట {val}",
        "loan": "రుణం {val} రూపాయలు",
        "survey": "సర్వే నంబర్ {val}",
        "crops_map": {"Paddy / Rice": "వరి", "Finger Millet (Ragi)": "రాగి", "Sugarcane": "చెరకు", "Cotton": "పత్తి", "Maize": "మొక్కజొన్న", "Wheat": "గోధుమ"},
        "digits": {"0": "సున్నా", "1": "ఒకటి", "2": "రెండు", "3": "మూడు", "4": "నాలుగు", "5": "ఐదు", "6": "ఆరు", "7": "ఏడు", "8": "ఎనిమిది", "9": "తొమ్మిది", ".": "పాయింట్", "/": "బై"},
    },
    "ta": {
        "land": "நிலம் {val} ஏக்கர்",
        "crop": "பயிர் {val}",
        "loan": "கடன் {val} ரூபாய்",
        "survey": "சர்வே எண் {val}",
        "crops_map": {"Paddy / Rice": "நெல்", "Finger Millet (Ragi)": "ராகி", "Sugarcane": "கரும்பு", "Cotton": "பருத்தி", "Maize": "மக்காச்சோளம்", "Wheat": "கோதுமை"},
        "digits": {"0": "பூஜ்ஜியம்", "1": "ஒன்று", "2": "இரண்டு", "3": "மூன்று", "4": "நான்கு", "5": "ஐந்து", "6": "ஆறு", "7": "ஏழு", "8": "எட்டு", "9": "ஒன்பது", ".": "புள்ளி", "/": "பை"},
    },
    "ml": {
        "land": "ഭൂമി {val} ഏക്കർ",
        "crop": "വിള {val}",
        "loan": "വായ്പ {val} രൂപ",
        "survey": "സർവേ നമ്പർ {val}",
        "crops_map": {"Paddy / Rice": "നെല്ല്", "Finger Millet (Ragi)": "റാഗി", "Sugarcane": "കരിമ്പ്", "Cotton": "പരുത്തി", "Maize": "ചോളം", "Wheat": "ഗോതമ്പ്"},
        "digits": {"0": "പൂജ്യം", "1": "ഒന്ന്", "2": "രണ്ട്", "3": "മൂന്ന്", "4": "നാല്", "5": "അഞ്ച്", "6": "ആറ്", "7": "ഏഴ്", "8": "എട്ട്", "9": "ഒൻപത്", ".": "ദശാംശം", "/": "ബൈ"},
    },
}

def _spell_native(val, digits_map: dict) -> str:
    return " ".join(digits_map.get(ch, ch) for ch in str(val))

def synthesize_confirmation(lang_code: str, extracted_fields: dict, output_wav: str = "confirm_readback.wav") -> str:
    cfg = get_language_config(lang_code)
    labels = NATIVE_LABELS[lang_code]
    model_id = cfg["tts_model"]

    if model_id not in _TTS_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        model.eval()
        _TTS_CACHE[model_id] = (tokenizer, model)

    tokenizer, model = _TTS_CACHE[model_id]
    parts = []
    if "land_area_acres" in extracted_fields:
        parts.append(labels["land"].format(val=_spell_native(extracted_fields["land_area_acres"], labels["digits"])))
    if "crops" in extracted_fields:
        native_crops = [labels["crops_map"].get(c, c) for c in extracted_fields["crops"]]
        parts.append(labels["crop"].format(val=", ".join(native_crops)))
    if "loan_amount_inr" in extracted_fields:
        parts.append(labels["loan"].format(val=_spell_native(extracted_fields["loan_amount_inr"], labels["digits"])))
    if "survey_number" in extracted_fields:
        parts.append(labels["survey"].format(val=_spell_native(extracted_fields["survey_number"], labels["digits"])))

    summary = ", ".join(parts) if parts else ""
    prompt_text = cfg["confirm_template"].format(summary=summary)
    print(f"[TTS Native Prompt | {cfg['name']}] {prompt_text}")

    inputs = tokenizer(prompt_text, return_tensors="pt")
    with torch.no_grad():
        waveform = model(**inputs).waveform.squeeze().cpu().numpy()

    sf.write(output_wav, waveform, samplerate=model.config.sampling_rate)
    return output_wav
