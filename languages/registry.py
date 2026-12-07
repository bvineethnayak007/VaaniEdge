SUPPORTED_LANGUAGES = {
    "kn": {
        "name": "Kannada",
        "indictrans_code": "kan_Knda",
        "asr_code": "kn",
        "tts_model": "facebook/mms-tts-kan",
        "confirm_template": "ನೀವು ನಮೂದಿಸಿದ ವಿವರಗಳು: {summary}. ಇದು ಸರಿಯಾಗಿದೆಯೇ?",
    },
    "hi": {
        "name": "Hindi",
        "indictrans_code": "hin_Deva",
        "asr_code": "hi",
        "tts_model": "facebook/mms-tts-hin",
        "confirm_template": "आपके द्वारा दर्ज विवरण: {summary}. क्या यह सही है?",
    },
    "te": {
        "name": "Telugu",
        "indictrans_code": "tel_Telu",
        "asr_code": "te",
        "tts_model": "facebook/mms-tts-tel",
        "confirm_template": "మీరు నమోదు చేసిన వివరాలు: {summary}. ఇది సరైనదేనా?",
    },
    "ta": {
        "name": "Tamil",
        "indictrans_code": "tam_Taml",
        "asr_code": "ta",
        "tts_model": "facebook/mms-tts-tam",
        "confirm_template": "நீங்கள் உள்ளிட்ட விவரங்கள்: {summary}. இது சரியானதா?",
    },
    "ml": {
        "name": "Malayalam",
        "indictrans_code": "mal_Mlym",
        "asr_code": "ml",
        "tts_model": "facebook/mms-tts-mal",
        "confirm_template": "നിങ്ങൾ നൽകിയ വിവരങ്ങൾ: {summary}. ഇത് ശരിയാണോ?",
    },
}

def get_language_config(lang_code: str) -> dict:
    lang = SUPPORTED_LANGUAGES.get(lang_code.lower())
    if not lang:
        raise ValueError(f"Unsupported language code: '{lang_code}'. Available: {list(SUPPORTED_LANGUAGES.keys())}")
    return lang
