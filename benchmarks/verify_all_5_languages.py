import os, sys, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from languages.registry import SUPPORTED_LANGUAGES
from pipelines.translator_int8 import QuantizedIndicTranslator
from pipelines.field_filler import extract_form_fields
from pipelines.tts import synthesize_confirmation
from storage.outbox import EncryptedOfflineOutbox

TEST_CASES = [
    ("kn", "ನನ್ನ ಜಮೀನು ಎರಡೂವರೆ ಎಕರೆ ಇದೆ, ಭತ್ತ ಬೆಳೆದಿದ್ದೇನೆ, ಐವತ್ತು ಸಾವಿರ ರೂಪಾಯಿ ಸಾಲ ಬೇಕು"),
    ("hi", "मेरी जमीन ढाई एकड़ है और मुझे पचास हजार रुपये का फसल ऋण चाहिए, आधार 1234 5678 9012"),
    ("te", "నా భూమి రెండున్నర ఎకరాలు ఉంది మరియు నేను వరి పండిస్తున్నాను, సర్వే నంబర్ 42/3"),
    ("ta", "என் நிலம் இரண்டரை ஏக்கர் உள்ளது, எனக்கு ஐம்பதாயிரம் ரூபாய் பயிர்க் கடன் வேண்டும்"),
    ("ml", "എനിക്ക് രണ്ടര ഏക്കർ ഭൂമിയുണ്ട്, നെല്ലാണ് കൃഷി ചെയ്യുന്നത്"),
]

def main():
    print("=== STEP 1: Loading INT8 QNNPACK Translator ===")
    t0 = time.perf_counter()
    translator = QuantizedIndicTranslator()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s\n")

    outbox = EncryptedOfflineOutbox(db_path="storage/verify_5lang.db")
    os.makedirs("storage/tts_samples", exist_ok=True)

    for idx, (lang, native_text) in enumerate(TEST_CASES, 1):
        lang_name = SUPPORTED_LANGUAGES[lang]["name"]
        print(f"--- [{idx}/5] Testing {lang_name} ({lang.upper()}) ---")
        s = time.perf_counter()
        english = translator.translate(native_text, lang)
        ms = (time.perf_counter() - s) * 1000
        print(f"  1. Native Input  : {native_text}")
        print(f"  2. INT8 English  : {english} ({ms:.1f} ms)")

        structured = extract_form_fields(english, lang)
        print(f"  3. Extracted JSON: {structured['extracted_fields']}")
        assert len(structured["extracted_fields"]) > 0, f"No fields extracted for {lang}"

        wav_out = f"storage/tts_samples/confirm_{lang}.wav"
        synthesize_confirmation(lang, structured["extracted_fields"], wav_out)
        assert os.path.exists(wav_out) and os.path.getsize(wav_out) > 1000
        print(f"  4. TTS Read-Back : Saved {wav_out} ({os.path.getsize(wav_out)//1024} KB)")

        key = outbox.enqueue_submission(structured)
        print(f"  5. AES Outbox    : Queued safely (key={key[:8]}...)\n")

    assert outbox.pending_count() == 5
    print(f"ALL 5 LANGUAGES VERIFIED END-TO-END! ({outbox.pending_count()} encrypted payloads queued)")
    os.remove("storage/verify_5lang.db")

if __name__ == "__main__":
    main()
