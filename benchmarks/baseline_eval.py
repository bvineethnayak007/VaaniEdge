import os
import sys
import time
import psutil
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from languages.registry import get_language_config

MODEL_NAME = "ai4bharat/indictrans2-indic-en-dist-200M"
TGT_LANG = "eng_Latn"

SAMPLE_FORM_INPUTS = [
    ("kn", "ನನ್ನ ಜಮೀನು ಎರಡೂವರೆ ಎಕರೆ ಇದೆ"),
    ("hi", "मेरी जमीन ढाई एकड़ है और मुझे पचास हजार रुपये का फसल ऋण चाहिए"),
    ("te", "నా భూమి రెండున్నర ఎకరాలు ఉంది మరియు నేను వరి పండిస్తున్నాను"),
    ("ta", "என் நிலம் இரண்டரை ஏக்கர் உள்ளது, எனக்கு பயிர்க் கடன் வேண்டும்"),
    ("ml", "എനിക്ക് രണ്ടര ഏക്കർ ഭൂമിയുണ്ട്, നെല്ലാണ് കൃഷി ചെയ്യുന്നത്"),
]

def get_rss_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def main():
    device = "cpu"
    mem_before = get_rss_mb()
    t0 = time.perf_counter()

    print(f"Loading {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()
    ip = IndicProcessor(inference=True)

    load_time_s = time.perf_counter() - t0
    latencies_ms = []

    print("\n--- 5-Language Translation Results ---")
    for lang_key, text in SAMPLE_FORM_INPUTS:
        lang_cfg = get_language_config(lang_key)
        src_lang = lang_cfg["indictrans_code"]
        start = time.perf_counter()

        batch = ip.preprocess_batch([text], src_lang=src_lang, tgt_lang=TGT_LANG)
        inputs = tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=128,
                num_beams=1,
            )

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        output = ip.postprocess_batch(decoded, lang=TGT_LANG)[0]

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)
        print(f"[{lang_cfg['name']} | {lang_key}] {text}\n  -> {output} ({elapsed_ms:.1f} ms)\n")

    peak_mem = get_rss_mb()
    avg_latency = sum(latencies_ms) / len(latencies_ms)

    print("=== FP32 5-LANGUAGE BASELINE METRICS ===")
    print(f"Cold-start load time : {load_time_s:.2f} s")
    print(f"Baseline RSS memory  : {mem_before:.1f} MB -> {peak_mem:.1f} MB (Delta: +{peak_mem - mem_before:.1f} MB)")
    print(f"Avg sentence latency : {avg_latency:.1f} ms across {len(SAMPLE_FORM_INPUTS)} languages")

if __name__ == "__main__":
    main()
