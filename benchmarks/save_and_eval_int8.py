import os, sys, gc, time, psutil, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from languages.registry import get_language_config

MODEL_NAME = "ai4bharat/indictrans2-indic-en-dist-200M"
INT8_PATH = "models/indictrans2_int8_full.pt"
TGT_LANG = "eng_Latn"
torch.backends.quantized.engine = "qnnpack"

def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def export_int8_once():
    if os.path.exists(INT8_PATH):
        return
    print("Exporting pre-quantized QNNPACK INT8 model to disk (one-time)...")
    fp32 = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, trust_remote_code=True, torch_dtype=torch.float32)
    qmodel = torch.quantization.quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(qmodel, INT8_PATH)
    del fp32, qmodel
    gc.collect()

def benchmark_saved_int8():
    export_int8_once()
    size_mb = os.path.getsize(INT8_PATH) / (1024 * 1024)
    print(f"Saved INT8 checkpoint size on disk: {size_mb:.1f} MB (vs 913.0 MB FP32)")

    mem_before = get_rss_mb()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    qmodel = torch.load(INT8_PATH, map_location="cpu", weights_only=False)
    qmodel.eval()
    gc.collect()
    ip = IndicProcessor(inference=True)

    load_s = time.perf_counter() - t0
    samples = [
        ("kn", "ನನ್ನ ಜಮೀನು ಎರಡೂವರೆ ಎಕರೆ ಇದೆ"),
        ("hi", "मेरी जमीन ढाई एकड़ है और मुझे पचास हजार रुपये का फसल ऋण चाहिए"),
        ("te", "నా భూమి రెండున్నర ఎకరాలు ఉంది మరియు నేను వరి పండిస్తున్నాను"),
        ("ta", "என் நிலம் இரண்டரை ஏக்கர் உள்ளது, எனக்கு பயிர்க் கடன் வேண்டும்"),
        ("ml", "എനിക്ക് രണ്ടര ഏക്കർ ഭൂമിയുണ്ട്, നെല്ലാണ് കൃഷി ചെയ്യുന്നത്"),
    ]
    latencies = []
    for lang, txt in samples:
        s = time.perf_counter()
        src_lang = get_language_config(lang)["indictrans_code"]
        batch = ip.preprocess_batch([txt], src_lang=src_lang, tgt_lang=TGT_LANG)
        inputs = tokenizer(batch, truncation=True, padding="longest", return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            gen = qmodel.generate(**inputs, use_cache=True, max_length=128, num_beams=1)
        out = ip.postprocess_batch(tokenizer.batch_decode(gen, skip_special_tokens=True), lang=TGT_LANG)[0]
        latencies.append((time.perf_counter() - s) * 1000)

    peak_mem = get_rss_mb()
    print("\n=== TRUE PRE-QUANTIZED INT8 RUNTIME METRICS (vs FP32: 1066.2 MB / 913 MB disk) ===")
    print(f"Checkpoint disk size : {size_mb:.1f} MB (-{(1 - size_mb/913.0)*100:.1f}% reduction)")
    print(f"Cold-start load time : {load_s:.2f} s")
    print(f"Runtime RSS memory   : {mem_before:.1f} MB -> {peak_mem:.1f} MB (Delta: +{peak_mem - mem_before:.1f} MB)")
    print(f"Avg sentence latency : {sum(latencies)/len(latencies):.1f} ms")

if __name__ == "__main__":
    benchmark_saved_int8()
