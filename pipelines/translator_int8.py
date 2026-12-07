import os, sys, gc, re, torch
from transformers import AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from languages.registry import get_language_config

MODEL_NAME = "ai4bharat/indictrans2-indic-en-dist-200M"
INT8_PATH = "models/indictrans2_int8_full.pt"
TGT_LANG = "eng_Latn"
torch.backends.quantized.engine = "qnnpack"

def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"[।.?!;\n]+", text) if s.strip()]
    return parts if parts else [text.strip()]

class QuantizedIndicTranslator:
    def __init__(self, int8_path: str = INT8_PATH):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = torch.load(int8_path, map_location="cpu", weights_only=False)
        self.model.eval()
        gc.collect()
        self.ip = IndicProcessor(inference=True)

    def translate(self, text: str, lang_code: str) -> str:
        src_lang = get_language_config(lang_code)["indictrans_code"]
        sentences = split_sentences(text)
        batch = self.ip.preprocess_batch(sentences, src_lang=src_lang, tgt_lang=TGT_LANG)
        inputs = self.tokenizer(
            batch, truncation=True, padding="longest", return_tensors="pt", return_attention_mask=True
        )
        with torch.no_grad():
            generated = self.model.generate(**inputs, use_cache=True, max_length=128, num_beams=1)
        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        translated_list = self.ip.postprocess_batch(decoded, lang=TGT_LANG)
        return " ".join(translated_list)
