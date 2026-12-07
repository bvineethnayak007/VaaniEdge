import os, sys, soundfile as sf, numpy as np
from transformers import pipeline

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from languages.registry import get_language_config

class OfflineIndicASR:
    def __init__(self, model_id: str = "openai/whisper-small"):
        self.model_id = model_id
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            print(f"Loading offline ASR model ({self.model_id})...")
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                chunk_length_s=30,
                device="cpu",
            )

    def transcribe(self, audio_path: str, lang_code: str) -> str:
        cfg = get_language_config(lang_code)
        self._load()
        speech, sr = sf.read(audio_path, dtype="float32")
        if speech.ndim > 1:
            speech = speech.mean(axis=1)
        result = self._pipe(
            {"raw": speech, "sampling_rate": sr},
            generate_kwargs={"language": cfg["name"].lower(), "task": "transcribe"},
        )
        return result["text"].strip()
