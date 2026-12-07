# VaaniEdge  — Offline Multilingual Voice Form Assistant

<img width="2906" height="1662" alt="image" src="https://github.com/user-attachments/assets/005cb771-afd0-4801-8c3f-2f58df9ef187" />


An **offline-first, privacy-preserving voice & regional-text form filling studio** engineered for low-connectivity rural banking across **5 Indian languages** (`Kannada`, `Hindi`, `Telugu`, `Tamil`, `Malayalam`).

## Highlights & Measured Edge Benchmarks
- **ARM QNNPACK INT8 Quantization (`pipelines/translator_int8.py`):** Quantized `ai4bharat/indictrans2-indic-en-dist-200M` to INT8, cutting disk footprint by **51.0%** (`913.0 MB → 447.2 MB`), reducing runtime RSS memory delta by **81.7%** (`+802.9 MB → +146.8 MB`), and accelerating cold-start load time **5.5×** (`3.5s → 0.63s`).
- **Live 16 kHz Browser Microphone + Multi-Sentence ASR (`pipelines/asr.py`):** Captures lossless 16 kHz PCM `.wav` directly in the browser via Web Audio API and transcribes multi-sentence regional speech offline using `openai/whisper-small`.
- **Hybrid Entity Extraction & PII Masking (`pipelines/field_filler.py`):** Extracts structured crop-loan JSON (`land_area_acres`, `loan_amount_inr`, `survey_number`, `crops`) with per-field confidence scoring and automatic Aadhaar masking (`XXXX-XXXX-9012`).
- **Native Regional TTS Confirmation (`pipelines/tts.py`):** Converts extracted values back into native script words across all 5 languages and synthesizes offline voice confirmation via Meta `facebook/mms-tts-*`.
- **Encrypted SQLite WAL Outbox & Idempotent Sync (`storage/outbox.py`, `api/server.py`):** Encrypts queued submissions at rest with AES-256 (Fernet), retries failed network syncs with exponential backoff, deduplicates retries via `UNIQUE` UUIDv4 `idempotency_key` constraints in FastAPI, and auto-wipes local storage upon server ACK.

## Quickstart
```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python benchmarks/save_and_eval_int8.py   # Exports INT8 checkpoint & runs RAM/latency benchmark
uvicorn app:app --host 127.0.0.1 --port 8000
```
