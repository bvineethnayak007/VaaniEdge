# VaaniEdge: Offline Multilingual Voice Form Assistant

An offline-first, privacy-preserving voice and regional-text form assistant for low-connectivity rural banking, supporting **5 Indian languages**: Kannada, Hindi, Telugu, Tamil and Malayalam.

![VaaniEdge studio UI](https://github.com/user-attachments/assets/005cb771-afd0-4801-8c3f-2f58df9ef187)

**Stack:** Python 3.11, PyTorch (QNNPACK INT8), IndicTrans2-200M, Whisper-Small, MMS-TTS, FastAPI, SQLite (WAL), Fernet encryption

> Fully offline after a one-time model download from Hugging Face.

---

## The problem

Crop-loan and similar forms in rural India are English-heavy and ask for land area, crops, survey numbers, loan amounts and Aadhaar numbers. Two things get in the way:

- **Language and literacy.** Applicants speak Kannada, Hindi, Telugu, Tamil or Malayalam and often cannot read or type English forms reliably.
- **Connectivity and hardware.** Networks drop mid-submission, which causes lost applications or duplicate entries, and field devices are low-end.

VaaniEdge lets the applicant speak in their own language, extracts the form fields on-device, reads them back in the same language for confirmation, and syncs to the bank backend safely even over a flaky network.

---

## Pipeline

```text
[1. Browser client: Web Audio 16 kHz PCM WAV, or native-script text]
        |
[2. ASR: Whisper-Small, 30 s chunks, offline]            pipelines/asr.py
        |
[3. Sentence-chunked INT8 translator: IndicTrans2-200M]  pipelines/translator_int8.py
        |   split on [।.?!;] -> IndicProcessor -> greedy decode -> English
        |
[4. Field extractor + PII masker (regex + lexicon)]      pipelines/field_filler.py
        |   land_area_acres, loan_amount_inr, survey_number, crops
        |   Aadhaar masked to XXXX-XXXX-9012, per-field confidence, review flag
        |
[5. Native-script TTS read-back: MMS-TTS (VITS)]         pipelines/tts.py
        |
[6. Encrypted outbox + idempotent sync]                  storage/outbox.py, api/server.py
        |   UUIDv4 idempotency key, Fernet-encrypted payload in SQLite (WAL, synchronous=FULL)
        |   retry with exponential backoff, server enforces UNIQUE(idempotency_key), local row wiped on ACK
```

---

## Highlights

- **INT8 quantization for ARM (QNNPACK).** Quantized `ai4bharat/indictrans2-indic-en-dist-200M` with dynamic quantization of the `nn.Linear` layers, then saved the quantized module once so the app loads it directly instead of quantizing at startup.
- **Browser microphone with no ffmpeg.** `AudioContext` at 16 kHz captures raw PCM and writes the WAV header in JavaScript, so the backend needs no audio decoder.
- **Multi-sentence input.** Text is split on Latin and Indic punctuation and translated as one mini-batch, which avoids the model's sentence-length limit.
- **Deterministic extraction with confidence.** Rules and a lexicon turn translated text into structured JSON. Any field under the 0.85 confidence threshold, or an input with no detected entities, is flagged `needs_human_review` for a bank officer.
- **Aadhaar masking.** Only the last four digits are kept. Raw Aadhaar values are stripped before anything is persisted.
- **Spoken confirmation in the user's language.** MMS-TTS tokenizers drop ASCII digits and English words, so numbers and crop names are converted to native-script words first (for example 2.5 becomes "ಎರಡು ದಶಮಾಂಶ ಐದು").
- **Crash-safe, duplicate-free sync.** SQLite WAL with `synchronous=FULL`, retries that reuse the same idempotency key, and a server-side `INSERT OR IGNORE` on a `UNIQUE` key.

---

## Measured results

Measured on **Apple Silicon (ARM64)** with `psutil` RSS profiling and `time.perf_counter()`, using the QNNPACK backend (the same quantized-kernel backend used on Android). These numbers have **not** yet been measured on an Android device.

| Metric | FP32 baseline | INT8 (pre-quantized) | Change |
| :--- | :---: | :---: | :---: |
| Model checkpoint on disk | 913.0 MB | 447.2 MB | -51.0% |
| Runtime RSS delta after model load | +802.9 MB | +146.8 MB | -81.7% |
| Cold-start model load | ~3.50 s | 0.63 s | 5.5x faster |
| Warm translation latency | 189.1 ms avg (10 languages) | 125.1 to 199.6 ms (5 languages) | sub-200 ms |
| Duplicate rows after retries | N retries = N rows | 0 (`DUPLICATE_IGNORED`) | idempotent |

**Why pre-serialize the INT8 model.** Calling `quantize_dynamic()` at startup holds the FP32 and INT8 weights in memory at once, which peaks at about 1392 MB RSS. Exporting the quantized model once with `torch.save` and loading it directly avoids the FP32 allocation entirely.

The RSS figures above cover the **translator only**. Whisper-Small and MMS-TTS add their own memory.

### Quality and full-pipeline measurements

| Measurement | Result |
| :--- | :---: |
| Translation quality, FP32 vs INT8 (chrF on TBD sentences per language) | TBD vs TBD |
| Field extraction precision / recall (TBD test sentences) | TBD / TBD |
| Whisper-Small word error rate on TBD recorded samples | TBD |
| Peak RSS of the full pipeline (ASR + translator + TTS) | TBD MB |

### 5-language check

Each language was run end to end (speech or text -> English -> structured JSON -> TTS WAV -> encrypted outbox):

| Language | Extracted fields from the test sentence |
| :--- | :--- |
| Kannada (`kn`) | land_area_acres 2.5, crops Paddy / Rice, loan_amount_inr 50000 |
| Hindi (`hi`) | land_area_acres 2.5, loan_amount_inr 50000, aadhaar_masked XXXX-XXXX-9012 |
| Telugu (`te`) | land_area_acres 2.5, survey_number 42/3, crops Paddy / Rice |
| Tamil (`ta`) | land_area_acres 2.5, loan_amount_inr 50000 |
| Malayalam (`ml`) | land_area_acres 2.5, crops Paddy / Rice |

---

## Quickstart

```bash
git clone https://github.com/bvineethnayak007/VaaniEdge.git
cd VaaniEdge
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**First run (needs internet once).** The first run downloads the IndicTrans2, Whisper-Small and MMS-TTS models from Hugging Face. After that, the app runs offline.

```bash
python benchmarks/save_and_eval_int8.py   # exports the INT8 checkpoint and runs the RAM/latency benchmark
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser.

### Reproduce the benchmarks

```bash
python benchmarks/baseline_eval.py            # FP32 baseline
python benchmarks/save_and_eval_int8.py       # INT8 export and evaluation
python benchmarks/test_sync_idempotency.py    # retry / duplicate test
python benchmarks/verify_all_5_languages.py   # 5-language end-to-end check
```

---

## Repository layout

| Path | Responsibility |
| :--- | :--- |
| `languages/registry.py` | Pluggable language registry: IndicTrans2 script tags, Whisper codes, MMS-TTS checkpoints, confirmation prompts |
| `pipelines/translator_int8.py` | Loads the pre-quantized INT8 IndicTrans2 checkpoint, sentence splitting, batched greedy decoding |
| `pipelines/asr.py` | Offline speech-to-text with Whisper-Small on 16 kHz mono WAV |
| `pipelines/field_filler.py` | Entity extraction, confidence scores, Aadhaar masking, review flagging |
| `pipelines/tts.py` | Native-script digit and crop-name spelling, MMS-TTS synthesis |
| `storage/outbox.py` | Encrypted SQLite WAL outbox, retry worker with exponential backoff, wipe on ACK |
| `api/server.py` | FastAPI ingestion service with a `UNIQUE` idempotency constraint |
| `app.py`, `templates/index.html` | Orchestrator and studio UI with live telemetry and the bank-officer review feed |
| `benchmarks/` | Reproducible scripts for the numbers above |

Adding a sixth language is mostly one entry in `languages/registry.py` plus its digit and crop labels in `pipelines/tts.py`.

---

## Security and privacy

- Aadhaar numbers are masked immediately and raw values are never persisted.
- Queued payloads are encrypted with **Fernet** (authenticated encryption: AES-128-CBC with HMAC-SHA256).
- The local row is deleted as soon as the server acknowledges the submission.
- The encryption key currently comes from an environment secret. In production it should live in Android Keystore or iOS Secure Enclave.
- All Aadhaar numbers, audio and form data in this repository are synthetic test data.

---

## Limitations and future work

- Extraction is rule-based, so unusual phrasing or numbers can be missed. The confidence threshold routes those cases to a human reviewer rather than auto-approving them.
- ASR errors carry through to translation and extraction.
- Only the translator is quantized. Whisper-Small could be quantized with CTranslate2 (faster-whisper) to reduce ASR memory.
- Benchmarks are from a laptop-class ARM chip, not from a low-end Android phone.
- Production hardening: PostgreSQL on the server, device authentication (JWT or mTLS), jitter in the backoff, and original audio kept for audit of flagged submissions.

---

## Licenses of models used

Check each model card before reuse. In particular, the `facebook/mms-tts-*` checkpoints are published under a **non-commercial** license (CC-BY-NC 4.0), so this project is for research and learning use as it stands. Review the licenses for IndicTrans2 and Whisper as well.

Project code is released under the MIT License.
