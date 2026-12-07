import os, time, psutil, tempfile
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel

from pipelines.translator_int8 import QuantizedIndicTranslator
from pipelines.field_filler import extract_form_fields
from pipelines.tts import synthesize_confirmation
from pipelines.asr import OfflineIndicASR
from storage.outbox import EncryptedOfflineOutbox
from api.server import submit_form, list_forms, SubmissionRequest

app = FastAPI(title="ep2 | VaaniEdge Offline Indic Voice Assistant")
translator = QuantizedIndicTranslator()
asr_engine = OfflineIndicASR()
outbox = EncryptedOfflineOutbox()

class ProcessTextReq(BaseModel):
    lang_code: str
    native_text: str
    generate_tts: bool = True

class EnqueueReq(BaseModel):
    form_data: dict

@app.post("/api/process-text")
def process_text(req: ProcessTextReq):
    t0 = time.perf_counter()
    english = translator.translate(req.native_text, req.lang_code)
    trans_ms = round((time.perf_counter() - t0) * 1000, 1)
    structured = extract_form_fields(english, req.lang_code)
    structured["native_transcript"] = req.native_text
    tts_url = None
    if req.generate_tts:
        synthesize_confirmation(req.lang_code, structured["extracted_fields"], "storage/latest_confirm.wav")
        tts_url = "/api/audio/latest"
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    return {"result": structured, "tts_audio_url": tts_url, "telemetry": {"inference_ms": trans_ms, "rss_mb": rss_mb}}

@app.post("/api/process-audio")
async def process_audio(lang_code: str = Form(...), audio: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name
    try:
        t0 = time.perf_counter()
        transcript = asr_engine.transcribe(tmp_path, lang_code)
        english = translator.translate(transcript, lang_code)
        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        structured = extract_form_fields(english, lang_code)
        structured["native_transcript"] = transcript
        synthesize_confirmation(lang_code, structured["extracted_fields"], "storage/latest_confirm.wav")
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
        return {"result": structured, "tts_audio_url": "/api/audio/latest", "telemetry": {"inference_ms": total_ms, "rss_mb": rss_mb}}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/api/audio/latest")
def get_latest_audio():
    return FileResponse("storage/latest_confirm.wav", media_type="audio/wav")

@app.post("/api/outbox/enqueue")
def enqueue_local(req: EnqueueReq):
    return {"idempotency_key": outbox.enqueue_submission(req.form_data), "pending_count": outbox.pending_count()}

@app.get("/api/outbox/status")
def outbox_status():
    return {"pending_count": outbox.pending_count(), "rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)}

@app.post("/api/outbox/sync")
def trigger_sync(simulate_offline: bool = False):
    def offline_fn(k, p):
        raise ConnectionError("Simulated offline network drop")
    def online_fn(k, p):
        return submit_form(SubmissionRequest(idempotency_key=k, payload=p))
    return outbox.sync_all(max_retries=2, transport_fn=offline_fn if simulate_offline else online_fn)

@app.post("/api/v1/forms/submit")
def bank_submit(req: SubmissionRequest):
    return submit_form(req)

@app.get("/api/v1/forms")
def bank_list():
    return list_forms()

@app.get("/")
def home():
    return FileResponse("templates/index.html")
