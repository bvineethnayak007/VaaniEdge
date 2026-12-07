import os
import json
import time
import sqlite3
from typing import Dict, Any
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ep2 Indic Voice Form Sync API")
SERVER_DB = "api/bank_central.db"

def get_db():
    os.makedirs(os.path.dirname(SERVER_DB), exist_ok=True)
    conn = sqlite3.connect(SERVER_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS received_forms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            idempotency_key TEXT UNIQUE NOT NULL,
            source_lang TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            needs_human_review INTEGER NOT NULL,
            received_at REAL NOT NULL
        )
    """)
    return conn

class SubmissionRequest(BaseModel):
    idempotency_key: str
    payload: Dict[str, Any]

@app.post("/api/v1/forms/submit")
def submit_form(req: SubmissionRequest):
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR IGNORE INTO received_forms
            (idempotency_key, source_lang, payload_json, needs_human_review, received_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                req.idempotency_key,
                req.payload.get("source_lang", "unknown"),
                json.dumps(req.payload, ensure_ascii=False),
                1 if req.payload.get("needs_human_review") else 0,
                time.time(),
            ),
        )
        conn.commit()
        if cur.rowcount == 0:
            return {"status": "DUPLICATE_IGNORED", "idempotency_key": req.idempotency_key}
        return {"status": "CREATED", "idempotency_key": req.idempotency_key}
    finally:
        conn.close()

@app.get("/api/v1/forms")
def list_forms():
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, idempotency_key, source_lang, payload_json, needs_human_review, received_at FROM received_forms ORDER BY id DESC"
        ).fetchall()
        return [
            {
                "id": r[0],
                "idempotency_key": r[1],
                "source_lang": r[2],
                "payload": json.loads(r[3]),
                "needs_human_review": bool(r[4]),
                "received_at": r[5],
            }
            for r in rows
        ]
    finally:
        conn.close()
