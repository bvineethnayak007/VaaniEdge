import os
import json
import uuid
import time
import sqlite3
import base64
import hashlib
import requests
from typing import Dict, Any, List
from cryptography.fernet import Fernet

def _derive_fernet_key(passphrase: str) -> bytes:
    digest = hashlib.sha256(passphrase.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)

class EncryptedOfflineOutbox:
    def __init__(self, db_path: str = "storage/offline_outbox.db", secret_key: str = "ep2-device-keystore-secret"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self.cipher = Fernet(_derive_fernet_key(secret_key))
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS outbox_submissions (
                    idempotency_key TEXT PRIMARY KEY,
                    encrypted_payload BLOB NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
            """)

    def enqueue_submission(self, form_payload: Dict[str, Any]) -> str:
        # Strip any raw Aadhaar before encryption as defense-in-depth
        safe_payload = dict(form_payload)
        safe_payload.pop("raw_aadhaar", None)

        idem_key = str(uuid.uuid4())
        plaintext = json.dumps(safe_payload, ensure_ascii=False).encode("utf-8")
        encrypted_blob = self.cipher.encrypt(plaintext)

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO outbox_submissions (idempotency_key, encrypted_payload, status, created_at) VALUES (?, ?, 'PENDING', ?)",
                (idem_key, encrypted_blob, time.time()),
            )
        print(f"[Outbox] Encrypted & saved locally -> key={idem_key}")
        return idem_key

    def pending_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM outbox_submissions WHERE status = 'PENDING'").fetchone()
            return row[0]

    def sync_all(self, api_url: str = "http://127.0.0", max_retries: int = 3, transport_fn=None) -> Dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT idempotency_key, encrypted_payload, retry_count FROM outbox_submissions WHERE status = 'PENDING'"
            ).fetchall()

        synced, failed = 0, 0
        for idem_key, encrypted_blob, retry_count in rows:
            decrypted_json = json.loads(self.cipher.decrypt(encrypted_blob).decode("utf-8"))
            attempt = 0
            success = False

            while attempt < max_retries and not success:
                try:
                    if transport_fn is not None:
                        ack_data = transport_fn(idem_key, decrypted_json)
                    else:
                        resp = requests.post(
                            api_url,
                            json={"idempotency_key": idem_key, "payload": decrypted_json},
                            timeout=3.0,
                        )
                        if resp.status_code not in (200, 201):
                            raise RuntimeError(f"HTTP {resp.status_code}")
                        ack_data = resp.json()
                    if ack_data:
                        with self._connect() as conn:
                            conn.execute("DELETE FROM outbox_submissions WHERE idempotency_key = ?", (idem_key,))
                        print(f"[Sync Worker] ACK received ({ack_data.get('status')}) -> wiped local record {idem_key}")
                        synced += 1
                        success = True
                    else:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                except Exception as e:
                    attempt += 1
                    backoff = 0.5 * (2 ** (attempt - 1))  # Exponential backoff: 0.5s, 1.0s, 2.0s
                    print(f"[Sync Worker] Attempt {attempt}/{max_retries} failed for {idem_key} ({e}). Retrying in {backoff:.1f}s...")
                    time.sleep(backoff)

            if not success:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE outbox_submissions SET retry_count = retry_count + ? WHERE idempotency_key = ?",
                        (attempt, idem_key),
                    )
                failed += 1

        return {"synced": synced, "failed": failed, "remaining_local": self.pending_count()}
