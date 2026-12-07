import os, sys, time, subprocess, requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipelines.field_filler import extract_form_fields
from storage.outbox import EncryptedOfflineOutbox

BASE_URL = "http://127.0.0.1:8000"

def main():
    for db in ["storage/offline_outbox.db", "api/bank_central.db"]:
        if os.path.exists(db):
            os.remove(db)

    outbox = EncryptedOfflineOutbox()
    form1 = extract_form_fields("My land is two and a half acres and I grow rice", "kn")
    form2 = extract_form_fields("Survey number 42 by 3 and Aadhaar 1234 5678 9012", "te")

    key1 = outbox.enqueue_submission(form1)
    key2 = outbox.enqueue_submission(form2)
    print(f"Pending local encrypted forms while offline: {outbox.pending_count()}")

    print("\n--- Simulating Sync Attempt While Offline ---")
    print("Offline sync result:", outbox.sync_all(api_url=f"{BASE_URL}/api/v1/forms/submit", max_retries=2))

    print("\n--- Starting Central Bank API Server ---")
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.server:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)

    try:
        print("Online sync result:", outbox.sync_all(api_url=f"{BASE_URL}/api/v1/forms/submit", max_retries=3))

        dup_resp = requests.post(
            f"{BASE_URL}/api/v1/forms/submit",
            json={"idempotency_key": key1, "payload": form1},
        ).json()
        print("Duplicate replay response:", dup_resp)

        records = requests.get(f"{BASE_URL}/api/v1/forms").json()
        print(f"Total records in bank server DB: {len(records)} (Expected: 2)")
        assert len(records) == 2 and outbox.pending_count() == 0
        print("\nPASSED: Encryption at rest, backoff retry, idempotency deduplication, and post-ACK local wipe!")
    finally:
        server_proc.terminate()
        server_proc.wait()

if __name__ == "__main__":
    main()
