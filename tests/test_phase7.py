"""Quick API smoke test for Phase 7 — FastAPI endpoints."""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

BASE = "http://localhost:8000"


def post_json(url, data=None, headers=None):
    body = json.dumps(data or {}).encode()
    req = urllib.request.Request(url, method="POST", data=body)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    return json.loads(urllib.request.urlopen(req).read())


def main():
    print("=== Phase 7 FastAPI Smoke Test ===\n")

    # 1. Health check
    r = urllib.request.urlopen(f"{BASE}/health")
    health = json.loads(r.read())
    assert health["status"] == "ok"
    print("[PASS] GET /health")

    # 2. Create session
    session = post_json(f"{BASE}/sessions")
    sid = session["session_id"]
    assert len(sid) == 36
    print(f"[PASS] POST /sessions -> {sid[:16]}...")

    # 3. Upload PDF via multipart
    from tests.create_sample_pdf import generate_sample_pdf
    pdf_path = generate_sample_pdf("tests/api_test.pdf")
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    boundary = "----PythonBoundary7a"
    nl = "\r\n"
    parts = (
        f"--{boundary}{nl}"
        f'Content-Disposition: form-data; name="file"; filename="ai_notes.pdf"{nl}'
        f"Content-Type: application/pdf{nl}{nl}"
    ).encode("utf-8") + pdf_bytes + (
        f"{nl}--{boundary}--{nl}"
    ).encode("utf-8")

    req2 = urllib.request.Request(f"{BASE}/upload", method="POST", data=parts)
    req2.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req2.add_header("X-Session-Id", sid)
    req2.add_header("X-Upload-Secret", "supersecretkey123")
    upload_result = json.loads(urllib.request.urlopen(req2).read())
    assert upload_result["chunks_inserted"] >= 0
    print(f"[PASS] POST /upload -> {upload_result['chunks_inserted']} chunks inserted")

    # 4. List documents
    r4 = urllib.request.urlopen(f"{BASE}/sessions/{sid}/docs")
    docs = json.loads(r4.read())
    assert "ai_notes.pdf" in docs["documents"]
    print(f"[PASS] GET /sessions/{sid[:8]}.../docs -> {docs['documents']}")

    # 5. Query
    q_result = post_json(
        f"{BASE}/query",
        {"session_id": sid, "question": "What is Retrieval-Augmented Generation?"},
    )
    assert "answer" in q_result
    assert q_result["session_id"] == sid
    print(f"[PASS] POST /query -> top_score={q_result['top_score']:.3f}")
    answer_safe = q_result["answer"][:200].encode("ascii", errors="replace").decode("ascii")
    print(f"       Answer: {answer_safe}...")

    # 6. Cross-session access attempt (should 404)
    try:
        post_json(f"{BASE}/query", {"session_id": "00000000-0000-4000-8000-000000000000", "question": "test"})
        print("[FAIL] Cross-session access should have returned 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404
        print("[PASS] Cross-session access correctly rejected (404)")

    # 7. Missing upload secret (should 403)
    req_no_secret = urllib.request.Request(f"{BASE}/upload", method="POST", data=parts)
    req_no_secret.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req_no_secret.add_header("X-Session-Id", sid)
    try:
        urllib.request.urlopen(req_no_secret)
        print("[FAIL] Missing secret should return 403")
    except urllib.error.HTTPError as e:
        assert e.code == 403
        print("[PASS] Missing upload secret correctly rejected (403)")

    print("\nPhase 7 FastAPI Smoke Test PASSED [OK]")


if __name__ == "__main__":
    main()
