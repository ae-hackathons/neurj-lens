"""The OpenRouter batch adapter against a local fake of OpenRouter's Batch API, driven by WorkspaceBench's own
batch transport (wsbench.judge_batches.run). Run with the workspace-bench venv (it has anthropic and wsbench)."""
import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

STATE: dict = {}


def _msg(text: str) -> dict:
    return {"id": "msg_x", "type": "message", "role": "assistant", "model": "anthropic/claude-opus-5.5",
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 3}}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/v1/credits":
            return self._send(200, {"data": {"total_credits": STATE["credits"], "total_usage": 0}})
        if path.endswith("/results"):
            STATE["result_calls"] += 1
            if STATE["result_calls"] == 1:
                return self._send(409, {"error": {"message": "finalizing"}})
            rows = STATE["rows"]
            cursor = int(dict(p.split("=") for p in query.split("&")).get("cursor", 0))
            page = rows[cursor:cursor + 1]  # one row per page: exercises the cursor loop
            more = cursor + 1 < len(rows)
            return self._send(200, {"data": page, "has_more": more, "next_cursor": str(cursor + 1) if more else None})
        STATE["polls"] += 1
        status = "in_progress" if STATE["polls"] < 2 else "completed"
        return self._send(200, {"id": "b1", "status": status, "request_counts": {"total": 3, "completed": 2, "failed": 1}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        STATE["submits"] += 1
        if STATE["submits"] == 1 and STATE.get("first_402"):
            return self._send(402, {"error": {"message": "insufficient credits to reserve"}})
        STATE["envelope_keys"] = list(json.loads(raw).keys())
        body = json.loads(raw)
        STATE["envelope"] = body
        rows = []
        for i, r in enumerate(body["requests"]):
            if i == 1:
                rows.append({"custom_id": r["custom_id"], "response": {"status_code": 500, "body": {}},
                             "error": {"message": "upstream"}})
            else:
                rows.append({"custom_id": r["custom_id"], "response": {"status_code": 200, "body": _msg(f"answer {i}")}})
        STATE["rows"] = rows
        return self._send(202, {"id": "b1", "status": "validating"})


@pytest.fixture()
def fake(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    STATE.clear()
    STATE.update(credits=100.0, submits=0, polls=0, result_calls=0)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    from nbl import openrouter_judge as oj
    monkeypatch.setattr(oj, "API", f"http://127.0.0.1:{srv.server_address[1]}/v1")
    yield oj
    srv.shutdown()


def _run(oj, n=3, floor=None):
    from wsbench import judge_batches

    oj.GUARD.floor, oj.GUARD.last = floor, 0.0
    b = oj.Batches()
    b.poll = 0.01
    client = type("C", (), {"messages": type("M", (), {"batches": b})()})()
    reqs = [(f"id{i}", {"model": "claude-opus-5-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
            for i in range(n)]
    got = {}

    async def nosleep(_s):
        await asyncio.sleep(0)

    asyncio.run(judge_batches.run(client, reqs, lambda cid, res: got.__setitem__(cid, res),
                                  settings=judge_batches.Settings(min_requests=1, poll_seconds=0.01), sleep=nosleep))
    return got, b


def test_batch_round_trip(fake):
    got, b = _run(fake)
    assert STATE["envelope_keys"][:3] == ["endpoint", "model", "provider"] and STATE["envelope_keys"][-1] == "requests"
    env = STATE["envelope"]
    assert env["model"] == "anthropic/claude-opus-5.5" and env["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}
    assert all(r["body"]["model"] == "anthropic/claude-opus-5.5" for r in env["requests"])
    assert set(got) == {"id0", "id1", "id2"}
    assert got["id0"].type == "succeeded" and got["id0"].message.content[0].text == "answer 0"
    assert got["id1"].type == "errored"  # WorkspaceBench re-runs this one live
    assert got["id2"].message.content[0].text == "answer 2"
    assert not b.open


def test_402_waits_then_submits(fake):
    STATE["first_402"] = True
    got, _ = _run(fake)
    assert STATE["submits"] == 2 and len(got) == 3


def test_floor_stops_submit(fake):
    STATE["credits"] = 40.0
    with pytest.raises(fake.PermissionDeniedError):
        _run(fake, floor=50.0)
    assert STATE["submits"] == 0


def test_wire_model():
    from nbl.openrouter_judge import wire_model
    assert wire_model("claude-opus-5-5") == "anthropic/claude-opus-5.5"
    assert wire_model("claude-sonnet-5") == "anthropic/claude-sonnet-5"


def test_spend_cap_from_ledger(fake, tmp_path, monkeypatch):
    led = tmp_path / "tokens.jsonl"
    # 1M input + 0.1M output, live: $4 + $2 = $6; the same as a batch: $3
    led.write_text(json.dumps({"model": "claude-opus-5-5", "in": 1_000_000, "out": 100_000}) + "\n"
                   + json.dumps({"model": "claude-opus-5-5", "in": 1_000_000, "out": 100_000, "batch": True}) + "\n")
    monkeypatch.setenv("WSB_TOKEN_LEDGER", str(led))
    assert abs(fake.ledger_spend() - 9.0) < 1e-9
    fake.GUARD.cap = 9.5
    try:
        with pytest.raises(fake.PermissionDeniedError):  # $9 spent + the projected batch passes $9.50
            fake.GUARD.check(True, extra_usd=1.0)
        fake.GUARD.check(True, extra_usd=0.1)  # under the cap
    finally:
        fake.GUARD.cap = None


def test_reserve_cap_waits_for_open_batch(fake):
    b = fake.Batches()
    b.poll, b.max_reserve = 0.01, 1e-9  # any new batch waits while another is open
    b.open["b1"] = 1.0  # the fake reports b1 in_progress on the first poll, completed after
    req = [{"custom_id": "x", "params": {"model": "claude-opus-5-5", "max_tokens": 16,
                                         "messages": [{"role": "user", "content": "hi"}]}}]
    out = asyncio.run(b.create(req))
    assert out.id == "b1" and STATE["polls"] >= 2 and STATE["submits"] == 1
