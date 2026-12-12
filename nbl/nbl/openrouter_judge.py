"""Run WorkspaceBench's Anthropic judge through OpenRouter, for when the only key is an OpenRouter one
(OPENROUTER_API_KEY).

The judge keeps its pinned model and its exact Messages request (structured output, effort, cache_control): only
the transport changes. Live calls go to OpenRouter's Anthropic-compatible endpoint, https://openrouter.ai/api
(the SDK appends /v1/messages). With ``WSB_JUDGE_BACKEND=batches``, WorkspaceBench's own Message Batches path
(``wsbench.judge_batches``) goes to OpenRouter's Batch API instead (POST /api/v1/batches, endpoint /v1/messages,
half price). The same requests are sent; batch answers that are not clean come back to WorkspaceBench, which re-runs
them live.

- **Model:** mapped on the wire only (claude-opus-5-5 -> anthropic/claude-opus-5.5). WorkspaceBench logs and caches
  under its own id.
- **Provider:** every request, live or batch, is pinned to Anthropic's own servers. Otherwise OpenRouter may route a
  Claude request to Bedrock, Vertex or Azure.
- **Spend cap:** ``NBL_SPEND_CAP`` (dollars) stops judging once this run's own spend reaches it. Spend is
  measured from ``$WSB_TOKEN_LEDGER`` (WorkspaceBench's per-call token ledger) at Opus list prices, batch at half.
  A batch is not submitted when the spend so far plus the batch's projected cost would pass the cap. The key is
  shared, so the balance moves with other people's use and is no measure of ours. ``NBL_CREDIT_FLOOR`` (dollars of
  balance) is a second, optional stop.
- **Failures:** a Batch API failure raises an error that WorkspaceBench treats as fatal (the family fails and is
  resumed later from its cache and batch journal). WorkspaceBench would otherwise re-run every unanswered request
  live, at twice the price.

Installed through WorkspaceBench's hook ``llm.use_anthropic_client``, turned on by ``judge_site/sitecustomize.py``
when NBL_JUDGE_VIA_OPENROUTER=1, so the per-family judge subprocesses of ``wsbench run`` get it too.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace
from typing import Any

BASE_URL = os.environ.get("NBL_OR_BASE", "https://openrouter.ai/api")  # the SDK appends /v1/messages
API = os.environ.get("NBL_OR_API", "https://openrouter.ai/api/v1")  # batches and credits
PROVIDER = {"only": ["anthropic"], "allow_fallbacks": False}
FINAL = ("completed", "failed", "expired", "cancelled")


class PermissionDeniedError(RuntimeError):
    """Named after the SDK error so WorkspaceBench's ``llm._FATAL`` treats it as fatal: the family fails (a later
    run resumes from its cache and batch journal) instead of quietly paying full price or calling on past the
    spend cap. ``status_code`` is the HTTP status, when there was one (the batch journal drops a batch on 404)."""

    def __init__(self, msg: str, status_code: int | None = None):
        super().__init__(msg)
        self.status_code = status_code


def wire_model(model: str) -> str:
    """claude-opus-5-5 -> anthropic/claude-opus-5.5, claude-sonnet-5 -> anthropic/claude-sonnet-5."""
    if "/" in model:
        return model
    return "anthropic/" + re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", model)


def _key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key.startswith("sk-or-"):
        raise RuntimeError("OPENROUTER_API_KEY is missing or not an OpenRouter key")
    return key


def _http(method: str, url: str, body: dict | None = None, timeout: float = 300) -> tuple[int, Any]:
    """(status, parsed JSON body) without raising on HTTP errors. JSON keys keep their order (the batch envelope
    needs endpoint/model/provider before requests: OpenRouter stream-parses it)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status, headers = r.read(), r.status, r.headers
    except urllib.error.HTTPError as e:
        raw, status, headers = e.read(), e.code, e.headers
    try:
        parsed = json.loads(raw) if raw else {}
    except ValueError:
        parsed = {"error": {"message": raw[:500].decode("utf-8", "replace")}}
    if status >= 400 and isinstance(parsed, dict):
        parsed.setdefault("_retry_after", headers.get("retry-after") if headers else None)
    return status, parsed


def _message(d: Any) -> str:
    if isinstance(d, dict):
        e = d.get("error")
        return str(e.get("message") if isinstance(e, dict) else e or d)[:400]
    return str(d)[:400]


def _request(method: str, path: str, *, params: dict | None = None, body: dict | None = None,
             retry_on: tuple[int, ...] = (429, 500, 502, 503, 504), tries: int = 8) -> Any:
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    delay = 2.0
    for i in range(tries):
        try:
            status, d = _http(method, url, body)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise PermissionDeniedError(f"OpenRouter {method} {path}: {type(e).__name__}: {e}") from e
            time.sleep(delay)
            delay = min(delay * 2, 60)
            continue
        if status < 400:
            return d
        if status not in retry_on or i == tries - 1:
            # a transient status has been retried here already: no status_code, so no caller retries it again
            raise PermissionDeniedError(f"OpenRouter {method} {path}: HTTP {status}: {_message(d)}",
                                        None if status in retry_on else status)
        ra = d.get("_retry_after") if isinstance(d, dict) else None
        try:
            wait = max(delay, float(ra)) if ra else delay
        except ValueError:
            wait = delay
        time.sleep(wait)
        delay = min(delay * 2, 60)
    raise AssertionError("unreachable")


def credits() -> float:
    """The key's balance in dollars: total credits minus total usage."""
    d = _request("GET", "/credits").get("data", {})
    return float(d.get("total_credits", 0)) - float(d.get("total_usage", 0))


# $ per million tokens, sync list price; a batch call is billed at half. Opus 5.5 (the bench's judge and digest).
PRICES = {"in": 4.0, "out": 20.0, "cache_write": 5.0, "cache_read": 0.4}


def ledger_spend(path: str | None = None) -> float:
    """Dollars spent by the calls in WorkspaceBench's token ledger (``$WSB_TOKEN_LEDGER``)."""
    path = path or os.environ.get("WSB_TOKEN_LEDGER", "")
    if not path or not os.path.exists(path):
        return 0.0
    total = 0.0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            usd = sum(r.get(k, 0) * PRICES[k] for k in PRICES) / 1e6
            total += usd / 2 if r.get("batch") else usd
    return total


def reserve_usd(requests: list[dict]) -> float:
    """What OpenRouter may hold against the key at submit: every request's full ``max_tokens`` plus its input,
    at batch prices (an upper bound of the batch's cost)."""
    chars = sum(len(json.dumps(r["params"], ensure_ascii=False)) for r in requests)
    out = sum(int(r["params"].get("max_tokens", 0)) for r in requests)
    return (chars / 3.5 * PRICES["in"] + out * PRICES["out"]) / 1e6 / 2


def projected_batch_usd(requests: list[dict]) -> float:
    """A batch's cost if every request comes back: input from its size (~3.5 characters a token) plus
    ``NBL_EST_OUT`` output tokens a request (default 3000), at batch prices."""
    est_out = float(os.environ.get("NBL_EST_OUT", "3000"))
    chars = sum(len(json.dumps(r["params"], ensure_ascii=False)) for r in requests)
    return (chars / 3.5 * PRICES["in"] + len(requests) * est_out * PRICES["out"]) / 1e6 / 2


class _Guard:
    """Stops judging at ``NBL_SPEND_CAP`` dollars of this run's spend, or ``NBL_CREDIT_FLOOR`` dollars of balance.
    Unset: no stop."""

    def __init__(self) -> None:
        cap, floor = os.environ.get("NBL_SPEND_CAP", ""), os.environ.get("NBL_CREDIT_FLOOR", "")
        self.cap = float(cap) if cap else None
        self.floor = float(floor) if floor else None
        self.every = float(os.environ.get("NBL_CREDIT_CHECK_S", "15"))
        self.last = 0.0
        self.lock = threading.Lock()

    def check(self, force: bool = False, extra_usd: float = 0.0) -> None:
        if self.cap is not None:
            spent = ledger_spend()
            if spent + extra_usd >= self.cap:
                more = f" + ${extra_usd:.2f} projected for this batch" if extra_usd else ""
                raise PermissionDeniedError(
                    f"spend ${spent:.2f}{more} reaches the cap ${self.cap:.2f} (NBL_SPEND_CAP)")
        if self.floor is None:
            return
        with self.lock:
            if not force and time.monotonic() - self.last < self.every:
                return
            left = credits()
            self.last = time.monotonic()
        if left <= self.floor:
            raise PermissionDeniedError(
                f"OpenRouter balance ${left:.2f} is at or below the floor ${self.floor:.2f} (NBL_CREDIT_FLOOR)")


GUARD = _Guard()


def _fix(kw: dict[str, Any]) -> dict[str, Any]:
    kw = dict(kw)
    if "model" in kw:
        kw["model"] = wire_model(kw["model"])
    body = dict(kw.pop("extra_body", None) or {})
    body.setdefault("provider", PROVIDER)
    kw["extra_body"] = body
    return kw


class Batches:
    """The ``messages.batches`` surface ``wsbench.judge_batches`` uses (create / retrieve / results), on
    OpenRouter's Batch API."""

    def __init__(self) -> None:
        self.open: dict[str, float] = {}  # batches this process submitted that have not ended -> reserve_usd
        # the key is shared: at most this many dollars of reservation open at once (NBL_BATCH_MAX_RESERVE_USD)
        self.max_reserve = float(os.environ.get("NBL_BATCH_MAX_RESERVE_USD", "60"))
        self.max_wait = float(os.environ.get("NBL_BATCH_SUBMIT_WAIT_S", "7200"))
        self.poll = float(os.environ.get("NBL_BATCH_SUBMIT_POLL_S", "60"))

    async def create(self, requests: list[dict]) -> Any:
        models = {wire_model(r["params"]["model"]) for r in requests}
        if len(models) != 1:
            raise PermissionDeniedError(f"one OpenRouter batch takes one model, got {sorted(models)}")
        model = models.pop()
        body = {"endpoint": "/v1/messages", "model": model, "provider": dict(PROVIDER), "completion_window": "24h",
                "requests": [{"custom_id": r["custom_id"], "body": {**r["params"], "model": model}}
                             for r in requests]}
        waited = 0.0
        projected, reserve = projected_batch_usd(requests), reserve_usd(requests)
        while self.open and sum(self.open.values()) + reserve > self.max_reserve:
            print(f"  openrouter batches: ${sum(self.open.values()):.0f} reserved in {len(self.open)} open batch(es); "
                  f"waiting before reserving ${reserve:.0f} more (cap ${self.max_reserve:.0f})", file=sys.stderr,
                  flush=True)
            for b in list(self.open):
                await self.retrieve(b)
            if self.open:
                await asyncio.sleep(self.poll)
        print(f"  openrouter batches: submitting {len(requests)} request(s), projected ${projected:.2f}; "
              f"spent so far ${ledger_spend():.2f}", file=sys.stderr, flush=True)
        while True:
            await asyncio.to_thread(GUARD.check, True, projected)
            # Never retried blindly: a lost reply after acceptance would create a duplicate batch. A 402 (the
            # submit reserves max_tokens worth of credit) or 429 created nothing, so waiting for this process's
            # open batches to end and release their reservation is safe.
            status, d = await asyncio.to_thread(_http, "POST", API + "/batches", body)
            if status < 400:
                break
            # also when none of the open batches is ours: another process on the key (our other arm, a teammate)
            # holds the reservation, and a refused submit created nothing, so waiting is safe
            limit = self.max_wait
            if status in (402, 429) and waited < limit:
                print(f"  openrouter batches: submit of {len(requests)} got HTTP {status} ({_message(d)[:120]}); "
                      f"{len(self.open)} open batch(es) of ours, waiting", file=sys.stderr, flush=True)
                for b in list(self.open):
                    await self.retrieve(b)
                await asyncio.sleep(self.poll)
                waited += self.poll
                continue
            raise PermissionDeniedError(f"OpenRouter batch submit: HTTP {status}: {_message(d)}")
        self.open[d["id"]] = reserve
        return SimpleNamespace(id=d["id"], raw=d)

    async def retrieve(self, batch_id: str) -> Any:
        d = await asyncio.to_thread(_request, "GET", f"/batches/{batch_id}")
        status = d.get("status")
        if status in FINAL:
            self.open.pop(batch_id, None)
            if status != "completed":
                print(f"  openrouter batch {batch_id} ended {status}: {_message(d)[:200]}", file=sys.stderr,
                      flush=True)
        rc = d.get("request_counts") or {}
        tot, ok, bad = rc.get("total", 0), rc.get("completed", 0), rc.get("failed", 0)
        return SimpleNamespace(
            id=d.get("id", batch_id), processing_status="ended" if status in FINAL else status, or_status=status,
            request_counts=SimpleNamespace(processing=max(tot - ok - bad, 0), succeeded=ok, errored=bad))

    async def results(self, batch_id: str):
        from anthropic.types import Message

        cursor = None
        while True:
            params = {"limit": 500} | ({"cursor": cursor} if cursor else {})
            page = await asyncio.to_thread(_request, "GET", f"/batches/{batch_id}/results", params=params,
                                           retry_on=(409, 429, 500, 502, 503, 504), tries=30)
            for row in page.get("data", []):
                resp, err = row.get("response") or {}, row.get("error")
                body = resp.get("body")
                if resp.get("status_code") == 200 and isinstance(body, dict) and body.get("type") == "message":
                    try:
                        res = SimpleNamespace(type="succeeded", message=Message.model_validate(body))
                    except Exception as e:  # noqa: BLE001
                        res = SimpleNamespace(type="errored", error=SimpleNamespace(
                            message=f"unparsable message body: {type(e).__name__}: {e}"[:300]))
                else:
                    m = _message(err) if err else _message(body) if body else f"status_code {resp.get('status_code')}"
                    res = SimpleNamespace(type="errored", error=SimpleNamespace(message=m))
                yield SimpleNamespace(custom_id=row.get("custom_id"), result=res)
            if not page.get("has_more") or not page.get("next_cursor"):
                return
            cursor = page["next_cursor"]


BATCHES = Batches()  # one per process: it tracks the open batches for the submit wait


class _Messages:
    def __init__(self, inner: Any):
        self._inner = inner
        self.batches = BATCHES

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create(self, **kw: Any) -> Any:
        GUARD.check()
        return self._inner.create(**_fix(kw))

    def stream(self, **kw: Any) -> Any:
        GUARD.check()
        return self._inner.stream(**_fix(kw))

    def count_tokens(self, **kw: Any) -> Any:
        kw = _fix(kw)
        kw.pop("extra_body", None)
        return self._inner.count_tokens(**kw)


class _Beta:
    def __init__(self, inner: Any):
        self._inner = inner
        self.messages = _Messages(inner.messages)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class Client:
    """An ``AsyncAnthropic`` on OpenRouter: the model mapped, the provider pinned, batches on OpenRouter's API."""

    def __init__(self) -> None:
        from anthropic import AsyncAnthropic

        self._inner = AsyncAnthropic(base_url=BASE_URL, api_key=_key(), max_retries=0)
        self.messages = _Messages(self._inner.messages)
        self.beta = _Beta(self._inner.beta)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def __aenter__(self) -> "Client":
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        return await self._inner.__aexit__(*exc)


def install() -> None:
    from wsbench import llm

    llm.use_anthropic_client(Client)
