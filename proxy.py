"""
DLP Egress Proxy — critical path.

Run: uvicorn proxy:app --loop uvloop --http httptools --workers 4
Deps: fastapi, httpx[http2], orjson, google-re2, redis
"""
from __future__ import annotations

import asyncio
import hashlib
import time
import uuid

import httpx
import orjson
import redis.asyncio as aioredis
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from detectors import Tier1Scanner, looks_like_code

# ── Config ────────────────────────────────────────────────────────────────────
PROVIDERS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
}
AUDIT_STREAM = "dlp:audit"
SEMANTIC_STREAM = "dlp:semantic"  # Tier-2 worker consumes this

app = FastAPI()
scanner = Tier1Scanner()

_client: httpx.AsyncClient
_redis: aioredis.Redis


@app.on_event("startup")
async def startup() -> None:
    global _client, _redis
    # Persistent HTTP/2 pool: connection setup cost is paid once, not per-request.
    _client = httpx.AsyncClient(
        http2=True,
        timeout=httpx.Timeout(600.0, connect=5.0),
        limits=httpx.Limits(max_keepalive_connections=100, max_connections=200),
    )
    _redis = aioredis.Redis(host="localhost", port=6379, decode_responses=False)


@app.on_event("shutdown")
async def shutdown() -> None:
    await _client.aclose()
    await _redis.aclose()


# ── Hot path ──────────────────────────────────────────────────────────────────
@app.post("/{provider}/{path:path}")
async def proxy(provider: str, path: str, request: Request) -> Response:
    t0 = time.perf_counter_ns()
    upstream_base = PROVIDERS.get(provider)
    if upstream_base is None:
        return Response(status_code=404, content=b'{"error":"unknown provider"}')

    raw = await request.body()
    request_id = uuid.uuid4().hex
    user_id = request.headers.get("x-org-user-id", "unknown")

    # ── Tier-1: single-pass linear scan (RE2) ────────────────────────────────
    text = raw.decode("utf-8", errors="replace")
    findings = scanner.scan(text)

    if findings:
        text = scanner.redact(text, findings)
        raw = text.encode("utf-8")

    # ── Tier-2 dispatch: cheap heuristic, heavy work happens in the worker ───
    code_flag = looks_like_code(text)

    # ── Forward upstream (headers passed through minus hop-by-hop) ───────────
    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "x-org-user-id")
    }
    model, stream = _peek_body(raw)

    upstream = _client.build_request(
        "POST", f"{upstream_base}/{path}", content=raw, headers=fwd_headers
    )
    resp = await _client.send(upstream, stream=True)

    # ── Fire-and-forget audit + semantic dispatch (0ms on critical path) ─────
    asyncio.get_running_loop().create_task(
        _dispatch_offpath(
            request_id=request_id,
            user_id=user_id,
            provider=provider,
            model=model,
            findings=findings,
            code_flag=code_flag,
            payload_sha=hashlib.sha256(raw).hexdigest(),
            proxy_ns=time.perf_counter_ns() - t0,
            text=text if code_flag else None,
        )
    )

    if stream:
        return StreamingResponse(
            resp.aiter_raw(),
            status_code=resp.status_code,
            headers=_safe_resp_headers(resp),
            background=resp.aclose,
        )
    body = await resp.aread()
    await resp.aclose()
    _record_usage(request_id, body)  # sync-fast: just parses usage block
    return Response(content=body, status_code=resp.status_code,
                    headers=_safe_resp_headers(resp))


# ── Off-path helpers ─────────────────────────────────────────────────────────
async def _dispatch_offpath(*, request_id, user_id, provider, model,
                            findings, code_flag, payload_sha, proxy_ns,
                            text) -> None:
    """Everything here happens after the response has already started."""
    audit = {
        "schema_version": "1.0",
        "request_id": request_id,
        "timestamp": time.time(),
        "user_id": user_id,
        "provider": provider,
        "model": model,
        "payload_sha256": payload_sha,
        "proxy_latency_ms": round(proxy_ns / 1e6, 3),
        "classification": {
            "flags": sorted({f.type for f in findings}),
            "redaction_count": len(findings),
            "code_heuristic": code_flag,
            "semantic_status": "pending" if code_flag else "not_applicable",
        },
    }
    pipe = _redis.pipeline(transaction=False)
    pipe.xadd(AUDIT_STREAM, {"doc": orjson.dumps(audit)}, maxlen=1_000_000)
    if code_flag and text is not None:
        # Tier-2 worker embeds + FAISS-matches this; content expires quickly.
        key = f"dlp:pending:{request_id}"
        pipe.setex(key, 300, text.encode())
        pipe.xadd(SEMANTIC_STREAM, {"request_id": request_id})
    try:
        await pipe.execute()
    except Exception:
        pass  # audit failure must never break traffic; alert via metrics instead


def _peek_body(raw: bytes) -> tuple[str, bool]:
    """Extract model + stream flag without full validation."""
    try:
        doc = orjson.loads(raw)
        return doc.get("model", "unknown"), bool(doc.get("stream", False))
    except orjson.JSONDecodeError:
        return "unknown", False


def _record_usage(request_id: str, body: bytes) -> None:
    try:
        usage = orjson.loads(body).get("usage", {})
    except orjson.JSONDecodeError:
        return
    asyncio.get_running_loop().create_task(
        _redis.xadd(AUDIT_STREAM, {"doc": orjson.dumps({
            "schema_version": "1.0",
            "request_id": request_id,
            "event": "usage",
            "usage": usage,
        })})
    )


def _safe_resp_headers(resp: httpx.Response) -> dict:
    drop = {"content-length", "content-encoding", "transfer-encoding", "connection"}
    return {k: v for k, v in resp.headers.items() if k.lower() not in drop}
