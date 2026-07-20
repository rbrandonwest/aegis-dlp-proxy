# Aegis DLP Proxy

**Transparent egress filtering for enterprise LLM traffic. Sub-5ms typical overhead. Nothing sensitive ever touches disk.**

Aegis is a high-throughput data-loss-prevention proxy that sits between your internal clients and external foundation-model providers (Anthropic, OpenAI, and any OpenAI-compatible endpoint). It scans every outbound payload for credentials, PII, and proprietary source code, redacts findings in-flight, and emits a compliance-grade audit trail — all inside a **< 15ms p99 latency budget** on the critical path.

Built for the record-keeping and data-governance obligations of the **EU AI Act (Art. 10)** and the **NIST AI Risk Management Framework** (MAP/GOVERN functions), without becoming a sensitive-data store itself.

- **Drop-in transparent proxy** — point your SDK's `base_url` at Aegis; no client code changes
- **Two-tier detection** — deterministic RE2 gate inline, semantic code-similarity out-of-band
- **Streaming-native** — SSE responses pass through verbatim; token accounting parsed from provider usage events
- **Zero content retention** — audit logs store classification flags and SHA-256 references, never payloads

---

## Architecture

```
┌──────────┐     ┌─────────────────────────────────────────────┐     ┌──────────────┐
│ Internal │     │              AEGIS PROXY (FastAPI/uvloop)    │     │  Provider    │
│ Clients  │────▶│                                              │────▶│ (Anthropic/  │
│ (SDKs)   │     │  ┌────────┐  ┌─────────┐  ┌──────────────┐  │     │  OpenAI/...) │
└──────────┘     │  │ Auth / │─▶│ Tier-1  │─▶│ Redact &     │  │     └──────────────┘
                 │  │ Route  │  │ RE2     │  │ Forward      │  │
                 │  └────────┘  │ Gate    │  │ (streaming)  │  │
                 │              │ (~1-2ms)│  └──────┬───────┘  │
                 │              └────┬────┘         │          │
                 │                   │ fire-and-forget         │
                 │                   ▼              ▼          │
                 │            ┌─────────────────────────┐      │
                 │            │  Redis Stream (XADD)     │      │
                 │            └──────────┬──────────────┘      │
                 └───────────────────────┼─────────────────────┘
                                         │ consumer group
                          ┌──────────────┴──────────────┐
                          ▼                             ▼
                 ┌──────────────────┐        ┌────────────────────┐
                 │ Tier-2 Semantic  │        │ Audit Log Writer   │
                 │ Worker (ONNX     │        │ (batch insert →    │
                 │ MiniLM + FAISS)  │        │  ClickHouse/PG)    │
                 └──────────────────┘        └────────────────────┘
```

**Tier-1 (synchronous, blocking):** A single linear-time RE2 scan pass covering cloud credentials, API keys, PEM private keys, JWTs, and PII. Format matches are validated before they count — Luhn checksums for card numbers, area-number rules for SSNs, Shannon-entropy floors for generic secrets — so false-positive blocking stays rare. Findings are redacted in-place with typed placeholders (`[REDACTED:AWS_KEY]`) that preserve JSON validity, and the request proceeds.

**Tier-2 (asynchronous, non-blocking):** Payloads flagged by a microsecond-scale code-shape heuristic are embedded off the critical path (INT8-quantized MiniLM-L6 via ONNX Runtime — no PyTorch on worker pods) and matched against a FAISS HNSW index built nightly from your internal repositories. Matches raise an `INTERNAL_CODE_MATCH` compliance flag and optional webhook alert. Organizations requiring hard blocking of code exfiltration can run Tier-2 inline on flagged traffic only (typically < 5% of requests).

## Critical-Path Latency Budget

Design budget per request at p99, independent of pattern count:

| Stage | Budget | Technique |
|---|---|---|
| Request parse | 1 ms | `orjson`; no schema validation on the hot path |
| Tier-1 detection | 2 ms | RE2 — guaranteed linear time, immune to catastrophic backtracking |
| Redaction | 0.5 ms | Right-to-left span replacement, single string rebuild |
| Audit dispatch | ~0 ms | Pipelined `XADD`, fire-and-forget task off the response path |
| Upstream connect | 0 ms amortized | Persistent HTTP/2 keepalive pool |
| **Total added** | **< 5 ms typical · < 15 ms p99** | |

Tier-2 embedding, FAISS search, and audit persistence all execute on consumer-group workers and contribute **zero** critical-path latency.

## Installation

Requires Python ≥ 3.11 and a reachable Redis ≥ 7.

```bash
git clone https://github.com/your-org/aegis-dlp-proxy.git
cd aegis-dlp-proxy

python -m venv .venv && source .venv/bin/activate
pip install fastapi "httpx[http2]" orjson google-re2 redis uvicorn uvloop httptools

# Worker-only dependencies (keep off proxy pods)
pip install onnxruntime tokenizers numpy faiss-cpu
```

Fetch the quantized embedding model and tokenizer:

```bash
mkdir -p models && cd models
curl -LO https://github.com/your-org/aegis-dlp-proxy/releases/latest/download/minilm-l6-int8.onnx
curl -LO https://github.com/your-org/aegis-dlp-proxy/releases/latest/download/tokenizer.json
cd ..
```

Launch the twin processes:

```bash
# Terminal 1 — proxy (critical path)
uvicorn proxy:app --loop uvloop --http httptools --workers 4 --port 8080

# Terminal 2 — Tier-2 semantic worker
python worker.py
```

Point any SDK at Aegis:

```python
import anthropic

client = anthropic.Anthropic(
    base_url="http://aegis.internal:8080/anthropic",
    default_headers={"X-Org-User-Id": sso_subject},
)
```

## Privacy-First Design

Aegis is engineered so that the DLP layer itself can never become the breach.

**Cryptographic references, not content.** Every audit record stores the SHA-256 digest of the *redacted* outbound payload. This enables deduplication, forensic correlation, and incident timelines without retaining a single byte of prompt content in the audit database. The original sensitive values — the matched key, the SSN, the code — are never written anywhere; only their classification type and character span count survive.

**Ephemeral Tier-2 handoff.** Payloads awaiting semantic analysis are staged in Redis under a **hard 5-minute TTL** (`SETEX`, 300s) and consumed with an atomic `GETDEL` — the content is destroyed the instant the worker reads it, or expires automatically if the worker never does. Under no failure mode does staged content outlive the TTL or reach persistent storage.

**Structured, minimal audit schema.** Records are validated against a strict JSON Schema (`additionalProperties: false`) enumerating exactly what may be logged: request ID, timestamp, pseudonymizable user ID, provider, model, token usage, latency, classification flags, and retention class. There is no free-text field into which content could leak.

**Tiered retention.** A `retention_class` field drives ClickHouse TTL policies — standard records age out at 12 months; compliance-flagged records persist 36 months for regulatory review windows, then expire automatically.

**Fail-safe posture.** Audit-pipeline failures never break traffic (alerting is metrics-driven), and redaction failures fail *closed*: a payload that cannot be scanned is not forwarded.

## Audit Record Example

```json
{
  "schema_version": "1.0",
  "request_id": "9f2c4a1e8b7d4e21a6c3f0d5e8a17b42",
  "timestamp": 1755273600.412,
  "user_id": "sso|brandon.k",
  "provider": "anthropic",
  "model": "claude-sonnet-4-6",
  "payload_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "proxy_latency_ms": 3.184,
  "usage": { "input_tokens": 1204, "output_tokens": 512 },
  "classification": {
    "flags": ["AWS_ACCESS_KEY", "EMAIL"],
    "redaction_count": 3,
    "code_heuristic": true,
    "semantic_status": "clear",
    "similarity": 0.4121
  },
  "retention_class": "standard_12m"
}
```

## Compliance Alignment

| Obligation | Aegis mechanism |
|---|---|
| EU AI Act Art. 10 — data governance | Redaction-before-egress; content-free audit trail |
| EU AI Act Art. 12 — record-keeping | Append-only ClickHouse audit log, schema-versioned, tiered retention |
| NIST AI RMF — MAP | Per-request classification flags and provider/model inventory |
| NIST AI RMF — GOVERN | Enforced egress policy; pseudonymizable principals; fail-closed scanning |

> Aegis is an engineering control that supports compliance programs; it is not legal advice, and deploying it does not by itself constitute conformity with any regulation. Validate against your own DPIA and counsel.

## License

Apache-2.0

---

**Aegis DLP Proxy** — because the fastest way to leak your codebase is an unwatched `POST` to someone else's API.
