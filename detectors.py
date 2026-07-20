"""
Tier-1 detection: linear-time regex (RE2) + validators + entropy.
Tier-2 worker at bottom: ONNX MiniLM embeddings vs FAISS index of internal code.

Design rule: Tier-1 blocks traffic, so every pattern must be high-precision.
Format-only matches for SSNs/cards are validated (area numbers, Luhn) before
they count as findings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

try:
    import re2 as re  # google-re2: guaranteed linear time, no backtracking
except ImportError:
    import re  # fallback for local dev


@dataclass(frozen=True, slots=True)
class Finding:
    type: str
    start: int
    end: int


# (name, pattern, validator or None)
_PATTERNS: list[tuple[str, str]] = [
    ("AWS_ACCESS_KEY",   r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("ANTHROPIC_KEY",    r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
    ("OPENAI_KEY",       r"\bsk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}\b"),
    ("GITHUB_TOKEN",     r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    ("SLACK_TOKEN",      r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    ("PRIVATE_KEY_PEM",  r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ("JWT",              r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
    ("EMAIL",            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ("SSN",              r"\b\d{3}-\d{2}-\d{4}\b"),
    ("CREDIT_CARD",      r"\b(?:\d[ \-]?){13,19}\b"),
    ("PHONE_E164",       r"\+[1-9]\d{7,14}\b"),
    ("GENERIC_SECRET",   r"(?i)\b(?:api[_\-]?key|secret|token|passwd|password)\b[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9+/=_\-]{16,})"),
]


def _luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    checksum = 0
    for i, n in enumerate(reversed(d)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        checksum += n
    return checksum % 10 == 0


def _ssn_ok(s: str) -> bool:
    area = int(s[:3])
    return area not in (0, 666) and area < 900 and s[4:6] != "00" and s[7:] != "0000"


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: dict[str, int] = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


class Tier1Scanner:
    def __init__(self) -> None:
        self._compiled = [(name, re.compile(pat)) for name, pat in _PATTERNS]

    def scan(self, text: str) -> list[Finding]:
        findings: list[Finding] = []
        for name, rx in self._compiled:
            for m in rx.finditer(text):
                span = m.group(0)
                if name == "CREDIT_CARD" and not _luhn_ok(span):
                    continue
                if name == "SSN" and not _ssn_ok(span):
                    continue
                if name == "GENERIC_SECRET" and _entropy(m.group(1)) < 4.0:
                    continue  # low-entropy value ≈ probably a placeholder
                findings.append(Finding(name, m.start(), m.end()))
        return findings

    @staticmethod
    def redact(text: str, findings: list[Finding]) -> str:
        """Single-pass span replacement, right-to-left so offsets stay valid."""
        out = text
        for f in sorted(findings, key=lambda f: f.start, reverse=True):
            out = f"{out[:f.start]}[REDACTED:{f.type}]{out[f.end:]}"
        return out


# Cheap heuristic gate for Tier-2 dispatch — microseconds, not milliseconds.
_CODE_TOKENS = ("def ", "class ", "import ", "function ", "=> ", "public ",
                "private ", "return ", "#include", "SELECT ", "};")


def looks_like_code(text: str, threshold: int = 3) -> bool:
    return sum(text.count(t) for t in _CODE_TOKENS) >= threshold


# ─────────────────────────────────────────────────────────────────────────────
# Tier-2 worker (separate process): consume dlp:semantic, embed, match FAISS.
# Deps: onnxruntime, faiss-cpu, tokenizers, redis
# ─────────────────────────────────────────────────────────────────────────────
SEMANTIC_WORKER = """
import faiss, numpy as np, orjson, redis, onnxruntime as ort
from tokenizers import Tokenizer

INDEX = faiss.read_index("internal_code.hnsw")      # built nightly from repos
SESSION = ort.InferenceSession("minilm-l6-int8.onnx")
TOK = Tokenizer.from_file("tokenizer.json")
THRESHOLD = 0.87                                     # tune on labeled samples
r = redis.Redis()

def embed(chunks: list[str]) -> np.ndarray:
    enc = [TOK.encode(c) for c in chunks]
    # ... batch pad, run SESSION, mean-pool, L2-normalize ...
    ...

def handle(request_id: str) -> None:
    text = r.getdel(f"dlp:pending:{request_id}")
    if text is None:
        return
    chunks = [text[i:i+1500] for i in range(0, len(text), 1200)]  # overlap 300
    vecs = embed([c.decode() for c in [text]])
    dist, _ = INDEX.search(vecs, k=1)
    sim = float(1 - dist.min())
    status = "match" if sim >= THRESHOLD else "clear"
    r.xadd("dlp:audit", {"doc": orjson.dumps({
        "schema_version": "1.0", "request_id": request_id,
        "event": "semantic_result",
        "classification": {"semantic_status": status,
                           "similarity": round(sim, 4)},
    })})

while True:
    for _sid, fields in r.xreadgroup("t2", "w1", {"dlp:semantic": ">"},
                                     count=16, block=2000) or []:
        for _id, f in fields:
            handle(f[b"request_id"].decode())
"""
