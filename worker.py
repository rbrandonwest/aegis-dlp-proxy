"""
Tier-2 semantic worker: ONNX MiniLM-L6 embedding without PyTorch/Transformers.

Deps: onnxruntime, tokenizers, numpy, faiss-cpu, redis, orjson

FAISS compatibility note: vectors are L2-normalized, so use
`faiss.IndexHNSWFlat(384, 32, faiss.METRIC_INNER_PRODUCT)` — inner product of
unit vectors == cosine similarity. Search scores come back in [-1, 1] directly;
no distance-to-similarity conversion needed.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_SEQ_LEN = 256          # MiniLM-L6 supports 512; 256 is faster and fine for code chunks
EMBED_DIM = 384
MODEL_PATH = "minilm-l6-int8.onnx"
TOKENIZER_PATH = "tokenizer.json"


def _build_session(path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Worker pods are single-purpose: let ORT use the cores it's given, but
    # cap inter-op to 1 — MiniLM is a single sequential graph.
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 0  # 0 = ORT decides from available cores
    return ort.InferenceSession(path, sess_options=opts,
                                providers=["CPUExecutionProvider"])


def _build_tokenizer(path: str) -> Tokenizer:
    tok = Tokenizer.from_file(path)
    # Do truncation in-library; padding we do ourselves per-batch so each
    # batch pads to its own max length, not a global 256.
    tok.enable_truncation(max_length=MAX_SEQ_LEN)
    tok.no_padding()
    return tok


SESSION: ort.InferenceSession = _build_session(MODEL_PATH)
TOKENIZER: Tokenizer = _build_tokenizer(TOKENIZER_PATH)

# Introspect the model once: some MiniLM exports omit token_type_ids.
_INPUT_NAMES: frozenset[str] = frozenset(i.name for i in SESSION.get_inputs())
_OUTPUT_NAME: str = SESSION.get_outputs()[0].name  # last_hidden_state


def _tokenize_batch(chunks: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode + right-pad to the longest sequence in *this* batch.

    Returns (input_ids, attention_mask), both int64 of shape (B, L).
    """
    encodings = TOKENIZER.encode_batch(chunks)
    batch_len = max(len(e.ids) for e in encodings)

    input_ids = np.zeros((len(encodings), batch_len), dtype=np.int64)
    attention_mask = np.zeros((len(encodings), batch_len), dtype=np.int64)

    for i, enc in enumerate(encodings):
        n = len(enc.ids)
        input_ids[i, :n] = enc.ids
        attention_mask[i, :n] = 1        # enc.attention_mask is all-1s pre-pad

    return input_ids, attention_mask


def _mean_pool(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Masked mean over the sequence axis.

    hidden:         (B, L, D) float32 — last_hidden_state
    attention_mask: (B, L)    int64
    returns:        (B, D)    float32
    """
    mask = attention_mask[:, :, None].astype(np.float32)      # (B, L, 1)
    summed = (hidden * mask).sum(axis=1)                       # (B, D)
    counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)  # (B, 1)
    return summed / counts


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """Unit-normalize rows so inner product == cosine similarity."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    np.clip(norms, 1e-12, None, out=norms)   # guard all-zero rows
    return vecs / norms


def embed(chunks: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed text chunks → (N, 384) float32, L2-normalized, C-contiguous.

    Batches internally so a large flagged payload (many chunks) doesn't
    allocate one enormous (N, L, D) activation tensor.
    """
    if not chunks:
        return np.empty((0, EMBED_DIM), dtype=np.float32)

    out = np.empty((len(chunks), EMBED_DIM), dtype=np.float32)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        input_ids, attention_mask = _tokenize_batch(batch)

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in _INPUT_NAMES:
            feeds["token_type_ids"] = np.zeros_like(input_ids)

        (hidden,) = SESSION.run([_OUTPUT_NAME], feeds)  # (B, L, D) float32
        out[start:start + len(batch)] = _mean_pool(hidden, attention_mask)

    return np.ascontiguousarray(_l2_normalize(out))
