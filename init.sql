CREATE TABLE IF NOT EXISTS default.audit_logs (
    schema_version String,
    request_id String,
    timestamp DateTime64(3, 'UTC'),
    user_id String,
    provider String,
    model String,
    payload_sha256 String,
    proxy_latency_ms Float64,
    input_tokens UInt32,
    output_tokens UInt32,
    classification_flags Array(String),
    redaction_count UInt16,
    code_heuristic UInt8,
    semantic_status String,
    similarity Float32,
    retention_class String
) ENGINE = ReplacingMergeTree()
ORDER BY (retention_class, timestamp, request_id);
