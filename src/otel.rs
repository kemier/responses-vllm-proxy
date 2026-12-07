//! OpenTelemetry span tracing (OTLP/HTTP) — the trace/span/parent_id model
//! from interview/tracing.md applied to this proxy.
//!
//! Enabled when `OTEL_TRACES_ENDPOINT` is set
//! (e.g. `http://localhost:4318/v1/traces` for otel-desktop-viewer / Jaeger)
//! and/or when both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.
//! Langfuse gets `{LANGFUSE_HOST}/api/public/otel/v1/traces` (default host
//! `https://cloud.langfuse.com`) with Basic auth. The two can run together.
//! Values come from the process environment, then `./.env`, then
//! `../agent-core/.env` (the agent-cli env file). An explicit
//! `LANGFUSE_ENV_FILE` is checked first. When nothing is set the global
//! tracer provider stays NoOp and every helper below is inert.
//!
//! Span tree per request (the agent span vocabulary from tracing.md Q2):
//!
//!   POST /v1/responses      Server span — gen_ai.request.model = the alias
//!                            the client asked for
//!     └─ upstream.chat      Client span — gen_ai.response.model = the backend
//!                            this proxy actually resolved the alias to
//!
//! The requested-vs-resolved model pair is the gen_ai convention that closes
//! the map-Q52 "model only recorded at session level" gap: this proxy rewrites
//! aliases, so it is the one place both names are known.
//!
//! Failure attribution (tracing.md Q7): the first span with status=Error in
//! the tree names the layer that broke — proxy-side rejection (invalid JSON /
//! throttle / context overflow) marks the root span; an upstream transport
//! error or non-2xx marks the child.

use opentelemetry::propagation::{Extractor, TextMapPropagator};
use opentelemetry::trace::{SpanKind, Status, TraceContextExt, Tracer};
use opentelemetry::{global, Context, KeyValue};
use opentelemetry_otlp::{SpanExporter, WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::trace::SdkTracerProvider;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::task_local;

// ─── Inbound trace context (task-local) ─────────────────────────────────────
//
// `conn_id_middleware` (main.rs) extracts the W3C `traceparent`/`tracestate`
// headers of every request and scopes them here, so `server_span` can join
// the caller's trace (e.g. agent-core's chat span) without every handler
// threading HeaderMap through. Same capture-then-rescope discipline as the
// logger's CONN_ID/CLIENT_TAG task-locals: `tokio::spawn` does not inherit
// them, spawned tasks that need them must re-scope explicitly.
task_local! {
    static TRACE_PARENT: Option<String>;
    static TRACE_STATE: Option<String>;
}

/// Run `f` with an inbound trace-context scope. `None` values start fresh
/// traces (no remote parent).
pub async fn set_trace_context<F, R>(
    traceparent: Option<&str>,
    tracestate: Option<&str>,
    f: F,
) -> R
where
    F: std::future::Future<Output = R>,
{
    TRACE_PARENT
        .scope(
            traceparent.map(|s| s.to_string()),
            TRACE_STATE.scope(tracestate.map(|s| s.to_string()), f),
        )
        .await
}

/// The ambient inbound `traceparent`, if the current task is inside a
/// `set_trace_context` scope.
pub fn current_traceparent() -> Option<String> {
    TRACE_PARENT.try_get().ok().flatten()
}

const TRACING_KEYS: &[&str] = &[
    "OTEL_TRACES_ENDPOINT",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
];

struct TracingConfig {
    otel_endpoint: String,
    langfuse_public: String,
    langfuse_secret: String,
    langfuse_host: String,
}

impl TracingConfig {
    /// Process environment wins. Files only fill keys that are still empty.
    fn load() -> Self {
        let mut values: HashMap<String, String> = HashMap::new();
        for key in TRACING_KEYS {
            if let Some(value) = std::env::var(key).ok().map(|s| s.trim().to_string()) {
                if !value.is_empty() {
                    values.insert((*key).to_string(), value);
                }
            }
        }
        for path in dotenv_candidates() {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for (key, value) in parse_tracing_env(&text) {
                values.entry(key).or_insert(value);
            }
        }
        let langfuse_host = values
            .remove("LANGFUSE_HOST")
            .or_else(|| values.remove("LANGFUSE_BASE_URL"))
            .unwrap_or_default();
        Self {
            otel_endpoint: values.remove("OTEL_TRACES_ENDPOINT").unwrap_or_default(),
            langfuse_public: values.remove("LANGFUSE_PUBLIC_KEY").unwrap_or_default(),
            langfuse_secret: values.remove("LANGFUSE_SECRET_KEY").unwrap_or_default(),
            langfuse_host,
        }
    }
}

fn dotenv_candidates() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(explicit) = std::env::var("LANGFUSE_ENV_FILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        paths.push(PathBuf::from(explicit));
    }
    paths.push(PathBuf::from(".env"));
    paths.push(PathBuf::from("../agent-core/.env"));
    paths
}

fn parse_tracing_env(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if !TRACING_KEYS.contains(&key) {
            continue;
        }
        let mut value = value.trim();
        let bytes = value.as_bytes();
        if bytes.len() >= 2
            && ((bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
                || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\''))
        {
            value = &value[1..value.len() - 1];
        }
        if value.is_empty() {
            continue;
        }
        out.push((key.to_string(), value.to_string()));
    }
    out
}

fn langfuse_traces_url(host: &str) -> String {
    let base = host.trim_end_matches('/');
    if base.ends_with("/v1/traces") {
        return base.to_string();
    }
    if base.ends_with("/api/public/otel") {
        return format!("{base}/v1/traces");
    }
    format!("{base}/api/public/otel/v1/traces")
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    let mut index = 0;
    while index + 3 <= input.len() {
        let n = ((input[index] as u32) << 16)
            | ((input[index + 1] as u32) << 8)
            | (input[index + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        index += 3;
    }
    match input.len() - index {
        1 => {
            let n = (input[index] as u32) << 16;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((input[index] as u32) << 16) | ((input[index + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn build_exporter(
    endpoint: &str,
    headers: Option<HashMap<String, String>>,
) -> Result<SpanExporter, opentelemetry_otlp::ExporterBuildError> {
    let mut builder = SpanExporter::builder().with_http().with_endpoint(endpoint);
    if let Some(headers) = headers {
        builder = builder.with_headers(headers);
    }
    builder.build()
}

fn langfuse_exporter(config: &TracingConfig) -> Result<Option<SpanExporter>, String> {
    let has_public = !config.langfuse_public.is_empty();
    let has_secret = !config.langfuse_secret.is_empty();
    if !has_public && !has_secret {
        return Ok(None);
    }
    if !has_public || !has_secret {
        return Err(
            "Langfuse tracing needs both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY".to_string(),
        );
    }
    let host = if config.langfuse_host.is_empty() {
        "https://cloud.langfuse.com"
    } else {
        config.langfuse_host.as_str()
    };
    let token =
        base64_encode(format!("{}:{}", config.langfuse_public, config.langfuse_secret).as_bytes());
    let mut headers = HashMap::new();
    headers.insert("Authorization".to_string(), format!("Basic {token}"));
    headers.insert("x-langfuse-ingestion-version".to_string(), "4".to_string());
    build_exporter(&langfuse_traces_url(host), Some(headers))
        .map(Some)
        .map_err(|err| format!("failed to build Langfuse OTLP exporter: {err}"))
}

/// Install the OTLP/HTTP span pipeline.
/// Uses the simple (synchronous) exporter: spans are flushed as soon as
/// they end, so a dev run shows every request in the web UI without waiting
/// for a batch to fill or for process exit.
///
/// A collector endpoint and Langfuse are independent destinations. If either
/// one is configured and its exporter cannot be built, tracing stays off
/// and the error is logged — the proxy still serves traffic.
pub fn init_from_env() -> Option<SdkTracerProvider> {
    let config = TracingConfig::load();
    let mut builder = SdkTracerProvider::builder();
    let mut installed = false;

    if !config.otel_endpoint.is_empty() {
        match build_exporter(&config.otel_endpoint, None) {
            Ok(exporter) => {
                builder = builder.with_simple_exporter(exporter);
                installed = true;
            }
            Err(err) => {
                crate::logger::error("otel", &format!("failed to build OTLP exporter: {err}"));
                return None;
            }
        }
    }

    match langfuse_exporter(&config) {
        Ok(Some(exporter)) => {
            builder = builder.with_simple_exporter(exporter);
            installed = true;
        }
        Ok(None) => {}
        Err(message) => {
            crate::logger::error("otel", &message);
            return None;
        }
    }

    if !installed {
        return None;
    }
    let provider = builder.build();
    global::set_tracer_provider(provider.clone());
    Some(provider)
}

struct PairExtractor<'a> {
    traceparent: Option<&'a str>,
    tracestate: Option<&'a str>,
}

impl Extractor for PairExtractor<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        match key {
            "traceparent" => self.traceparent,
            "tracestate" => self.tracestate,
            _ => None,
        }
    }

    fn keys(&self) -> Vec<&str> {
        let mut keys = Vec::new();
        if self.traceparent.is_some() {
            keys.push("traceparent");
        }
        if self.tracestate.is_some() {
            keys.push("tracestate");
        }
        keys
    }
}

/// Server span whose parent is the incoming W3C `traceparent` (agent-cli's
/// chat span). A missing or illegal header starts a new trace.
pub fn server_span_with_traceparent(
    name: &str,
    traceparent: Option<&str>,
    tracestate: Option<&str>,
    attrs: Vec<KeyValue>,
) -> Context {
    let parent = TraceContextPropagator::new().extract(&PairExtractor {
        traceparent,
        tracestate,
    });
    let tracer = global::tracer("vllm-proxy");
    let span = tracer
        .span_builder(name.to_string())
        .with_kind(SpanKind::Server)
        .with_attributes(attrs)
        .start_with_context(&tracer, &parent);
    parent.with_span(span)
}

/// Start a root span (one per request lifecycle) and return its context.
/// The span ends when the context is dropped — i.e. on every return path
/// of the handler, which is why handlers can early-return freely.
pub fn root_span(name: &str, kind: SpanKind, attrs: Vec<KeyValue>) -> Context {
    let tracer = global::tracer("vllm-proxy");
    let span = tracer
        .span_builder(name.to_string())
        .with_kind(kind)
        .with_attributes(attrs)
        .start(&tracer);
    Context::current().with_span(span)
}

/// Start a child span under `parent` and return the child context, so
/// grandchildren inherit the tree link (start_with_context is the explicit
/// parent threading — the OTel equivalent of this repo's conn_id capture-
/// then-reattach discipline in logger.rs).
pub fn child_span(parent: &Context, name: &str, kind: SpanKind, attrs: Vec<KeyValue>) -> Context {
    let tracer = global::tracer("vllm-proxy");
    let span = tracer
        .span_builder(name.to_string())
        .with_kind(kind)
        .with_attributes(attrs)
        .start_with_context(&tracer, parent);
    parent.with_span(span)
}

/// Attach attributes to the span of `cx` (e.g. the resolved model after
/// alias resolution).
pub fn add_attrs(cx: &Context, attrs: Vec<KeyValue>) {
    cx.span().set_attributes(attrs);
}

/// Mark the span of `cx` as failed — the web UI renders it red and the
/// first failing span in the tree is the layer attribution.
pub fn mark_error(cx: &Context, description: &str) {
    cx.span().set_status(Status::error(description.to_string()));
}

/// String attribute shorthand (callers stay free of OTel type imports).
pub fn kv(key: &str, value: &str) -> KeyValue {
    KeyValue::new(key.to_string(), value.to_string())
}

/// Server-kind root span (the inbound HTTP request boundary). When the
/// current task carries an inbound W3C `traceparent` (set by
/// `conn_id_middleware` via `set_trace_context`), the span joins the
/// caller's trace instead of starting a new one.
pub fn server_span(name: &str, attrs: Vec<KeyValue>) -> Context {
    if let Some(traceparent) = current_traceparent() {
        let tracestate = TRACE_STATE.try_get().ok().flatten();
        return server_span_with_traceparent(name, Some(&traceparent), tracestate.as_deref(), attrs);
    }
    root_span(name, SpanKind::Server, attrs)
}

/// Client attribution attrs from the ambient `CLIENT_TAG` task-local
/// (set by `conn_id_middleware`). Tag form is `name/id`; unknown callers
/// (background tasks) simply get no attrs. Langfuse can then filter spans
/// by client type without parsing span names.
pub fn client_attrs() -> Vec<KeyValue> {
    let Some(tag) = crate::logger::current_client_tag() else {
        return vec![];
    };
    let (name, id) = tag.split_once('/').unwrap_or((&tag, ""));
    vec![
        kv("client.name", name),
        kv("client.id", id),
        kv("client.tag", &tag),
    ]
}

/// Client-kind child span (an outbound call to the upstream vLLM).
pub fn client_span(parent: &Context, name: &str, attrs: Vec<KeyValue>) -> Context {
    child_span(parent, name, SpanKind::Client, attrs)
}

/// Sampling params the client actually sent (gen_ai.request.* convention).
/// Recorded only when the key is present in the request body — absent means
/// "backend default", which must stay distinguishable from "explicitly zero".
pub fn sampling_attrs(request: &Value) -> Vec<KeyValue> {
    let mut attrs: Vec<KeyValue> = vec![];
    for (json_key, attr_name) in [
        ("temperature", "gen_ai.request.temperature"),
        ("top_p", "gen_ai.request.top_p"),
        ("max_tokens", "gen_ai.request.max_tokens"),
    ] {
        if let Some(v) = request.get(json_key) {
            if let Some(f) = v.as_f64() {
                attrs.push(kv(attr_name, &format!("{}", f)));
            } else if let Some(s) = v.as_str() {
                attrs.push(kv(attr_name, s));
            }
        }
    }
    attrs
}

/// Attempt count on the upstream child span (Q52 "attempt count" gap):
/// how many tries send_upstream_retry used before this response landed.
pub fn attempt_attrs(attempts: u32) -> Vec<KeyValue> {
    vec![kv("proxy.attempt_count", &format!("{}", attempts))]
}

/// Estimated input tokens on the root span (Q52 "token counts" gap, partial):
/// the proxy's own estimate — exact upstream usage on the streaming path
/// lives inside the spawned SSE task and stays a documented gap.
pub fn estimated_input_attrs(estimated: usize) -> Vec<KeyValue> {
    vec![kv(
        "proxy.estimated_input_tokens",
        &format!("{}", estimated),
    )]
}

/// Config fingerprint backing proxy.config.version (Q52 "config version"
/// gap): written once at startup from an FNV-1a hash of the raw config
/// bytes, read by every root span. Mutex<Option<String>> is the simplest
/// write-once that keeps the getter total when hashing failed.
static CONFIG_VERSION: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

pub fn set_config_version(version: String) {
    let mut slot = CONFIG_VERSION.lock().unwrap();
    *slot = Some(version);
}

pub fn config_version() -> String {
    let slot = CONFIG_VERSION.lock().unwrap();
    (*slot).clone().unwrap_or_default()
}

/// Root-span attrs = operation name + config version (when the startup
/// fingerprint succeeded) + client attribution (when the request middleware
/// resolved one). Every root span gets these so a trace can be pinned to
/// the config.yaml revision and the client that triggered it.
pub fn root_span_attrs(operation: &str) -> Vec<KeyValue> {
    let mut attrs: Vec<KeyValue> = vec![kv("gen_ai.operation.name", operation)];
    let version = config_version();
    if !version.is_empty() {
        attrs.push(kv("proxy.config.version", &version));
    }
    attrs.extend(client_attrs());
    attrs
}

#[cfg(test)]
mod tests {
    use super::{base64_encode, langfuse_traces_url, parse_tracing_env};

    #[test]
    fn base64_matches_the_langfuse_auth_string() {
        assert_eq!(base64_encode(b"pk:sk"), "cGs6c2s=");
        assert_eq!(base64_encode(b"a"), "YQ==");
        assert_eq!(base64_encode(b"ab"), "YWI=");
    }

    #[test]
    fn langfuse_url_appends_the_otlp_traces_path() {
        assert_eq!(
            langfuse_traces_url("https://cloud.langfuse.com"),
            "https://cloud.langfuse.com/api/public/otel/v1/traces"
        );
        assert_eq!(
            langfuse_traces_url("http://127.0.0.1:3000/"),
            "http://127.0.0.1:3000/api/public/otel/v1/traces"
        );
        assert_eq!(
            langfuse_traces_url("http://127.0.0.1:3000/api/public/otel"),
            "http://127.0.0.1:3000/api/public/otel/v1/traces"
        );
    }

    #[test]
    fn dotenv_parser_keeps_only_tracing_keys() {
        let parsed = parse_tracing_env(
            r#"
            # comment
            AGENT_CORE_OPENAI_API_KEY=secret
            export LANGFUSE_PUBLIC_KEY="pk-lf-test"
            LANGFUSE_SECRET_KEY='sk-lf-test'
            LANGFUSE_HOST=http://127.0.0.1:3000
            "#,
        );
        assert_eq!(
            parsed,
            vec![
                ("LANGFUSE_PUBLIC_KEY".to_string(), "pk-lf-test".to_string()),
                ("LANGFUSE_SECRET_KEY".to_string(), "sk-lf-test".to_string()),
                (
                    "LANGFUSE_HOST".to_string(),
                    "http://127.0.0.1:3000".to_string()
                ),
            ]
        );
    }
}
