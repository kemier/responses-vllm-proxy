//! OpenTelemetry span tracing (OTLP/HTTP) — the trace/span/parent_id model
//! from interview/tracing.md applied to this proxy.
//!
//! Enabled when `OTEL_TRACES_ENDPOINT` is set
//! (e.g. `http://localhost:4318/v1/traces` for otel-desktop-viewer / Jaeger)
//! and/or when both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.
//! Langfuse gets `{LANGFUSE_HOST}/api/public/otel/v1/traces` (default host
//! `https://cloud.langfuse.com`) with Basic auth. The two can run together.
//! Values come from the process environment, then `./.env`, then
//! `../agent-core/.env` (the agent-cli env file), then the machine-level
//! `~/.config/langfuse/env` (the same file partner-platform's tracing reads
//! by default). An explicit `LANGFUSE_ENV_FILE` is checked first. When
//! nothing is set the global tracer provider stays NoOp and every helper
//! below is inert.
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
    /// Logical conversation this request belongs to, from the inbound
    /// `x-session-id`. Separate from the connection id on purpose: one
    /// conversation spans many connections, and one connection can carry
    /// several (codex reuses a socket, the CLI opens one per turn).
    static SESSION_ID: Option<String>;
}

/// Run `f` with an inbound trace-context scope. `None` values start fresh
/// traces (no remote parent).
pub async fn set_trace_context<F, R>(traceparent: Option<&str>, tracestate: Option<&str>, f: F) -> R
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

/// Run `f` with the inbound logical session id in scope.
pub async fn set_session_id<F, R>(session_id: Option<&str>, f: F) -> R
where
    F: std::future::Future<Output = R>,
{
    SESSION_ID.scope(session_id.map(|s| s.to_string()), f).await
}

/// The ambient inbound session id, if the current task is inside a
/// `set_session_id` scope.
pub fn current_session_id() -> Option<String> {
    SESSION_ID.try_get().ok().flatten()
}

/// The ambient inbound `traceparent`, if the current task is inside a
/// `set_trace_context` scope.
pub fn current_traceparent() -> Option<String> {
    TRACE_PARENT.try_get().ok().flatten()
}

/// The trace id this request belongs to, as 32 lowercase hex characters — the
/// form the OTLP/UI side uses, so a log line can be pasted straight into
/// Jaeger/Tempo/Langfuse.
///
/// Two sources, in order:
///
/// 1. the span active on the current task (`Context::current()`), when some
///    caller attached one;
/// 2. the inbound W3C `traceparent` captured by `conn_id_middleware`.
///
/// Source 2 is what makes this work at all today: this module threads span
/// contexts *explicitly* (`child_span(parent, ..)` returns the child context
/// and handlers carry it), and an explicitly threaded context is never
/// attached to the task — so `Context::current()` is empty for exactly the
/// requests we care about. Measured on the mock-backed e2e: the request was
/// traced and the span tree in Langfuse was correct, yet every log line had no
/// trace field, because the lookup only asked the ambient context.
///
/// `None` when neither is available (background tasks, health checks, or a
/// client that sent no traceparent while tracing is off).
pub fn current_trace_id() -> Option<String> {
    let span_context = Context::current().span().span_context().clone();
    if span_context.is_valid() {
        return Some(span_context.trace_id().to_string());
    }
    // `00-<32 hex>-<16 hex>-<2 hex>`; the trace id is field 1.
    let inbound = TRACE_PARENT.try_get().ok().flatten()?;
    let trace_id = inbound.split('-').nth(1)?;
    if trace_id.len() == 32 && trace_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trace_id.to_ascii_lowercase())
    } else {
        None
    }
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
    // Machine-level fallback, last: `~/.config/langfuse/env` — the same file
    // partner-platform's tracing reads by default. `TracingConfig::load` is
    // first-file-wins, so a repo that ships its own `.env` is never silently
    // overridden by the home directory.
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        paths.push(PathBuf::from(home).join(".config/langfuse/env"));
    }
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
///
/// **Batch, not simple.** The simple (synchronous) exporter looks tempting
/// because spans show up in the UI immediately, but it exports on the thread
/// that *ends* the span — which here is always a tokio worker. The blocking
/// reqwest client inside the OTLP exporter calls `block_on`, which builds a
/// nested current-thread runtime; dropping that runtime inside an async
/// context panics with "Cannot drop a runtime in a context where blocking is
/// not allowed". The observable symptom is not a bad trace: the panic takes
/// down the handler task and the client gets an empty reply (reproduced
/// 2026-12-11 on the mock-backed instance: `http=000 bytes=0` on the very
/// first traced request, with the panic on `tokio-rt-worker`). So the choice
/// is not latency-vs-batching, it is works-vs-panics.
///
/// The batch processor moves export to its own thread, and `main`'s shutdown
/// path already flushes the provider, so nothing is lost at exit.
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
                builder = builder.with_batch_exporter(exporter);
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
            builder = builder.with_batch_exporter(exporter);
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
///
/// Every child gets the ambient request attributes (emitter identity, client
/// tag, session id) prepended. Attributes are per-span in OTel and Langfuse
/// does not inherit them from the parent observation, so a child without
/// `langfuse.session.id` shows up as session-less even when its parent has
/// one — which is exactly what happened to the upstream `chat <backend>`
/// span. Prepended rather than appended so callers can still override.
pub fn child_span(parent: &Context, name: &str, kind: SpanKind, attrs: Vec<KeyValue>) -> Context {
    let mut all = ambient_attrs();
    all.extend(attrs);
    let tracer = global::tracer("vllm-proxy");
    let span = tracer
        .span_builder(name.to_string())
        .with_kind(kind)
        .with_attributes(all)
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
        return server_span_with_traceparent(
            name,
            Some(&traceparent),
            tracestate.as_deref(),
            attrs,
        );
    }
    root_span(name, SpanKind::Server, server_root_attrs(name, attrs))
}

/// Attributes for a span that roots its own trace (no inbound traceparent:
/// bare callers and the claude path). Langfuse renders nameless traces as
/// "undefined" in the UI, so the route name becomes the trace name. The
/// join path must NOT carry this — there the caller's root owns the name.
pub fn server_root_attrs(name: &str, attrs: Vec<KeyValue>) -> Vec<KeyValue> {
    let mut all = attrs;
    all.push(kv("langfuse.trace.name", name));
    all
}

/// Attributes every span of a request should carry, whatever its kind:
/// emitter identity (`client_attrs`) plus the logical session.
///
/// `langfuse.session.id` is here, not only on the root span, because Langfuse
/// resolves the session per observation — a child span does not inherit its
/// parent's. Without it a conversation splits in the Sessions view: the
/// caller's spans under its session, this proxy's spans under none (measured
/// 2026-12-11, 43 turns, both the server and upstream spans affected).
fn ambient_attrs() -> Vec<KeyValue> {
    let mut attrs = client_attrs();
    if let Some(session_id) = current_session_id() {
        attrs.extend(session_attrs(&session_id));
    }
    attrs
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
        // Propagation (docs #propagating-attributes): emitter identity on EVERY
        // span, including the upstream client spans.
        kv("langfuse.version", env!("CARGO_PKG_VERSION")),
        kv("langfuse.release", env!("CARGO_PKG_VERSION")),
        kv(
            "langfuse.environment",
            &std::env::var("VLLM_PROXY_ENV").unwrap_or_else(|_| "default".to_string()),
        ),
        // Trace Tags column: which client produced this row (same key shape as
        // the vscode-acp / happier / agent-core emitters use).
        kv("langfuse.trace.tags", &format!("[\"client:{name}\"]")),
    ]
}

/// Client-kind child span (an outbound call to the upstream vLLM).
pub fn client_span(parent: &Context, name: &str, attrs: Vec<KeyValue>) -> Context {
    child_span(parent, name, SpanKind::Client, attrs)
}

/// Attrs for the outbound `upstream.chat` client span: the model this proxy
/// actually resolved to, plus the explicit Langfuse observation type. Per the
/// OTel mapping docs a recognized `langfuse.observation.type` always wins
/// over inference; left unset, a gen_ai model attribute infers `generation`
/// anyway — explicit is cheaper to trust than inferred when we already know
/// what the span is.
pub fn upstream_chat_attrs(backend_model: &str) -> Vec<KeyValue> {
    vec![
        kv("gen_ai.request.model", backend_model),
        kv("langfuse.observation.type", "generation"),
    ]
}

/// `langfuse.session.id` — groups one conversation's turns in Langfuse's
/// session view (the OTel mapping also accepts `session.id` /
/// `gen_ai.conversation.id`). An empty id produces no attrs.
pub fn session_attrs(session_id: &str) -> Vec<KeyValue> {
    if session_id.trim().is_empty() {
        return vec![];
    }
    vec![kv("langfuse.session.id", session_id)]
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

/// `langfuse.observation.completion_start_time` = now (UTC ISO). Langfuse's
/// Time To First Token column = this − span start; stamped on the first
/// streamed chunk so streaming generation rows get a TTFT value.
pub fn completion_start_attrs() -> Vec<KeyValue> {
    let now = chrono::Utc::now();
    let iso = now.to_rfc3339().replace("+00:00", "Z");
    vec![kv("langfuse.observation.completion_start_time", &iso)]
}

/// `gen_ai.tool.definitions` — the tool NAMES offered to the model in this
/// request (chat/completions `tools[].function.name`, Anthropic/Responses
/// `tools[].name`). Langfuse's "Available Tools" filters match on this
/// attribute; without it a session's rows never show up under those filters.
/// Names only (not full schemas): the filter counts them, schemas would bloat
/// every span.
pub fn tool_definitions_attrs(request: &Value) -> Vec<KeyValue> {
    let mut names: Vec<String> = vec![];
    let tools = request.get("tools").and_then(|t| t.as_array());
    if let Some(tools) = tools {
        for tool in tools {
            let name = tool
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| tool.get("name"))
                .and_then(|v| v.as_str());
            if let Some(name) = name {
                names.push(name.to_string());
            }
        }
    }
    if names.is_empty() {
        return vec![];
    }
    names.truncate(64);
    vec![kv(
        "gen_ai.tool.definitions",
        &serde_json::to_string(&names).unwrap_or_default(),
    )]
}

/// Usage tokens on the root span → Langfuse `usage_details` (and cost once a
/// model definition with prices matches). Empty when all zero (nothing to show).
pub fn usage_attrs(prompt: i64, completion: i64, total: i64) -> Vec<KeyValue> {
    usage_attrs_with_cache(prompt, completion, total, 0)
}

/// Same as [usage_attrs] plus the cached-prompt subset, which feeds Langfuse's
/// Cached Input Tokens / Cached Input Cost filters (`gen_ai.usage.cache_read.
/// input_tokens` is the semconv attribute their ingestion reads).
pub fn usage_attrs_with_cache(
    prompt: i64,
    completion: i64,
    total: i64,
    cached: i64,
) -> Vec<KeyValue> {
    if prompt <= 0 && completion <= 0 && total <= 0 {
        return vec![];
    }
    let mut attrs = vec![];
    if prompt > 0 {
        attrs.push(kv("gen_ai.usage.input_tokens", &prompt.to_string()));
    }
    if completion > 0 {
        attrs.push(kv("gen_ai.usage.output_tokens", &completion.to_string()));
    }
    if total > 0 {
        attrs.push(kv("gen_ai.usage.total_tokens", &total.to_string()));
    }
    if cached > 0 {
        attrs.push(kv(
            "gen_ai.usage.cache_read.input_tokens",
            &cached.to_string(),
        ));
    }
    attrs
}

/// Parse an SSE `data:` line (or raw JSON) and pull a chat-completions
/// `usage` object out of it. Returns None when the line carries none.
pub fn scan_usage_line(line: &str) -> Option<(i64, i64, i64, i64)> {
    let payload = line
        .trim()
        .strip_prefix("data:")
        .unwrap_or(line.trim())
        .trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let parsed: Value = serde_json::from_str(payload).ok()?;
    let usage = parsed.get("usage")?;
    let get = |key: &str| usage.get(key).and_then(|v| v.as_i64()).unwrap_or(0);
    let (p, c, t) = (
        get("prompt_tokens"),
        get("completion_tokens"),
        get("total_tokens"),
    );
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    if p == 0 && c == 0 && t == 0 {
        return None;
    }
    Some((p, c, t, cached))
}

/// Usage attrs from a buffered non-streaming upstream response body.
pub fn usage_attrs_from_body(body: &[u8]) -> Vec<KeyValue> {
    match serde_json::from_slice::<Value>(body) {
        Ok(v) => usage_attrs_from_value(&v),
        Err(_) => vec![],
    }
}

/// Usage attrs from an already-parsed upstream Chat Completions body.
pub fn usage_attrs_from_value(body: &Value) -> Vec<KeyValue> {
    let usage = match body.get("usage") {
        Some(u) => u,
        None => return vec![],
    };
    let get = |key: &str| usage.get(key).and_then(|v| v.as_i64()).unwrap_or(0);
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    usage_attrs_with_cache(
        get("prompt_tokens"),
        get("completion_tokens"),
        get("total_tokens"),
        cached,
    )
}

/// Attempt count on the upstream child span (Q52 "attempt count" gap):
/// how many tries send_upstream_retry used before this response landed.
pub fn attempt_attrs(attempts: u32) -> Vec<KeyValue> {
    vec![kv("proxy.attempt_count", &format!("{}", attempts))]
}

/// System prompt of the request, extracted across shapes:
/// - OpenAI chat: `messages[role=system]`, content as string or content-part array
/// - Anthropic Messages: top-level `system`, string or `[{type:text,text}]` array
/// - OpenAI Responses: top-level `instructions`, string or part array
///
/// Concatenated with newlines; empty when the request carries none.
pub fn extract_system_prompt(request: &Value) -> String {
    let mut chunks: Vec<String> = vec![];
    // Anthropic Messages: top-level `system`.
    if let Some(system) = request.get("system") {
        if let Some(s) = system.as_str() {
            chunks.push(s.to_string());
        } else if let Some(parts) = system.as_array() {
            chunks.push(join_texts(parts));
        }
    }
    // OpenAI Responses: top-level `instructions`.
    if let Some(instructions) = request.get("instructions") {
        if let Some(s) = instructions.as_str() {
            chunks.push(s.to_string());
        } else if let Some(parts) = instructions.as_array() {
            chunks.push(join_texts(parts));
        }
    }
    // OpenAI chat: system-role messages.
    if let Some(messages) = request.get("messages").and_then(|m| m.as_array()) {
        for msg in messages {
            if msg.get("role").and_then(|r| r.as_str()) != Some("system") {
                continue;
            }
            if let Some(content) = msg.get("content") {
                if let Some(s) = content.as_str() {
                    chunks.push(s.to_string());
                } else if let Some(parts) = content.as_array() {
                    chunks.push(join_texts(parts));
                }
            }
        }
    }
    chunks.join("\n")
}

fn text_of_part(part: &Value) -> Option<&str> {
    part.get("text")
        .and_then(|t| t.as_str())
        .or_else(|| part.as_str())
}

fn join_texts(parts: &[Value]) -> String {
    parts
        .iter()
        .filter_map(text_of_part)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Cap for the serialized generation input on a span (chars).
pub const TRACE_INPUT_CAP: usize = 65_536;

fn capped_attr(key: &str, s: &str) -> Vec<KeyValue> {
    if s.trim().is_empty() {
        return vec![];
    }
    let total = s.chars().count();
    let capped: String = s.chars().take(TRACE_INPUT_CAP).collect();
    let suffix = if total > TRACE_INPUT_CAP {
        "…[truncated]"
    } else {
        ""
    };
    vec![kv(key, &(capped + suffix))]
}

/// `langfuse.observation.input` — the request's chat turns as a normalized
/// message array (system first when the shape keeps it top-level), so the
/// Langfuse viewer renders the System / Input panels per generation step.
///
/// NOT `gen_ai.system_instructions`: Langfuse v4 ingestion drops that
/// attribute outright (verified 2026-12-07 — a sibling custom attribute in
/// the same `add_attrs` call lands in `events_core.metadata_names`, the
/// semconv one does not). The viewer's System panel derives from the
/// `role=system` message inside the input array.
///
/// Request-side only — the response stream is never touched. Gated by
/// config `trace-content` in the handlers.
pub fn observation_input_attrs(request: &Value) -> Vec<KeyValue> {
    let sys = extract_system_prompt(request);
    // OpenAI chat already carries the system turn inside `messages`; only the
    // top-level shapes (Anthropic `system`, Responses `instructions`) need a
    // synthesized system message, and doing it twice would duplicate the turn.
    let top_level_system = request.get("system").is_some() || request.get("instructions").is_some();
    let mut msgs: Vec<Value> = vec![];
    if top_level_system && !sys.trim().is_empty() {
        msgs.push(serde_json::json!({"role": "system", "content": sys}));
    }
    if let Some(messages) = request.get("messages").and_then(|m| m.as_array()) {
        msgs.extend(messages.iter().cloned());
    } else if let Some(input) = request.get("input") {
        match input {
            Value::Array(items) => msgs.extend(items.iter().cloned()),
            other => msgs.push(serde_json::json!({"role": "user", "content": other})),
        }
    }
    if msgs.is_empty() {
        return vec![];
    }
    capped_attr(
        "langfuse.observation.input",
        &serde_json::to_string(&msgs).unwrap_or_default(),
    )
}

/// `langfuse.observation.output` — the assistant reply of a non-streaming
/// completion, so the Langfuse viewer shows the Assistant panel per step.
///
/// Only wired where the response body is already in memory while the server
/// span is still alive (the non-streaming `/v1/responses` path). Streaming
/// passthroughs stay a documented gap: their spans end when the handler
/// returns (no explicit `end()`; the SDK span drops with its Context), and
/// tee-ing the hot forwarding path to accumulate text is not worth the risk.
pub fn observation_output_attrs(text: &str) -> Vec<KeyValue> {
    capped_attr("langfuse.observation.output", text)
}

/// First choice message content of an upstream Chat Completions body
/// (string or content-part array); empty when absent or not an object.
pub fn chat_completion_content(body: &Value) -> String {
    let content = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|ch| ch.get("message"))
        .and_then(|m| m.get("content"));
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => join_texts(parts),
        _ => String::new(),
    }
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
    let mut attrs: Vec<KeyValue> = vec![
        kv("gen_ai.operation.name", operation),
        // Langfuse queryable identity attrs (docs checklist): emitter version,
        // release and deployment environment.
        kv("langfuse.version", env!("CARGO_PKG_VERSION")),
        kv("langfuse.release", env!("CARGO_PKG_VERSION")),
        kv(
            "langfuse.environment",
            &std::env::var("VLLM_PROXY_ENV").unwrap_or_else(|_| "default".to_string()),
        ),
    ];
    let version = config_version();
    if !version.is_empty() {
        attrs.push(kv("proxy.config.version", &version));
    }
    attrs.extend(ambient_attrs());
    attrs
}

#[cfg(test)]
mod tests {
    use super::{
        base64_encode, chat_completion_content, extract_system_prompt, kv, langfuse_traces_url,
        observation_input_attrs, observation_output_attrs, parse_tracing_env, scan_usage_line,
        server_root_attrs, session_attrs, set_session_id, upstream_chat_attrs, usage_attrs,
        usage_attrs_from_body, usage_attrs_from_value, usage_attrs_with_cache, TRACE_INPUT_CAP,
    };

    // The inbound `x-session-id` must reach the span, otherwise a conversation
    // is split in the Langfuse Sessions view: the caller's spans under its
    // session, this proxy's spans under none (measured 2026-12-11, 43 turns).
    #[tokio::test]
    async fn the_inbound_session_id_scopes_the_task() {
        set_session_id(Some("t-session"), async {
            assert_eq!(super::current_session_id().as_deref(), Some("t-session"));
        })
        .await;
        // Scope ended: the next request must not inherit it.
        assert_eq!(super::current_session_id(), None);
    }

    #[test]
    fn helper_attrs_carry_the_explicit_langfuse_type_and_session() {
        // Compared via Debug output: asserts content without reaching into
        // OTel value internals or guessing trait impls.
        let up = format!("{:?}", upstream_chat_attrs("qwen3-32b"));
        assert!(up.contains("gen_ai.request.model"), "{up}");
        assert!(up.contains("qwen3-32b"), "{up}");
        assert!(up.contains("langfuse.observation.type"), "{up}");
        assert!(up.contains("generation"), "{up}");

        assert!(session_attrs("   ").is_empty());
        let s = format!("{:?}", session_attrs("conn-abc"));
        assert!(s.contains("langfuse.session.id"), "{s}");
        assert!(s.contains("conn-abc"), "{s}");
    }

    #[test]
    fn base64_matches_the_langfuse_auth_string() {
        assert_eq!(base64_encode(b"pk:sk"), "cGs6c2s=");
        assert_eq!(base64_encode(b"a"), "YQ==");
        assert_eq!(base64_encode(b"ab"), "YWI=");
    }

    #[test]
    fn root_trace_spans_carry_a_langfuse_trace_name() {
        // The proxy roots its own trace when no inbound traceparent arrives
        // (bare callers, claude path). Langfuse renders nameless traces as
        // "undefined" in the UI, so the root attributes must name the trace
        // after the route while preserving the caller-provided attributes.
        let base = vec![kv("gen_ai.operation.name", "chat")];
        let attrs = server_root_attrs("POST /v1/messages", base);
        let dump = format!("{attrs:?}");
        assert!(dump.contains("langfuse.trace.name"), "{dump}");
        assert!(dump.contains("POST /v1/messages"), "{dump}");
        assert!(dump.contains("gen_ai.operation.name"), "{dump}");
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

    #[test]
    fn extract_system_prompt_covers_all_three_request_shapes() {
        // Anthropic Messages: top-level `system` as string and as block array.
        let anthropic = serde_json::json!({
            "model": "claude-x",
            "system": "You are Acme's support copilot.",
            "messages": [{"role": "user", "content": "hi"}],
        });
        assert_eq!(
            extract_system_prompt(&anthropic),
            "You are Acme's support copilot."
        );
        let anthropic_blocks = serde_json::json!({
            "system": [{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}],
        });
        assert_eq!(
            extract_system_prompt(&anthropic_blocks),
            "line one\nline two"
        );
        // OpenAI chat: system-role message, string and part-array content.
        let openai = serde_json::json!({
            "messages": [
                {"role": "system", "content": "sys prompt"},
                {"role": "user", "content": "hi"},
            ],
        });
        assert_eq!(extract_system_prompt(&openai), "sys prompt");
        let openai_parts = serde_json::json!({
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            ],
        });
        assert_eq!(extract_system_prompt(&openai_parts), "a\nb");
        // OpenAI Responses: top-level `instructions`.
        let responses = serde_json::json!({"instructions": "resp sys"});
        assert_eq!(extract_system_prompt(&responses), "resp sys");
        // No system anywhere → empty string.
        assert_eq!(
            extract_system_prompt(
                &serde_json::json!({"messages": [{"role": "user", "content": "hi"}]})
            ),
            ""
        );
        assert_eq!(extract_system_prompt(&serde_json::json!({})), "");
    }

    #[test]
    fn observation_input_normalizes_system_to_the_message_array() {
        // Anthropic: top-level `system` becomes a leading system message.
        let anthropic = serde_json::json!({
            "system": "SYS",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let input: serde_json::Value =
            serde_json::from_str(&observation_input_attrs(&anthropic)[0].value.to_string())
                .unwrap();
        assert_eq!(input[0]["role"], "system");
        assert_eq!(input[0]["content"], "SYS");
        assert_eq!(input[1]["role"], "user");
        // OpenAI chat: `messages` already carries the system turn — no
        // duplicate synthesized one.
        let openai = serde_json::json!({
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "hi"},
            ],
        });
        let input: serde_json::Value =
            serde_json::from_str(&observation_input_attrs(&openai)[0].value.to_string()).unwrap();
        assert_eq!(input.as_array().unwrap().len(), 2);
        // No turns at all → no attribute.
        assert!(observation_input_attrs(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn observation_input_caps_oversized_prompts() {
        let huge = "x".repeat(TRACE_INPUT_CAP + 1024);
        let req =
            serde_json::json!({"system": huge, "messages": [{"role": "user", "content": "hi"}]});
        let attrs = observation_input_attrs(&req);
        let s = attrs[0].value.to_string();
        assert!(s.ends_with("…[truncated]"));
        assert!(s.chars().count() <= TRACE_INPUT_CAP + "…[truncated]".chars().count());
    }

    #[test]
    fn chat_completion_content_covers_string_parts_and_missing() {
        let string = serde_json::json!({"choices": [{"message": {"content": "hello"}}]});
        assert_eq!(chat_completion_content(&string), "hello");
        let parts = serde_json::json!({
            "choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}],
        });
        assert_eq!(chat_completion_content(&parts), "a\nb");
        // Missing choices / message / content, and non-object bodies.
        assert_eq!(chat_completion_content(&serde_json::json!({})), "");
        assert_eq!(
            chat_completion_content(&serde_json::json!({"choices": []})),
            ""
        );
        assert_eq!(chat_completion_content(&serde_json::json!(null)), "");
    }

    #[test]
    fn usage_helpers_cover_zero_stream_and_body_shapes() {
        // All-zero usage carries nothing (Langfuse would show an empty panel).
        assert!(usage_attrs(0, 0, 0).is_empty());
        let attrs = usage_attrs(11, 3, 14);
        assert_eq!(attrs.len(), 3);
        // Non-streaming body with usage.
        let body = serde_json::json!({"usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}});
        assert_eq!(usage_attrs_from_value(&body).len(), 3);
        assert!(usage_attrs_from_value(&serde_json::json!({})).is_empty());
        assert!(usage_attrs_from_body(b"not json").is_empty());
        // SSE lines: data: prefix, [DONE], and usage-less chunks.
        // SSE lines: data: prefix, [DONE], and usage-less chunks.
        assert_eq!(
            scan_usage_line(
                r#"data: {"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}"#
            ),
            Some((5, 1, 6, 0)),
        );
        // cached subset feeds Langfuse's Cached Input Tokens/Cost filters.
        assert_eq!(
            scan_usage_line(
                r#"data: {"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6, "prompt_tokens_details": {"cached_tokens": 3}}}"#
            ),
            Some((5, 1, 6, 3)),
        );
        let cached_attrs = usage_attrs_with_cache(10, 2, 12, 4);
        assert_eq!(cached_attrs.len(), 4);
        assert_eq!(scan_usage_line("data: [DONE]"), None);
        assert_eq!(scan_usage_line(r#"data: {"choices": []}"#), None);
        assert_eq!(scan_usage_line("data: [DONE]"), None);
        assert_eq!(scan_usage_line(r#"data: {"choices": []}"#), None);
    }

    #[test]
    fn observation_output_skips_empty_and_caps_long_replies() {
        assert!(observation_output_attrs("").is_empty());
        assert!(observation_output_attrs("   ").is_empty());
        let huge = "x".repeat(TRACE_INPUT_CAP + 1024);
        let attrs = observation_output_attrs(&huge);
        let s = attrs[0].value.to_string();
        assert!(s.ends_with("…[truncated]"));
        assert!(s.chars().count() <= TRACE_INPUT_CAP + "…[truncated]".chars().count());
    }
}
