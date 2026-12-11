// Strict model routing: a model the catalog does not declare must be rejected
// with 404 instead of silently forwarding to the default (strata) provider.
//
// Each test drives the real handler with a DEFAULT provider pointed at a dead
// port. Before strict routing an unknown model falls through to that default
// provider and dies with a connection error (502/500 — never 404); after it,
// the request is rejected with 404 before any upstream call. Asserting 404 is
// therefore a valid RED: the fall-through path can never produce it.
//
// A declared model in the same config must NOT be rejected (the guard keys off
// the catalog, not a blanket rule), covered by the known-model assertion.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::util::ServiceExt;
use vllm_proxy::main::config::Config;
use vllm_proxy::main::{
    handle_chat_completions, handle_embeddings, handle_messages, handle_responses, AppState,
};

/// A port nothing is listening on: bind to grab a free port, then drop the
/// listener so the default provider's upstream calls get connection-refused.
fn dead_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

static TEST_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn unique_tmp_dir(prefix: &str) -> std::path::PathBuf {
    let n = TEST_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "{}-{}-{}-{}",
        prefix,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        n,
    ))
}

/// Build an AppState whose only declared model is `glm-5.2` and whose default
/// provider points at a dead port. The tmp dir is leaked for the process
/// lifetime (tests are short-lived), matching the messages integration harness.
async fn build_state() -> AppState {
    let tmp_dir = unique_tmp_dir("vllm-strict-routing-test");
    let auth_dir = tmp_dir.join("auth");
    std::fs::create_dir_all(&auth_dir).unwrap();
    let expires = chrono::Utc::now() + chrono::Duration::hours(1);
    std::fs::write(
        auth_dir.join("vllm-user.json"),
        json!({
            "access_token": "test-token",
            "refresh_token": "test-refresh",
            "expires_at": expires.to_rfc3339(),
        })
        .to_string(),
    )
    .unwrap();

    let config_yaml = format!(
        r#"
port: 0
host: "127.0.0.1"
auth-dir: "{}"
debug: false
logging-to-file: false
log-level: "error"
request-retry: 0
openai-compatibility:
  - name: default
    prefix: "default/"
    base-url: "http://127.0.0.1:{}"
    models:
      - name: "glm-5.2-backend"
        alias: "glm-5.2"
"#,
        auth_dir.display(),
        dead_port(),
    );
    let config_path = tmp_dir.join("config.yaml");
    std::fs::write(&config_path, &config_yaml).unwrap();

    let cfg = Arc::new(Config::load(config_path.to_str().unwrap()).unwrap());
    AppState {
        cfg,
        http_client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap(),
        model_catalog: std::sync::Arc::new(None),
        shutdown: tokio_util::sync::CancellationToken::new(),
        rate_limiter: Arc::new(vllm_proxy::main::RateLimiter::new(0)),
        model_throttle: Arc::new(vllm_proxy::main::ModelThrottle::new(
            0,
            &std::collections::HashMap::new(),
        )),
        conn_id_cache: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        vision_caption_cache: vllm_proxy::main::new_vision_caption_cache(),
    }
}

async fn post(state: AppState, uri: &str, body: Value) -> (StatusCode, String) {
    use axum::routing::post;
    // Each route is registered individually so the handler under test is the
    // only one mounted; the request URI matches the route.
    let app = match uri {
        "/v1/chat/completions" => {
            axum::Router::new().route("/v1/chat/completions", post(handle_chat_completions))
        }
        "/v1/messages" => axum::Router::new().route("/v1/messages", post(handle_messages)),
        "/v1/responses" => axum::Router::new().route("/v1/responses", post(handle_responses)),
        "/v1/embeddings" => axum::Router::new().route("/v1/embeddings", post(handle_embeddings)),
        other => panic!("untested route {other}"),
    };
    let app = app.with_state(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

#[tokio::test]
async fn chat_completions_rejects_unknown_model_with_404() {
    let state = build_state().await;
    let (status, body) = post(
        state,
        "/v1/chat/completions",
        json!({"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "unknown model must 404, not fall through to the default provider; body={body}"
    );
    assert!(
        body.contains("no-such-model"),
        "error should name the rejected model; body={body}"
    );
}

#[tokio::test]
async fn messages_rejects_unknown_model_with_404() {
    let state = build_state().await;
    let (status, body) = post(
        state,
        "/v1/messages",
        json!({"model": "no-such-model", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "unknown model must 404 on the Anthropic route too; body={body}"
    );
}

#[tokio::test]
async fn responses_rejects_unknown_model_with_404() {
    let state = build_state().await;
    let (status, body) = post(
        state,
        "/v1/responses",
        json!({"model": "no-such-model", "input": "hi"}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "unknown model must 404 on the Responses route too; body={body}"
    );
}

#[tokio::test]
async fn embeddings_rejects_unknown_model_with_404() {
    let state = build_state().await;
    let (status, _body) = post(
        state,
        "/v1/embeddings",
        json!({"model": "no-such-model", "input": "hi"}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "unknown model must 404 on /v1/embeddings"
    );
}

#[tokio::test]
async fn declared_model_is_not_rejected_by_the_guard() {
    // The guard keys off the catalog, so a declared alias must pass through it.
    // With a dead default upstream it then fails with a connection error (NOT
    // 404) — proving the guard did not fire for a known model.
    let state = build_state().await;
    let (status, _body) = post(
        state,
        "/v1/chat/completions",
        json!({"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(
        status,
        StatusCode::NOT_FOUND,
        "a declared model must not be rejected by the unknown-model guard"
    );
}
