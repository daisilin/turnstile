use std::env;

use base64::Engine;

fn turnstile_url() -> String {
    env::var("TURNSTILE_URL").unwrap_or_else(|_| "http://localhost:8080".to_string())
}

fn model_name() -> String {
    env::var("MODEL_NAME").unwrap_or_else(|_| "Qwen/Qwen1.5-MoE-A2.7B-Chat".to_string())
}

async fn create_group(base: &str) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/create_group"))
        .json(&serde_json::json!({
            "max_trajectory_tokens": null
        }))
        .send()
        .await
        .expect("create group request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid create group json");
    data["group_id"]
        .as_str()
        .expect("group_id should be a string")
        .to_string()
}

#[tokio::test]
#[ignore = "requires a local MoE SGLang backend launched with --enable-return-routed-experts"]
async fn captures_routed_experts_from_moe_backend() {
    assert_eq!(
        env::var("TURNSTILE_RETURN_ROUTED_EXPERTS").as_deref(),
        Ok("true"),
        "set TURNSTILE_RETURN_ROUTED_EXPERTS=true for the Turnstile process"
    );

    let base = turnstile_url();
    let model = model_name();
    let group = create_group(&base).await;
    let client = reqwest::Client::new();

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with one short word."}],
        "max_tokens": 2,
        "temperature": 0.0
    });

    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("turnstile completion request failed");
    assert_eq!(
        resp.status(),
        200,
        "completion failed: {}",
        resp.text().await.unwrap_or_default()
    );

    let sequences_url = format!("{base}/group/{group}/v1/training/sequences");
    let resp = client
        .get(&sequences_url)
        .send()
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid training json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert_eq!(sequences.len(), 1);

    let routed_experts = sequences[0]["routed_experts"]
        .as_str()
        .expect("routed_experts should be present");
    assert!(
        !routed_experts.is_empty(),
        "routed_experts should be a non-empty base64 payload"
    );

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(routed_experts)
        .expect("routed_experts should decode as base64");
    assert!(
        !bytes.is_empty(),
        "decoded routed_experts should not be empty"
    );
    assert_eq!(
        bytes.len() % std::mem::size_of::<i32>(),
        0,
        "decoded routed_experts should be int32-aligned"
    );
}
