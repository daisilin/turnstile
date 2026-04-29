use std::env;

fn turnstile_url() -> String {
    env::var("TURNSTILE_URL").unwrap_or_else(|_| "http://localhost:8080".to_string())
}

#[tokio::test]
async fn healthy() {
    let url = format!("{}/health", turnstile_url());
    let resp = reqwest::get(&url).await.expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn chat_completion() {
    let url = format!("{}/v1/chat/completions", turnstile_url());
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."}
        ],
        "max_tokens": 32
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert!(data["choices"][0]["message"]["content"].is_string());
}

#[tokio::test]
async fn get_training_data() {
    let url = format!("{}/v1/training/episodes", turnstile_url());
    let resp = reqwest::get(&url).await.expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);
}
