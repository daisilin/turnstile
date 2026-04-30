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
    let url = format!(
        "{}/group/test_group/v1/chat/completions",
        turnstile_url()
    );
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
async fn training_episodes_filtered_by_group() {
    let base = turnstile_url();
    let group = "episode_test_group";

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let client = reqwest::Client::new();
    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let episodes_url = format!("{base}/group/{group}/v1/training/episodes");
    let resp = reqwest::get(&episodes_url)
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    let episodes = data["episodes"].as_array().expect("episodes should be an array");
    assert!(!episodes.is_empty(), "should have at least one episode");
    assert_eq!(episodes[0]["group_id"], group);

    let other_url = format!("{base}/group/other_group/v1/training/episodes");
    let resp = reqwest::get(&other_url)
        .await
        .expect("turnstile not reachable");
    let data: serde_json::Value = resp.json().await.unwrap();
    let other_episodes = data["episodes"].as_array().unwrap();
    assert!(
        other_episodes.iter().all(|e| e["group_id"] != group),
        "other group should not contain our records"
    );
}

#[tokio::test]
async fn invalid_group_id() {
    let url = format!(
        "{}/group/../../etc/v1/chat/completions",
        turnstile_url()
    );
    let body = serde_json::json!({
        "model": "test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_ne!(resp.status(), 200);
}
