use serde::Deserialize;
use std::env;

fn backend_url() -> String {
    env::var("BACKEND_URL").unwrap_or_else(|_| "http://localhost:30000".to_string())
}

#[derive(Deserialize)]
struct GenerateResponse {
    output_ids: Vec<i64>,
}

#[tokio::test]
async fn healthy() {
    let url = format!("{}/health", backend_url());
    let resp = reqwest::get(&url).await.expect("backend health request failed");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn generate() {
    let url = format!("{}/generate", backend_url());
    let body = serde_json::json!({
        "input_ids": [1, 2, 3],
        "sampling_params": { "max_new_tokens": 5 }
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("backend generate request failed");

    assert_eq!(resp.status(), 200);

    let data: GenerateResponse = resp.json().await.expect("invalid response json");
    assert!(!data.output_ids.is_empty());
}
