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

    let client = reqwest::Client::new();

    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert!(data["choices"][0]["message"]["content"].is_string());

    let id1 = data["id"].as_str().expect("id should be a string");
    assert!(
        id1.starts_with("turnstile-"),
        "id should start with 'turnstile-', got: {id1}"
    );
    assert_ne!(id1, "turnstile-0", "id should not be the hardcoded default");

    let created = data["created"].as_u64().expect("created should be a number");
    assert!(
        created > 1_700_000_000,
        "created should be a reasonable Unix timestamp, got: {created}"
    );

    let resp2 = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp2.status(), 200);

    let data2: serde_json::Value = resp2.json().await.expect("invalid response json");
    let id2 = data2["id"].as_str().expect("id should be a string");
    assert_ne!(id1, id2, "two responses should have different ids");
}

#[tokio::test]
async fn training_sequences_filtered_by_group() {
    let base = turnstile_url();
    let group = "sequence_test_group";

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

    let sequences_url = format!("{base}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert!(!sequences.is_empty(), "should have at least one sequence");

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"].as_array().expect("logprobs should be array");
    let mask = seq["mask"].as_array().expect("mask should be array");

    assert!(!tokens.is_empty());
    assert_eq!(mask.len(), tokens.len());

    let input_count = mask.iter().filter(|m| m.as_bool() == Some(false)).count();
    let output_count = mask.iter().filter(|m| m.as_bool() == Some(true)).count();
    assert!(input_count > 0, "should have input tokens");
    assert!(output_count > 0, "should have output tokens");
    assert_eq!(logprobs.len(), tokens.len());

    // mask should be contiguous: all false then all true
    let first_true = mask.iter().position(|m| m.as_bool() == Some(true)).unwrap();
    for (i, m) in mask.iter().enumerate() {
        if i < first_true {
            assert_eq!(m.as_bool(), Some(false), "mask[{i}] should be false (input)");
        } else {
            assert_eq!(m.as_bool(), Some(true), "mask[{i}] should be true (output)");
        }
    }

    // input positions should have 0.0 logprobs, output positions should be <= 0.0
    for (i, lp) in logprobs.iter().enumerate() {
        let val = lp.as_f64().expect("logprob should be a float");
        if i < first_true {
            assert_eq!(val, 0.0, "input logprob[{i}] should be 0.0");
        } else {
            assert!(val <= 0.0, "output logprob[{i}] should be <= 0, got {val}");
        }
    }

    let other_url = format!("{base}/group/sequence_other_group/v1/training/sequences");
    let resp = reqwest::get(&other_url)
        .await
        .expect("turnstile not reachable");
    let data: serde_json::Value = resp.json().await.unwrap();
    let other = data["sequences"].as_array().unwrap();
    assert!(other.is_empty(), "unused group should have no sequences");
}

#[tokio::test]
async fn multi_turn_merges_into_single_sequence() {
    let base = turnstile_url();
    let group = "multi_turn_merge_group";
    let client = reqwest::Client::new();
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");

    // Turn 1: system + user message
    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    // Turn 2: same conversation history + new user message
    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    // Fetch training sequences — should be merged into exactly 1
    let sequences_url = format!("{base}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert_eq!(
        sequences.len(),
        1,
        "two continuation turns should merge into one sequence, got {}",
        sequences.len()
    );

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"].as_array().expect("logprobs should be array");
    let mask = seq["mask"].as_array().expect("mask should be array");

    assert_eq!(mask.len(), tokens.len());

    // logprobs has the same length as tokens (0.0 for input positions)
    assert_eq!(logprobs.len(), tokens.len());

    // Mask should have two separate true-regions (one per model turn),
    // separated by a false-region (the second user message tokens).
    let output_count = mask.iter().filter(|m| m.as_bool() == Some(true)).count();
    assert!(output_count > 0, "should have output tokens");

    // Find the boundary between the two output regions: there must be at least
    // one false after the first true (the new user turn between model outputs).
    let first_true = mask.iter().position(|m| m.as_bool() == Some(true)).unwrap();
    let false_after_first_output = mask[first_true..]
        .iter()
        .position(|m| m.as_bool() == Some(false));
    assert!(
        false_after_first_output.is_some(),
        "mask should have a false region (user turn) between two output regions"
    );
    let gap_start = first_true + false_after_first_output.unwrap();
    let second_true = mask[gap_start..]
        .iter()
        .position(|m| m.as_bool() == Some(true));
    assert!(
        second_true.is_some(),
        "mask should have a second output region after the gap"
    );
}

#[tokio::test]
async fn delete_training_sequences() {
    let base = turnstile_url();
    let client = reqwest::Client::new();

    let chat_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });

    // Create training data in two groups
    let resp = client
        .post(format!("{base}/group/delete_test/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let resp = client
        .post(format!("{base}/group/delete_test_other/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    // Verify both groups have sequences
    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/delete_test/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(
        !data["sequences"].as_array().unwrap().is_empty(),
        "delete_test should have sequences before delete"
    );

    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/delete_test_other/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(
        !data["sequences"].as_array().unwrap().is_empty(),
        "delete_test_other should have sequences"
    );

    // DELETE the first group's sequences
    let resp = client
        .delete(format!("{base}/group/delete_test/v1/training/sequences"))
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 204);

    // Verify the deleted group is now empty
    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/delete_test/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(
        data["sequences"].as_array().unwrap().is_empty(),
        "delete_test should have no sequences after delete"
    );

    // Verify the other group is unaffected
    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/delete_test_other/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(
        !data["sequences"].as_array().unwrap().is_empty(),
        "delete_test_other should still have sequences"
    );
}

#[tokio::test]
async fn deterministic_with_temperature_zero() {
    let url = format!(
        "{}/group/temp_test_group/v1/chat/completions",
        turnstile_url()
    );
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2? Answer with just the number."}
        ],
        "max_tokens": 16,
        "temperature": 0.0
    });

    let client = reqwest::Client::new();

    let resp1 = client.post(&url).json(&body).send().await.expect("request 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.unwrap();
    let content1 = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("missing content in response 1");

    let resp2 = client.post(&url).json(&body).send().await.expect("request 2 failed");
    assert_eq!(resp2.status(), 200);
    let data2: serde_json::Value = resp2.json().await.unwrap();
    let content2 = data2["choices"][0]["message"]["content"]
        .as_str()
        .expect("missing content in response 2");

    assert_eq!(content1, content2, "responses should be identical with temperature=0");
}

#[tokio::test]
async fn all_sampling_params_accepted() {
    let url = format!(
        "{}/group/sampling_test_group/v1/chat/completions",
        turnstile_url()
    );
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Say hello."}
        ],
        "max_tokens": 16,
        "temperature": 0.5,
        "top_p": 0.9,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.3,
        "stop": ["\n"]
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("request failed");
    assert_eq!(resp.status(), 200, "sglang should accept all sampling params");

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert!(data["choices"][0]["message"]["content"].is_string());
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

#[tokio::test]
async fn invalid_group_id_returns_structured_error() {
    let url = format!(
        "{}/group/has%20spaces/v1/chat/completions",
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
    assert_eq!(resp.status(), 400);
    let data: serde_json::Value = resp.json().await.expect("response should be json");
    assert_eq!(data["error"]["type"], "bad_request");
    assert!(
        data["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid group id")
    );
}
