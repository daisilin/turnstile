use std::env;
use std::io::BufRead;

fn turnstile_url() -> String {
    env::var("TURNSTILE_URL").unwrap_or_else(|_| "http://localhost:8080".to_string())
}

async fn create_group(base: &str) -> String {
    create_group_with_max_trajectory_tokens(base, None).await
}

async fn create_group_with_max_trajectory_tokens(
    base: &str,
    max_trajectory_tokens: Option<u32>,
) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/create_group"))
        .json(&serde_json::json!({
            "max_trajectory_tokens": max_trajectory_tokens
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

fn parse_sse_data_lines(body: &str) -> Vec<String> {
    body.as_bytes()
        .lines()
        .map(|l| l.unwrap())
        .filter_map(|line| line.strip_prefix("data: ").map(|s| s.to_string()))
        .collect()
}

fn mask_from_segment_info(seq: &serde_json::Value) -> Vec<bool> {
    assert!(seq.get("mask").is_none(), "mask should not be serialized");
    let token_count = seq["tokens"].as_array().expect("tokens should be array").len();
    let segment_info = seq["segment_info"]
        .as_array()
        .expect("segment_info should be array");

    let mut mask = Vec::new();
    let mut previous = None;
    for segment in segment_info {
        let segment = segment
            .as_array()
            .expect("segment_info entries should be arrays");
        assert_eq!(segment.len(), 2, "segment_info entries should be pairs");
        let is_output = segment[0]
            .as_bool()
            .expect("segment_info is_output should be bool");
        let len = segment[1]
            .as_u64()
            .expect("segment_info length should be integer") as usize;
        assert!(len > 0, "segment_info length should be positive");
        assert_ne!(previous, Some(is_output), "adjacent segment_info runs should merge");
        mask.extend(std::iter::repeat_n(is_output, len));
        previous = Some(is_output);
    }

    assert_eq!(mask.len(), token_count);
    mask
}

#[tokio::test]
async fn healthy() {
    let url = format!("{}/health", turnstile_url());
    let resp = reqwest::get(&url).await.expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn chat_completion() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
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
async fn length_finish_reason_passthrough() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Write the digits 1 through 100 separated by spaces. Start with 1."}
        ],
        "max_tokens": 1
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert_eq!(data["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn training_sequences_filtered_by_group() {
    let base = turnstile_url();
    let group = create_group(&base).await;

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "temperature": 0.0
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
    let mask = mask_from_segment_info(seq);

    assert!(!tokens.is_empty());
    assert_eq!(mask.len(), tokens.len());

    let input_count = mask.iter().filter(|&&m| !m).count();
    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(input_count > 0, "should have input tokens");
    assert!(output_count > 0, "should have output tokens");
    assert_eq!(logprobs.len(), tokens.len());

    // mask should be contiguous: all false then all true
    let first_true = mask.iter().position(|&m| m).unwrap();
    for (i, m) in mask.iter().enumerate() {
        if i < first_true {
            assert!(!m, "mask[{i}] should be false (input)");
        } else {
            assert!(*m, "mask[{i}] should be true (output)");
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

    let other_group = create_group(&base).await;
    let other_url = format!("{base}/group/{other_group}/v1/training/sequences");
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
    let group = create_group(&base).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");

    // Turn 1: system + user message
    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 2 + 2? Answer with only the number."}
        ],
        "max_tokens": 32,
        "temperature": 0.0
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
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 2 + 2? Answer with only the number."},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "What is 3 + 3? Answer with only the number."}
        ],
        "max_tokens": 32,
        "temperature": 0.0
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
    let mask = mask_from_segment_info(seq);

    assert_eq!(mask.len(), tokens.len());

    // logprobs has the same length as tokens (0.0 for input positions)
    assert_eq!(logprobs.len(), tokens.len());

    // Mask should have two separate true-regions (one per model turn),
    // separated by a false-region (the second user message tokens).
    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(output_count > 0, "should have output tokens");

    // Find the boundary between the two output regions: there must be at least
    // one false after the first true (the new user turn between model outputs).
    let first_true = mask.iter().position(|&m| m).unwrap();
    let false_after_first_output = mask[first_true..]
        .iter()
        .position(|&m| !m);
    assert!(
        false_after_first_output.is_some(),
        "mask should have a false region (user turn) between two output regions"
    );
    let gap_start = first_true + false_after_first_output.unwrap();
    let second_true = mask[gap_start..]
        .iter()
        .position(|&m| m);
    assert!(
        second_true.is_some(),
        "mask should have a second output region after the gap"
    );
}

#[tokio::test]
async fn interleaved_conversations_produce_separate_sequences() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");

    // A1: conversation A, turn 1
    let a1_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "max_tokens": 32,
        "temperature": 0.0
    });
    let a1_resp = client
        .post(&completion_url)
        .json(&a1_body)
        .send()
        .await
        .expect("A1 failed");
    assert_eq!(a1_resp.status(), 200);
    let a1_data: serde_json::Value = a1_resp.json().await.expect("invalid A1 json");
    let a1_assistant = a1_data["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in A1")
        .to_string();

    // B1: conversation B, turn 1 (different content from A)
    let b1_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"}
        ],
        "max_tokens": 32,
        "temperature": 0.0
    });
    let b1_resp = client
        .post(&completion_url)
        .json(&b1_body)
        .send()
        .await
        .expect("B1 failed");
    assert_eq!(b1_resp.status(), 200);
    let b1_data: serde_json::Value = b1_resp.json().await.expect("invalid B1 json");
    let b1_assistant = b1_data["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in B1")
        .to_string();

    // A2: conversation A, turn 2 (continues A1)
    let a2_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": a1_assistant},
            {"role": "user", "content": "And what about Germany?"}
        ],
        "max_tokens": 32,
        "temperature": 0.0
    });
    let a2_resp = client
        .post(&completion_url)
        .json(&a2_body)
        .send()
        .await
        .expect("A2 failed");
    assert_eq!(a2_resp.status(), 200);

    // B2: conversation B, turn 2 (continues B1)
    let b2_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"},
            {"role": "assistant", "content": b1_assistant},
            {"role": "user", "content": "And 9 times 6?"}
        ],
        "max_tokens": 32,
        "temperature": 0.0
    });
    let b2_resp = client
        .post(&completion_url)
        .json(&b2_body)
        .send()
        .await
        .expect("B2 failed");
    assert_eq!(b2_resp.status(), 200);

    // Fetch training sequences — should be exactly 2 (one per conversation)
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
        2,
        "two interleaved conversations should produce 2 merged sequences, got {}",
        sequences.len()
    );

    // Each sequence should have two output regions (two turns merged)
    for (i, seq) in sequences.iter().enumerate() {
        let mask = mask_from_segment_info(seq);
        let tokens = seq["tokens"].as_array().expect("tokens should be array");
        let logprobs = seq["logprobs"].as_array().expect("logprobs should be array");

        assert_eq!(mask.len(), tokens.len());
        assert_eq!(logprobs.len(), tokens.len());

        let first_true = mask
            .iter()
            .position(|&m| m)
            .unwrap_or_else(|| panic!("sequence {i} should have output tokens"));
        let false_after_first_output = mask[first_true..]
            .iter()
            .position(|&m| !m);
        assert!(
            false_after_first_output.is_some(),
            "sequence {i} should have a gap (user turn) between two output regions"
        );
        let gap_start = first_true + false_after_first_output.unwrap();
        let second_true = mask[gap_start..]
            .iter()
            .position(|&m| m);
        assert!(
            second_true.is_some(),
            "sequence {i} should have a second output region after the gap"
        );
    }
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
    let group = create_group(&base).await;
    let other_group = create_group(&base).await;
    let resp = client
        .post(format!("{base}/group/{group}/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let resp = client
        .post(format!("{base}/group/{other_group}/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    // Verify both groups have sequences
    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/{group}/v1/training/sequences"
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
        "{base}/group/{other_group}/v1/training/sequences"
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
        .delete(format!("{base}/group/{group}/v1/training/sequences"))
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 204);

    // Verify the deleted group is now empty
    let data: serde_json::Value = reqwest::get(format!(
        "{base}/group/{group}/v1/training/sequences"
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
        "{base}/group/{other_group}/v1/training/sequences"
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
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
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
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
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

#[tokio::test]
async fn max_tokens_exceeding_model_len_is_capped_and_succeeds() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32768
    });
    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");

    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn exhausted_max_trajectory_tokens_returns_sglang_context_window_error() {
    let base = turnstile_url();
    let group = create_group_with_max_trajectory_tokens(&base, Some(1)).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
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
    let message = data["error"]["message"]
        .as_str()
        .expect("error message should be a string");
    // This intentionally mirrors SGLang's input-too-long chat-completions
    // wording; LiteLLM/OpenHands classify that phrase as context-window
    // overflow and trigger condensation-based recovery.
    assert!(message.starts_with("The input ("));
    assert!(
        message.ends_with(" tokens) is longer than the model's context length (1 tokens)."),
        "unexpected error message: {message}"
    );
}

#[tokio::test]
async fn streaming_chat_completion() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello. /no_think"}
        ],
        "max_tokens": 128,
        "stream": true
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let content_type = resp
        .headers()
        .get("content-type")
        .expect("missing content-type")
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        content_type.contains("text/event-stream"),
        "content-type should be text/event-stream, got: {content_type}"
    );

    let body_text = resp.text().await.expect("failed to read response body");
    let data_lines = parse_sse_data_lines(&body_text);

    assert!(
        data_lines.len() >= 3,
        "should have at least 3 SSE data lines (role + content + finish), got {}",
        data_lines.len()
    );

    // Last data line should be [DONE]
    assert_eq!(
        data_lines.last().unwrap(),
        "[DONE]",
        "stream should end with [DONE]"
    );

    // All non-DONE lines should parse as valid JSON chunks
    let chunks: Vec<serde_json::Value> = data_lines
        .iter()
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).expect("SSE data should be valid JSON"))
        .collect();

    // All chunks share the same id starting with "turnstile-"
    let id = chunks[0]["id"].as_str().expect("chunk should have id");
    assert!(
        id.starts_with("turnstile-"),
        "id should start with 'turnstile-', got: {id}"
    );
    for chunk in &chunks {
        assert_eq!(chunk["id"].as_str().unwrap(), id, "all chunks should share the same id");
        assert_eq!(
            chunk["object"].as_str().unwrap(),
            "chat.completion.chunk",
            "object should be chat.completion.chunk"
        );
    }

    // First chunk should announce the assistant role
    let first_delta = &chunks[0]["choices"][0]["delta"];
    assert_eq!(
        first_delta["role"].as_str().unwrap(),
        "assistant",
        "first chunk should have role=assistant"
    );

    // At least one middle chunk should have content
    let content_chunks: Vec<&serde_json::Value> = chunks[1..chunks.len() - 1]
        .iter()
        .filter(|c| c["choices"][0]["delta"]["content"].is_string())
        .collect();
    assert!(
        !content_chunks.is_empty(),
        "should have at least one content chunk"
    );

    // Concatenated content should be non-empty
    let full_text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(!full_text.is_empty(), "concatenated content should not be empty");

    // Last JSON chunk should have finish_reason=stop
    let last_chunk = chunks.last().unwrap();
    assert_eq!(
        last_chunk["choices"][0]["finish_reason"].as_str().unwrap(),
        "stop",
        "last chunk should have finish_reason=stop"
    );
}

#[tokio::test]
async fn streaming_records_training_data() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let client = reqwest::Client::new();

    // Send a streaming chat completion
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "stream": true
    });
    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);
    // Consume the full body to ensure the stream completes
    let _ = resp.text().await.expect("failed to read stream body");

    // Fetch training sequences — should have recorded the request
    let sequences_url = format!("{base}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("turnstile not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert!(
        !sequences.is_empty(),
        "streaming request should produce training sequences"
    );

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"].as_array().expect("logprobs should be array");
    let mask = mask_from_segment_info(seq);

    assert!(!tokens.is_empty());
    assert_eq!(mask.len(), tokens.len());
    assert_eq!(logprobs.len(), tokens.len());

    let input_count = mask.iter().filter(|&&m| !m).count();
    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(input_count > 0, "should have input tokens");
    assert!(output_count > 0, "should have output tokens");
}

#[tokio::test]
async fn tool_call_messages_accepted() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");

    // Turn 1: user asks a question, model "calls" a tool
    // We simulate the full multi-turn conversation with tool calls in a single request,
    // as an orchestrator would send after receiving a tool_calls response and executing the tool.
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "What's the weather in San Francisco?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "type": "function",
                    "id": "call_weather_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"location\":\"San Francisco\"}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "content": "{\"temperature\": 72, \"condition\": \"sunny\"}"
            }
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        }],
        "max_tokens": 32
    });

    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(
        resp.status(),
        200,
        "tool call conversation should succeed: {}",
        resp.text().await.unwrap_or_default()
    );

    let data: serde_json::Value = serde_json::from_str(
        &reqwest::Client::new()
            .post(&completion_url)
            .json(&body)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        data["choices"][0]["message"]["content"].is_string(),
        "response should have content"
    );

    // Verify training sequences are recorded
    let sequences_url = format!("{base}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);

    let seq_data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = seq_data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert!(
        !sequences.is_empty(),
        "should have at least one training sequence"
    );

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let mask = mask_from_segment_info(seq);
    assert_eq!(mask.len(), tokens.len());
    assert!(!tokens.is_empty(), "sequence should have tokens");

    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(output_count > 0, "should have output tokens");
}

#[tokio::test]
async fn parallel_tool_calls_accepted() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base}/group/{group}/v1/chat/completions");

    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Weather in SF and NYC?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"San Francisco\"}"
                        }
                    },
                    {
                        "type": "function",
                        "id": "call_2",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"New York\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "72°F sunny"
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "65°F cloudy"
            }
        ],
        "max_tokens": 32
    });

    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("turnstile not reachable");
    assert_eq!(
        resp.status(),
        200,
        "parallel tool calls should succeed: {}",
        resp.text().await.unwrap_or_default()
    );
}

mod cancelled_flush_regression {
    use std::env;
    use std::time::{Duration, Instant};

    use super::{create_group, turnstile_url};

    // Keep the SGLang control endpoint plumbing separate from the normal
    // Turnstile e2e tests above.
    struct TurnstileServer {
        url: String,
        backend_url: String,
    }

    impl TurnstileServer {
        fn from_env() -> Self {
            Self {
                url: turnstile_url(),
                backend_url: env::var("BACKEND_URL")
                    .unwrap_or_else(|_| "http://localhost:30000".to_string()),
            }
        }

        fn chat_completions_url(&self, group: &str) -> String {
            format!("{}/group/{group}/v1/chat/completions", self.url)
        }

        fn backend_url(&self) -> &str {
            &self.backend_url
        }
    }

    #[tokio::test]
    #[ignore = "uses backend-global flush_cache; run isolated from parallel e2e generation tests"]
    async fn cancelled_turnstile_request_allows_sglang_flush_after_retract_pause() {
        let server = TurnstileServer::from_env();
        let group = create_group(&server.url).await;
        let client = reqwest::Client::new();

        let flush_url = format!("{}/flush_cache", server.backend_url());
        let pause_url = format!("{}/pause_generation", server.backend_url());
        let continue_url = format!("{}/continue_generation", server.backend_url());

        let baseline = client
            .post(&flush_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .expect("baseline SGLang flush_cache request failed");
        let baseline_status = baseline.status();
        let baseline_body = baseline.text().await.unwrap_or_default();
        assert_eq!(
            baseline_status, 200,
            "baseline SGLang flush_cache should succeed before cancellation regression; status={baseline_status}, body={baseline_body}"
        );

        let completion_url = server.chat_completions_url(&group);
        let completion_body = serde_json::json!({
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a meticulous technical writer. Produce detailed, coherent long-form answers."
                },
                {
                    "role": "user",
                    "content": "Write a long multi-section operational guide for running a distributed inference service. Include sections for scheduling, caching, failure recovery, observability, incident response, capacity planning, rollout safety, and verification. Use detailed paragraphs in every section."
                }
            ],
            "max_tokens": 2048,
            "temperature": 0.8
        });
        let completion_client = client.clone();
        let completion_task = tokio::spawn(async move {
            completion_client
                .post(completion_url)
                .json(&completion_body)
                .send()
                .await
        });

        let generation_started_at = Instant::now();
        let generation_start_deadline = Duration::from_secs(5);
        let mut active_flush_status = None;
        let mut active_flush_body = String::new();
        while generation_started_at.elapsed() < generation_start_deadline {
            let flush = client
                .post(&flush_url)
                .timeout(Duration::from_secs(1))
                .send()
                .await
                .expect("SGLang flush_cache probe request failed");
            let status = flush.status();
            let body = flush.text().await.unwrap_or_default();
            if status != 200 {
                active_flush_status = Some(status);
                active_flush_body = body;
                break;
            }

            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(
            active_flush_status.is_some(),
            "SGLang never reported an active request before client abort; elapsed={:?}, last_probe_status=200 OK, last_probe_body={active_flush_body}",
            generation_started_at.elapsed()
        );

        if completion_task.is_finished() {
            let result = completion_task.await;
            panic!("Turnstile generation finished before client abort; result={result:?}");
        }
        completion_task.abort();

        let pause = client
            .post(&pause_url)
            .timeout(Duration::from_secs(5))
            .json(&serde_json::json!({ "mode": "retract" }))
            .send()
            .await
            .expect("SGLang pause_generation request failed");
        let pause_status = pause.status();
        let pause_body = pause.text().await.unwrap_or_default();
        assert_eq!(
            pause_status, 200,
            "SGLang pause_generation should succeed; status={pause_status}, body={pause_body}"
        );

        let poll_started = Instant::now();
        let poll_deadline = Duration::from_secs(8);
        let mut last_flush_status = None;
        let mut last_flush_body = String::new();
        let mut blocked_after_pause = false;
        let mut first_blocked_elapsed = None;
        let mut flush_accepted_elapsed = None;
        let mut flush_history = Vec::new();

        while poll_started.elapsed() < poll_deadline {
            let flush = match client
                .post(&flush_url)
                .timeout(Duration::from_secs(1))
                .send()
                .await
            {
                Ok(flush) => flush,
                Err(err) => {
                    last_flush_status = None;
                    last_flush_body = format!("request error: {err}");
                    flush_history.push(format!(
                        "{:?}: request error: {err}",
                        poll_started.elapsed()
                    ));
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    continue;
                }
            };
            let status = flush.status();
            let body = flush.text().await.unwrap_or_default();
            last_flush_status = Some(status);
            last_flush_body = body;
            flush_history.push(format!(
                "{:?}: status={}, body={}",
                poll_started.elapsed(),
                status,
                last_flush_body
            ));

            if status == 200 {
                flush_accepted_elapsed = Some(poll_started.elapsed());
                break;
            }

            if !blocked_after_pause {
                blocked_after_pause = true;
                first_blocked_elapsed = Some(poll_started.elapsed());
            }

            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        match completion_task.await {
            Err(err) if err.is_cancelled() => {}
            other => panic!("Turnstile generation task was not cancelled by abort: {other:?}"),
        }

        let continue_generation = client
            .post(&continue_url)
            .timeout(Duration::from_secs(5))
            .json(&serde_json::json!({}))
            .send()
            .await
            .expect("SGLang continue_generation cleanup request failed");
        let continue_status = continue_generation.status();
        let continue_body = continue_generation.text().await.unwrap_or_default();
        assert_eq!(
            continue_status, 200,
            "SGLang continue_generation cleanup should succeed; status={continue_status}, body={continue_body}"
        );

        eprintln!(
            "flush_cache after cancelled Turnstile request and retract pause; blocked_after_pause={blocked_after_pause}, first_blocked_elapsed={:?}, flush_accepted_elapsed={:?}, last_status={}, last_body={}",
            first_blocked_elapsed,
            flush_accepted_elapsed,
            last_flush_status
                .map(|s| s.to_string())
                .unwrap_or_else(|| "none".to_string()),
            last_flush_body
        );

        assert!(
            flush_accepted_elapsed.is_some(),
            "flush_cache did not recover after cancelled Turnstile request and retract pause; elapsed={:?}, active_probe_status={}, active_probe_body={}, last_status={}, last_body={}, flush_history={:?}",
            poll_started.elapsed(),
            active_flush_status
                .map(|s| s.to_string())
                .unwrap_or_else(|| "none".to_string()),
            active_flush_body,
            last_flush_status
                .map(|s| s.to_string())
                .unwrap_or_else(|| "none".to_string()),
            last_flush_body,
            flush_history
        );
    }
}
