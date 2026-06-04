use std::env;

use base64::Engine;
use sha2::{Digest, Sha256};

fn turnstile_url() -> String {
    env::var("TURNSTILE_URL").unwrap_or_else(|_| "http://localhost:8080".to_string())
}

fn model_name() -> String {
    env::var("MODEL_NAME").unwrap_or_else(|_| "Qwen/Qwen3-VL-2B-Instruct".to_string())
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

fn output_region_count(mask: &[bool]) -> usize {
    let mut count = 0;
    let mut previous = false;
    for &is_output in mask {
        if is_output && !previous {
            count += 1;
        }
        previous = is_output;
    }
    count
}

fn assert_basic_training_sequence(seq: &serde_json::Value) {
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"].as_array().expect("logprobs should be array");
    let mask = mask_from_segment_info(seq);

    assert!(!tokens.is_empty(), "sequence should have tokens");
    assert_eq!(logprobs.len(), tokens.len());

    let input_count = mask.iter().filter(|&&m| !m).count();
    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(input_count > 0, "should have input tokens");
    assert!(output_count > 0, "should have output tokens");

    for (i, lp) in logprobs.iter().enumerate() {
        let val = lp.as_f64().expect("logprob should be a float");
        if mask[i] {
            assert!(val <= 0.0, "output logprob[{i}] should be <= 0, got {val}");
        } else {
            assert_eq!(val, 0.0, "input logprob[{i}] should be 0.0");
        }
    }
}

fn data_url_for_png(bytes: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    format!("data:image/png;base64,{b64}")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for byte in digest {
        s.push_str(&format!("{byte:02x}"));
    }
    s
}

fn decode_base64(value: &serde_json::Value, field: &str) -> Vec<u8> {
    let text = value[field]
        .as_str()
        .unwrap_or_else(|| panic!("{field} should be a base64 string"));
    base64::engine::general_purpose::STANDARD
        .decode(text)
        .unwrap_or_else(|e| panic!("{field} should decode as base64: {e}"))
}

fn assert_image_payloads(seq: &serde_json::Value, expected_payloads: &[&[u8]]) {
    let images = seq["images"].as_array().expect("images should be array");
    assert_eq!(
        images.len(),
        expected_payloads.len(),
        "sequence should carry one raw image entry per prompt occurrence"
    );
    for (index, expected_bytes) in expected_payloads.iter().copied().enumerate() {
        let expected_ref = sha256_hex(expected_bytes);
        assert_eq!(images[index]["image_ref_hex"].as_str().unwrap(), expected_ref);
        assert_eq!(decode_base64(&images[index], "bytes"), expected_bytes);
    }

    let processed = seq["processed_images"]
        .as_array()
        .expect("processed_images should be array");
    assert_eq!(
        processed.len(),
        expected_payloads.len(),
        "sequence should carry one processed image entry per prompt occurrence"
    );
    for (index, expected_bytes) in expected_payloads.iter().copied().enumerate() {
        let expected_ref = sha256_hex(expected_bytes);
        assert_eq!(
            processed[index]["image_ref_hex"].as_str().unwrap(),
            expected_ref
        );
        assert_eq!(
            processed[index]["processor_family"].as_str().unwrap(),
            "qwen_vl"
        );

        let grid = processed[index]["image_grid_thw"]
            .as_array()
            .expect("image_grid_thw should be array");
        assert_eq!(grid.len(), 3, "image_grid_thw should be [T, H, W]");
        for value in grid {
            assert!(
                value.as_u64().expect("grid value should be integer") > 0,
                "image_grid_thw values should be positive"
            );
        }

        let shape: Vec<usize> = processed[index]["pixel_values_shape"]
            .as_array()
            .expect("pixel_values_shape should be array")
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .expect("pixel_values_shape values should be integers")
                    as usize
            })
            .collect();
        assert!(!shape.is_empty(), "pixel_values_shape should be non-empty");

        let pixel_values_fp32 = decode_base64(&processed[index], "pixel_values_fp32");
        let expected_bytes_len = shape.iter().product::<usize>() * std::mem::size_of::<f32>();
        assert_eq!(
            pixel_values_fp32.len(),
            expected_bytes_len,
            "pixel_values_fp32 byte length should match pixel_values_shape"
        );
    }
}

fn assert_single_image_payload(seq: &serde_json::Value, expected_bytes: &[u8]) {
    assert_image_payloads(seq, &[expected_bytes]);
}

async fn fetch_training_sequences(base: &str, group: &str) -> Vec<serde_json::Value> {
    let resp = reqwest::get(format!("{base}/group/{group}/v1/training/sequences"))
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid training json");
    data["sequences"]
        .as_array()
        .expect("sequences should be an array")
        .clone()
}

// 32x32 solid red PNG. This is small enough for fast Qwen-VL processor
// expansion while still exercising the real image_data and processed-image
// paths.
const TINY_RED_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x20, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfc, 0x18, 0xed,
    0xa3, 0x00, 0x00, 0x00, 0x28, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0xed, 0xcd, 0x31, 0x01, 0x00,
    0x00, 0x08, 0xc3, 0x30, 0xc0, 0xbf, 0x67, 0x30, 0xc1, 0xbe, 0x54, 0x40, 0xd3, 0x5b, 0xd9, 0x26,
    0xfc, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6f, 0x1d, 0xa3, 0xc4, 0x01,
    0x3f, 0x8b, 0x60, 0x23, 0x3a, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60,
    0x82,
];

// 32x32 solid blue PNG used to verify multi-image occurrence ordering.
const TINY_BLUE_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
    0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x20,
    0x08, 0x02, 0x00, 0x00, 0x00, 0xfc, 0x18, 0xed, 0xa3, 0x00, 0x00, 0x00,
    0x26, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xed, 0xcd, 0xb1, 0x09, 0x00,
    0x00, 0x08, 0xc0, 0xb0, 0xfe, 0xff, 0xb4, 0x5e, 0xe1, 0x20, 0x04, 0xb2,
    0xa7, 0x9a, 0x63, 0x02, 0x81, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x81,
    0xe0, 0x49, 0xb0, 0x3a, 0x4b, 0xfc, 0x2e, 0x89, 0xbc, 0xc7, 0xfb, 0x00,
    0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[tokio::test]
#[ignore = "requires the dedicated Qwen3-VL SGLang e2e backend"]
async fn multimodal_chat_completion_records_raw_and_processed_image_data() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let model = model_name();
    let client = reqwest::Client::new();

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_RED_PNG)}
                    },
                    {"type": "text", "text": "What color is this image? Answer in one word."}
                ]
            }
        ],
        "max_tokens": 4,
        "temperature": 0.0
    });

    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("multimodal completion request failed");
    let status = resp.status();
    let response_text = resp.text().await.expect("response body should be readable");
    assert_eq!(status, 200, "multimodal completion failed: {response_text}");

    let data: serde_json::Value =
        serde_json::from_str(&response_text).expect("completion response should be json");
    assert!(data["id"].as_str().unwrap().starts_with("turnstile-"));
    assert!(
        data["choices"][0]["message"]["content"].is_string(),
        "completion response should contain assistant content"
    );

    let sequences = fetch_training_sequences(&base, &group).await;
    assert_eq!(sequences.len(), 1);
    assert_basic_training_sequence(&sequences[0]);
    assert_single_image_payload(&sequences[0], TINY_RED_PNG);
}

#[tokio::test]
#[ignore = "requires the dedicated Qwen3-VL SGLang e2e backend"]
async fn multimodal_image_suffix_merges_into_existing_sequence() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let model = model_name();
    let client = reqwest::Client::new();

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let turn1_body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let turn1 = client
        .post(&completion_url)
        .json(&turn1_body)
        .send()
        .await
        .expect("turn 1 request failed");
    let turn1_status = turn1.status();
    let turn1_text = turn1.text().await.expect("turn 1 body should be readable");
    assert_eq!(turn1_status, 200, "turn 1 failed: {turn1_text}");
    let turn1_json: serde_json::Value =
        serde_json::from_str(&turn1_text).expect("turn 1 response should be json");
    let assistant_text = turn1_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("turn 1 assistant content should be string")
        .to_string();

    let turn2_body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "user", "content": "Reply with exactly: OK"},
            {"role": "assistant", "content": assistant_text},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_RED_PNG)}
                    },
                    {"type": "text", "text": "What color is this image? Answer in one word."}
                ]
            }
        ],
        "max_tokens": 4,
        "temperature": 0.0
    });

    let turn2 = client
        .post(&completion_url)
        .json(&turn2_body)
        .send()
        .await
        .expect("turn 2 request failed");
    let turn2_status = turn2.status();
    let turn2_text = turn2.text().await.expect("turn 2 body should be readable");
    assert_eq!(turn2_status, 200, "turn 2 failed: {turn2_text}");

    let sequences = fetch_training_sequences(&base, &group).await;
    assert_eq!(
        sequences.len(),
        1,
        "text turn plus image suffix turn should merge into one sequence"
    );
    assert_basic_training_sequence(&sequences[0]);
    assert_single_image_payload(&sequences[0], TINY_RED_PNG);

    let mask = mask_from_segment_info(&sequences[0]);
    assert_eq!(
        output_region_count(&mask),
        2,
        "merged sequence should contain one output region per assistant turn"
    );
}

#[tokio::test]
#[ignore = "requires the dedicated Qwen3-VL SGLang e2e backend"]
async fn multimodal_multi_image_multi_turn_preserves_payload_order() {
    let base = turnstile_url();
    let group = create_group(&base).await;
    let model = model_name();
    let client = reqwest::Client::new();

    let completion_url = format!("{base}/group/{group}/v1/chat/completions");
    let turn1_body = serde_json::json!({
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_RED_PNG)}
                    },
                    {"type": "text", "text": "What color is this image? Answer in one word."}
                ]
            }
        ],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let turn1 = client
        .post(&completion_url)
        .json(&turn1_body)
        .send()
        .await
        .expect("turn 1 request failed");
    let turn1_status = turn1.status();
    let turn1_text = turn1.text().await.expect("turn 1 body should be readable");
    assert_eq!(turn1_status, 200, "turn 1 failed: {turn1_text}");
    let turn1_json: serde_json::Value =
        serde_json::from_str(&turn1_text).expect("turn 1 response should be json");
    let assistant_text = turn1_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("turn 1 assistant content should be string")
        .to_string();

    let turn2_body = serde_json::json!({
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_RED_PNG)}
                    },
                    {"type": "text", "text": "What color is this image? Answer in one word."}
                ]
            },
            {"role": "assistant", "content": assistant_text},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these two images:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_RED_PNG)}
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url_for_png(TINY_BLUE_PNG)}
                    },
                    {"type": "text", "text": "Name both colors in order."}
                ]
            }
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });

    let turn2 = client
        .post(&completion_url)
        .json(&turn2_body)
        .send()
        .await
        .expect("turn 2 request failed");
    let turn2_status = turn2.status();
    let turn2_text = turn2.text().await.expect("turn 2 body should be readable");
    assert_eq!(turn2_status, 200, "turn 2 failed: {turn2_text}");

    let sequences = fetch_training_sequences(&base, &group).await;
    assert_eq!(
        sequences.len(),
        1,
        "two image-bearing turns in one conversation should merge into one sequence"
    );
    assert_basic_training_sequence(&sequences[0]);
    assert_image_payloads(
        &sequences[0],
        &[TINY_RED_PNG, TINY_RED_PNG, TINY_BLUE_PNG],
    );

    let mask = mask_from_segment_info(&sequences[0]);
    assert_eq!(
        output_region_count(&mask),
        2,
        "merged sequence should contain one output region per assistant turn"
    );
}
