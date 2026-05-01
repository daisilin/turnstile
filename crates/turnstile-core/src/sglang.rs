use serde::{Deserialize, Serialize};

#[derive(Serialize)]
pub struct GenerateRequest {
    pub input_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    pub return_logprob: bool,
}

#[derive(Serialize)]
pub struct SamplingParams {
    pub max_new_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_request_serialization() {
        let req = TokenizeRequest {
            model: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
            prompt: "Hello, world!".to_string(),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["model"], "Qwen/Qwen2.5-0.5B-Instruct");
        assert_eq!(json["prompt"], "Hello, world!");
    }

    #[test]
    fn tokenize_response_deserialization() {
        let json = serde_json::json!({
            "tokens": [9906, 11, 1917, 0],
            "count": 4,
            "max_model_len": 32768
        });
        let resp: TokenizeResponse = serde_json::from_value(json).unwrap();
        assert_eq!(resp.tokens, vec![9906, 11, 1917, 0]);
        assert_eq!(resp.count, 4);
    }

    #[test]
    fn audit_chat_request_serialization() {
        let req = AuditChatRequest {
            model: "test-model".to_string(),
            messages: serde_json::json!([{"role": "user", "content": "Hi"}]),
            tools: None,
            max_tokens: 1,
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["model"], "test-model");
        assert_eq!(json["max_tokens"], 1);
        assert!(json.get("tools").is_none());
    }

    #[test]
    fn audit_chat_request_serialization_with_tools() {
        let req = AuditChatRequest {
            model: "test-model".to_string(),
            messages: serde_json::json!([{"role": "user", "content": "Hi"}]),
            tools: Some(serde_json::json!([{"type": "function", "function": {"name": "f"}}])),
            max_tokens: 1,
        };
        let json = serde_json::to_value(&req).unwrap();
        assert!(json.get("tools").is_some());
    }

    #[test]
    fn audit_chat_response_deserialization() {
        let json = serde_json::json!({
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "created": 1714500000,
            "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 1, "total_tokens": 43}
        });
        let resp: AuditChatResponse = serde_json::from_value(json).unwrap();
        assert_eq!(resp.usage.prompt_tokens, 42);
    }

    #[test]
    fn sampling_params_serialization_skips_none_fields() {
        let params = SamplingParams {
            max_new_tokens: 64,
            temperature: Some(0.7),
            top_p: None,
            stop: Some(vec!["END".to_string()]),
            frequency_penalty: None,
            presence_penalty: Some(0.5),
        };
        let json = serde_json::to_value(&params).unwrap();

        assert_eq!(json["max_new_tokens"], 64);
        assert_eq!(json["temperature"], 0.7);
        assert_eq!(json["stop"], serde_json::json!(["END"]));
        assert_eq!(json["presence_penalty"], 0.5);

        assert!(json.get("top_p").is_none());
        assert!(json.get("frequency_penalty").is_none());
    }
}

#[derive(Deserialize)]
pub struct GenerateResponse {
    pub output_ids: Vec<u32>,
    pub meta_info: MetaInfo,
}

#[derive(Serialize)]
pub struct TokenizeRequest {
    pub model: String,
    pub prompt: String,
}

#[derive(Deserialize)]
pub struct TokenizeResponse {
    pub tokens: Vec<u32>,
    pub count: usize,
}

#[derive(Serialize)]
pub struct AuditChatRequest {
    pub model: String,
    pub messages: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    pub max_tokens: u32,
}

#[derive(Deserialize)]
pub struct AuditChatResponse {
    pub usage: AuditUsage,
}

#[derive(Deserialize)]
pub struct AuditUsage {
    pub prompt_tokens: u32,
}

#[derive(Deserialize)]
pub struct MetaInfo {
    // Per-token (logprob, token_id, token_text) tuples.
    // https://github.com/sgl-project/sglang/blob/v0.5.10.post1/python/sglang/srt/managers/tokenizer_manager.py#L1862-L1880
    pub output_token_logprobs: Vec<(f64, u32, Option<serde_json::Value>)>,
}
