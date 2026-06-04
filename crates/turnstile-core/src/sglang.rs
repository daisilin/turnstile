use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct ModelsResponse {
    pub data: Vec<ModelInfo>,
}

#[derive(Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub max_model_len: Option<u32>,
}

#[derive(Deserialize)]
pub struct WorkersResponse {
    pub workers: Vec<WorkerInfo>,
}

#[derive(Deserialize)]
pub struct WorkerInfo {
    pub url: Option<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Serialize)]
pub struct GenerateRequest {
    pub input_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    pub return_logprob: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub return_routed_experts: bool,
    /// Per-image data URLs forwarded to SGLang for multimodal generation.
    /// One entry per image occurrence referenced by `input_ids` in left-to-right
    /// prompt order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub image_data: Vec<String>,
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

    #[test]
    fn generate_request_omits_routing_when_disabled() {
        let req = GenerateRequest {
            input_ids: vec![1, 2, 3],
            sampling_params: SamplingParams {
                max_new_tokens: 4,
                temperature: None,
                top_p: None,
                stop: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            return_logprob: true,
            return_routed_experts: false,
            image_data: Vec::new(),
        };
        let json = serde_json::to_value(&req).unwrap();

        assert!(json.get("return_routed_experts").is_none());
        assert!(
            json.get("image_data").is_none(),
            "image_data should be omitted when empty"
        );
    }

    #[test]
    fn generate_request_includes_routing_when_enabled() {
        let req = GenerateRequest {
            input_ids: vec![1, 2, 3],
            sampling_params: SamplingParams {
                max_new_tokens: 4,
                temperature: None,
                top_p: None,
                stop: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            return_logprob: true,
            return_routed_experts: true,
            image_data: Vec::new(),
        };
        let json = serde_json::to_value(&req).unwrap();

        assert_eq!(json["return_routed_experts"], true);
    }

    #[test]
    fn generate_request_serializes_image_data_when_present() {
        let req = GenerateRequest {
            input_ids: vec![1, 2, 3],
            sampling_params: SamplingParams {
                max_new_tokens: 4,
                temperature: None,
                top_p: None,
                stop: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            return_logprob: true,
            return_routed_experts: false,
            image_data: vec!["data:image/png;base64,abc".into()],
        };
        let json = serde_json::to_value(&req).unwrap();

        assert_eq!(
            json["image_data"],
            serde_json::json!(["data:image/png;base64,abc"])
        );
    }

    #[test]
    fn meta_info_deserializes_missing_routed_experts() {
        let json = serde_json::json!({
            "output_token_logprobs": [[-0.1, 123, null]]
        });
        let meta: MetaInfo = serde_json::from_value(json).unwrap();

        assert_eq!(meta.routed_experts, None);
        assert_eq!(meta.finish_reason, None);
    }

    #[test]
    fn meta_info_deserializes_routed_experts() {
        let json = serde_json::json!({
            "output_token_logprobs": [[-0.1, 123, null]],
            "finish_reason": {"type": "stop", "matched": "<|im_end|>"},
            "routed_experts": "AQAAAAIAAAA=",
            "weight_version": "2"
        });
        let meta: MetaInfo = serde_json::from_value(json).unwrap();

        assert_eq!(
            meta.finish_reason,
            Some(SglangFinishReason {
                kind: "stop".to_string(),
                matched: Some(serde_json::Value::String("<|im_end|>".to_string())),
                length: None,
            })
        );
        assert_eq!(meta.routed_experts.as_deref(), Some("AQAAAAIAAAA="));
        assert_eq!(meta.weight_version.as_deref(), Some("2"));
    }

    #[test]
    fn meta_info_deserializes_length_finish_reason() {
        let json = serde_json::json!({
            "output_token_logprobs": [[-0.1, 123, null]],
            "finish_reason": {"type": "length", "length": 32}
        });
        let meta: MetaInfo = serde_json::from_value(json).unwrap();

        assert_eq!(
            meta.finish_reason,
            Some(SglangFinishReason {
                kind: "length".to_string(),
                matched: None,
                length: Some(32),
            })
        );
        assert!(meta.finish_reason.as_ref().unwrap().is_length());
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub output_ids: Vec<u32>,
    pub meta_info: MetaInfo,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MetaInfo {
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<SglangFinishReason>,
    // Per-token (logprob, token_id, token_text) tuples.
    // https://github.com/sgl-project/sglang/blob/v0.5.10.post1/python/sglang/srt/managers/tokenizer_manager.py#L1862-L1880
    pub output_token_logprobs: Vec<(f64, u32, Option<serde_json::Value>)>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routed_experts: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_version: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SglangFinishReason {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched: Option<serde_json::Value>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length: Option<u32>,
}

impl SglangFinishReason {
    pub fn is_length(&self) -> bool {
        self.kind == "length"
    }
}
