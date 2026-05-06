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

#[derive(Deserialize)]
pub struct MetaInfo {
    // Per-token (logprob, token_id, token_text) tuples.
    // https://github.com/sgl-project/sglang/blob/v0.5.10.post1/python/sglang/srt/managers/tokenizer_manager.py#L1862-L1880
    pub output_token_logprobs: Vec<(f64, u32, Option<serde_json::Value>)>,
}
