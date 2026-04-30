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
