use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use crate::sglang::{
    AuditChatRequest, AuditChatResponse, TokenizeRequest, TokenizeResponse,
};

pub(crate) struct AuditConfig {
    pub log_path: PathBuf,
}

pub(crate) struct AuditInput {
    pub config: Arc<AuditConfig>,
    pub client: reqwest::Client,
    pub backend_url: String,
    pub model: String,
    pub group_id: String,
    pub request_id: String,
    pub rendered_prompt: String,
    pub turnstile_input_ids: Vec<u32>,
    pub original_messages: serde_json::Value,
    pub original_tools: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct AuditLogEntry {
    timestamp: u64,
    request_id: String,
    group_id: String,
    model: String,
    turnstile_token_count: usize,
    sglang_tokenize_count: Option<usize>,
    tokenizer_match: Option<bool>,
    first_divergence_index: Option<usize>,
    turnstile_tokens_sample: Vec<u32>,
    sglang_tokens_sample: Vec<u32>,
    sglang_chat_prompt_tokens: Option<u32>,
    template_tokenizer_match: Option<bool>,
    tokenize_error: Option<String>,
    chat_audit_error: Option<String>,
}

const SAMPLE_WINDOW: usize = 10;

fn build_log_entry(
    request_id: &str,
    group_id: &str,
    model: &str,
    turnstile_input_ids: &[u32],
    tokenize_result: Result<TokenizeResponse, String>,
    chat_result: Result<AuditChatResponse, String>,
) -> AuditLogEntry {
    let turnstile_count = turnstile_input_ids.len();

    let (sglang_tokenize_count, tokenizer_match, first_div, ts_sample, sg_sample, tok_err) =
        match tokenize_result {
            Ok(resp) => {
                let sglang_ids = &resp.tokens;
                let ids_match = *sglang_ids == turnstile_input_ids;
                let (first_div, ts_sample, sg_sample) = if !ids_match {
                    let idx = turnstile_input_ids
                        .iter()
                        .zip(sglang_ids.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(turnstile_input_ids.len().min(sglang_ids.len()));
                    let start = idx.saturating_sub(SAMPLE_WINDOW);
                    let ts_end = (idx + SAMPLE_WINDOW).min(turnstile_input_ids.len());
                    let sg_end = (idx + SAMPLE_WINDOW).min(sglang_ids.len());
                    (
                        Some(idx),
                        turnstile_input_ids[start..ts_end].to_vec(),
                        sglang_ids[start..sg_end].to_vec(),
                    )
                } else {
                    (None, vec![], vec![])
                };
                (
                    Some(resp.count),
                    Some(ids_match),
                    first_div,
                    ts_sample,
                    sg_sample,
                    None,
                )
            }
            Err(e) => (None, None, None, vec![], vec![], Some(e)),
        };

    let (sglang_chat_count, template_match, chat_err) = match chat_result {
        Ok(resp) => {
            let matches = resp.usage.prompt_tokens == turnstile_count as u32;
            (Some(resp.usage.prompt_tokens), Some(matches), None)
        }
        Err(e) => (None, None, Some(e)),
    };

    AuditLogEntry {
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        request_id: request_id.to_string(),
        group_id: group_id.to_string(),
        model: model.to_string(),
        turnstile_token_count: turnstile_count,
        sglang_tokenize_count,
        tokenizer_match,
        first_divergence_index: first_div,
        turnstile_tokens_sample: ts_sample,
        sglang_tokens_sample: sg_sample,
        sglang_chat_prompt_tokens: sglang_chat_count,
        template_tokenizer_match: template_match,
        tokenize_error: tok_err,
        chat_audit_error: chat_err,
    }
}

async fn tokenize_audit(input: &AuditInput) -> Result<TokenizeResponse, String> {
    let url = format!("{}/tokenize", input.backend_url);
    let req = TokenizeRequest {
        model: input.model.clone(),
        prompt: input.rendered_prompt.clone(),
    };
    let resp = input
        .client
        .post(&url)
        .json(&req)
        .send()
        .await
        .map_err(|e| format!("tokenize request failed: {e}"))?;
    resp.json::<TokenizeResponse>()
        .await
        .map_err(|e| format!("tokenize response parse error: {e}"))
}

async fn chat_completions_audit(input: &AuditInput) -> Result<AuditChatResponse, String> {
    let url = format!("{}/v1/chat/completions", input.backend_url);
    let req = AuditChatRequest {
        model: input.model.clone(),
        messages: input.original_messages.clone(),
        tools: input.original_tools.clone(),
        max_tokens: 1,
    };
    let resp = input
        .client
        .post(&url)
        .json(&req)
        .send()
        .await
        .map_err(|e| format!("audit chat request failed: {e}"))?;
    resp.json::<AuditChatResponse>()
        .await
        .map_err(|e| format!("audit chat response parse error: {e}"))
}

async fn append_log_entry(path: &Path, entry: &AuditLogEntry) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;

    let mut line = serde_json::to_string(entry)
        .map_err(std::io::Error::other)?;
    line.push('\n');

    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await?;
    file.write_all(line.as_bytes()).await?;
    file.flush().await?;
    Ok(())
}

pub(crate) async fn run_audit(input: AuditInput) {
    if let Err(e) = run_audit_inner(&input).await {
        tracing::error!(error = %e, "audit task failed unexpectedly");
    }
}

async fn run_audit_inner(input: &AuditInput) -> Result<(), Box<dyn std::error::Error + Send>> {
    let (tokenize_result, chat_result) =
        tokio::join!(tokenize_audit(input), chat_completions_audit(input),);

    let entry = build_log_entry(
        &input.request_id,
        &input.group_id,
        &input.model,
        &input.turnstile_input_ids,
        tokenize_result,
        chat_result,
    );

    let has_discrepancy = entry.tokenizer_match == Some(false)
        || entry.template_tokenizer_match == Some(false);

    if has_discrepancy {
        tracing::warn!(
            request_id = %entry.request_id,
            tokenizer_match = ?entry.tokenizer_match,
            template_tokenizer_match = ?entry.template_tokenizer_match,
            turnstile_count = entry.turnstile_token_count,
            sglang_tokenize_count = ?entry.sglang_tokenize_count,
            sglang_chat_count = ?entry.sglang_chat_prompt_tokens,
            "tokenization audit: discrepancy detected"
        );
    } else if entry.tokenize_error.is_some() || entry.chat_audit_error.is_some() {
        tracing::warn!(
            request_id = %entry.request_id,
            tokenize_error = ?entry.tokenize_error,
            chat_audit_error = ?entry.chat_audit_error,
            "tokenization audit: check failed"
        );
    } else {
        tracing::debug!(
            request_id = %entry.request_id,
            "tokenization audit: match"
        );
    }

    append_log_entry(&input.config.log_path, &entry)
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send> {
            Box::new(e)
        })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sglang::{AuditChatResponse, AuditUsage, TokenizeResponse};

    #[test]
    fn matching_tokens_and_counts() {
        let entry = build_log_entry(
            "req-1",
            "group-a",
            "test-model",
            &[1, 2, 3, 4, 5],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3, 4, 5],
                count: 5,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 5 },
            }),
        );

        assert_eq!(entry.turnstile_token_count, 5);
        assert_eq!(entry.sglang_tokenize_count, Some(5));
        assert_eq!(entry.tokenizer_match, Some(true));
        assert!(entry.first_divergence_index.is_none());
        assert!(entry.turnstile_tokens_sample.is_empty());
        assert!(entry.sglang_tokens_sample.is_empty());
        assert_eq!(entry.sglang_chat_prompt_tokens, Some(5));
        assert_eq!(entry.template_tokenizer_match, Some(true));
        assert!(entry.tokenize_error.is_none());
        assert!(entry.chat_audit_error.is_none());
    }

    #[test]
    fn divergent_token_ids() {
        let entry = build_log_entry(
            "req-2",
            "group-a",
            "test-model",
            &[1, 2, 3, 4, 5],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 99, 4, 5],
                count: 5,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 5 },
            }),
        );

        assert_eq!(entry.tokenizer_match, Some(false));
        assert_eq!(entry.first_divergence_index, Some(2));
        assert_eq!(entry.turnstile_tokens_sample, vec![1, 2, 3, 4, 5]);
        assert_eq!(entry.sglang_tokens_sample, vec![1, 2, 99, 4, 5]);
    }

    #[test]
    fn length_mismatch_sglang_longer() {
        let entry = build_log_entry(
            "req-3",
            "group-a",
            "test-model",
            &[1, 2, 3],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3, 4],
                count: 4,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 4 },
            }),
        );

        assert_eq!(entry.tokenizer_match, Some(false));
        assert_eq!(entry.first_divergence_index, Some(3));
        assert_eq!(entry.turnstile_tokens_sample, vec![1, 2, 3]);
        assert_eq!(entry.sglang_tokens_sample, vec![1, 2, 3, 4]);
    }

    #[test]
    fn length_mismatch_turnstile_longer() {
        let entry = build_log_entry(
            "req-4",
            "group-a",
            "test-model",
            &[1, 2, 3, 4],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3],
                count: 3,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 3 },
            }),
        );

        assert_eq!(entry.tokenizer_match, Some(false));
        assert_eq!(entry.first_divergence_index, Some(3));
    }

    #[test]
    fn template_count_mismatch() {
        let entry = build_log_entry(
            "req-5",
            "group-a",
            "test-model",
            &[1, 2, 3],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3],
                count: 3,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 5 },
            }),
        );

        assert_eq!(entry.tokenizer_match, Some(true));
        assert_eq!(entry.template_tokenizer_match, Some(false));
        assert_eq!(entry.sglang_chat_prompt_tokens, Some(5));
    }

    #[test]
    fn tokenize_error() {
        let entry = build_log_entry(
            "req-6",
            "group-a",
            "test-model",
            &[1, 2, 3],
            Err("connection refused".to_string()),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 3 },
            }),
        );

        assert!(entry.tokenizer_match.is_none());
        assert!(entry.sglang_tokenize_count.is_none());
        assert_eq!(
            entry.tokenize_error,
            Some("connection refused".to_string())
        );
        assert_eq!(entry.template_tokenizer_match, Some(true));
    }

    #[test]
    fn chat_audit_error() {
        let entry = build_log_entry(
            "req-7",
            "group-a",
            "test-model",
            &[1, 2, 3],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3],
                count: 3,
            }),
            Err("timeout".to_string()),
        );

        assert_eq!(entry.tokenizer_match, Some(true));
        assert!(entry.template_tokenizer_match.is_none());
        assert_eq!(entry.chat_audit_error, Some("timeout".to_string()));
    }

    #[test]
    fn both_errors() {
        let entry = build_log_entry(
            "req-8",
            "group-a",
            "test-model",
            &[1, 2, 3],
            Err("tokenize failed".to_string()),
            Err("chat failed".to_string()),
        );

        assert!(entry.tokenizer_match.is_none());
        assert!(entry.template_tokenizer_match.is_none());
        assert!(entry.tokenize_error.is_some());
        assert!(entry.chat_audit_error.is_some());
    }

    #[test]
    fn divergence_sample_window_at_start() {
        let entry = build_log_entry(
            "req-9",
            "group-a",
            "test-model",
            &[99, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            Ok(TokenizeResponse {
                tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                count: 15,
            }),
            Ok(AuditChatResponse {
                usage: AuditUsage { prompt_tokens: 15 },
            }),
        );

        assert_eq!(entry.first_divergence_index, Some(0));
        assert_eq!(
            entry.turnstile_tokens_sample,
            vec![99, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );
        assert_eq!(
            entry.sglang_tokens_sample,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );
    }
}
