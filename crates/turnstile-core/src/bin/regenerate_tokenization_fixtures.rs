use async_openai::types::chat::CreateChatCompletionRequest;
use turnstile_core::fixture_support::{
    RequestFixture, decode_tokens, expected_response, fixtures_dir, generate_request_for_chat,
    load_fixture_settings, model_config_for_model, render_prompt_and_tokens, training_json,
};
use turnstile_core::sglang::GenerateResponse;

fn request_fixture_number(path: &std::path::Path) -> Option<usize> {
    let file_name = path.file_name()?.to_str()?;
    file_name
        .strip_prefix("request_")?
        .strip_suffix(".json")?
        .parse()
        .ok()
}

fn request_fixture_paths(case_dir: &std::path::Path) -> Vec<(usize, std::path::PathBuf)> {
    let mut paths: Vec<_> = std::fs::read_dir(case_dir)
        .unwrap_or_else(|e| panic!("cannot read fixture dir {}: {e}", case_dir.display()))
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            request_fixture_number(&path).map(|n| (n, path))
        })
        .collect();
    paths.sort_by_key(|(n, _)| *n);
    paths
}

fn validate_request_sequence(case: &str, paths: &[(usize, std::path::PathBuf)]) {
    for (idx, (number, _)) in paths.iter().enumerate() {
        assert_eq!(
            *number,
            idx + 1,
            "[{case}] request_N.json files must be contiguous starting at request_1.json"
        );
    }
}

fn backend_url_for_alias(alias: &str) -> String {
    let alias_key = format!("BACKEND_URL_{}", alias.to_uppercase());
    std::env::var(alias_key)
        .or_else(|_| std::env::var("BACKEND_URL"))
        .unwrap_or_else(|_| "http://localhost:30000".to_string())
}

#[tokio::main]
async fn main() {
    let only_case = std::env::var("CASE").ok();
    let client = reqwest::Client::new();
    let root = fixtures_dir();

    for entry in std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("cannot read fixtures dir {}: {e}", root.display()))
    {
        let case_dir = entry.unwrap().path();
        if !case_dir.is_dir() {
            continue;
        }
        let case = case_dir.file_name().unwrap().to_string_lossy().into_owned();
        if only_case.as_deref().is_some_and(|wanted| wanted != case) {
            continue;
        }
        let settings = load_fixture_settings(&case_dir);

        let paths = request_fixture_paths(&case_dir);
        validate_request_sequence(&case, &paths);

        let mut regenerated = Vec::new();
        let mut case_model: Option<String> = None;
        for (number, path) in paths {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let mut fixture: RequestFixture = serde_json::from_str(
                &std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("[{case}/{name}] reading {}: {e}", path.display())),
            )
            .unwrap_or_else(|e| panic!("[{case}/{name}] parsing fixture: {e}"));
            let req: CreateChatCompletionRequest = serde_json::from_value(fixture.request.clone())
                .unwrap_or_else(|e| panic!("[{case}/{name}] parsing request: {e}"));
            assert!(
                req.stream != Some(true),
                "[{case}/{name}] streaming fixtures are not supported"
            );
            if let Some(model) = case_model.as_ref() {
                assert_eq!(
                    model, &req.model,
                    "[{case}/{name}] all requests in a fixture case must use the same model"
                );
            } else {
                case_model = Some(req.model.clone());
            }

            let (prompt, local_input_tokens) = render_prompt_and_tokens(&req)
                .unwrap_or_else(|e| panic!("[{case}/{name}] rendering prompt: {e}"));
            let cfg = model_config_for_model(&req.model)
                .unwrap_or_else(|| panic!("[{case}/{name}] unknown model {}", req.model));
            let backend_url = backend_url_for_alias(cfg.alias);

            let tokenize_resp = client
                .post(format!("{backend_url}/tokenize"))
                .json(&serde_json::json!({"model": req.model, "prompt": prompt}))
                .send()
                .await
                .unwrap_or_else(|e| panic!("[{case}/{name}] /tokenize failed: {e}"));
            assert!(
                tokenize_resp.status().is_success(),
                "[{case}/{name}] /tokenize returned {}",
                tokenize_resp.status()
            );
            let tokenize_body: serde_json::Value = tokenize_resp
                .json()
                .await
                .unwrap_or_else(|e| panic!("[{case}/{name}] parsing /tokenize response: {e}"));
            let input_tokens: Vec<u32> = serde_json::from_value(tokenize_body["tokens"].clone())
                .unwrap_or_else(|e| {
                    panic!("[{case}/{name}] parsing /tokenize tokens: {e}\n{tokenize_body}")
                });
            assert_eq!(
                input_tokens, local_input_tokens,
                "[{case}/{name}] local tokenizer and sglang /tokenize disagree"
            );

            let generate_req = generate_request_for_chat(&req, input_tokens.clone(), settings);
            let generate_resp = client
                .post(format!("{backend_url}/generate"))
                .json(&generate_req)
                .send()
                .await
                .unwrap_or_else(|e| panic!("[{case}/{name}] /generate failed: {e}"));
            assert!(
                generate_resp.status().is_success(),
                "[{case}/{name}] /generate returned {}",
                generate_resp.status()
            );
            let generate_body: GenerateResponse = generate_resp
                .json()
                .await
                .unwrap_or_else(|e| panic!("[{case}/{name}] parsing /generate response: {e}"));
            let output_logprobs: Vec<f64> = generate_body
                .meta_info
                .output_token_logprobs
                .iter()
                .zip(generate_body.output_ids.iter())
                .map(|((logprob, token_id, _), expected_token_id)| {
                    assert_eq!(
                        token_id, expected_token_id,
                        "[{case}/{name}] logprob token id does not match output_ids"
                    );
                    *logprob
                })
                .collect();
            assert_eq!(
                output_logprobs.len(),
                generate_body.output_ids.len(),
                "[{case}/{name}] output token/logprob length mismatch"
            );

            fixture.input_tokens = input_tokens;
            fixture.output_tokens = generate_body.output_ids;
            fixture.output_logprobs = output_logprobs;
            fixture.routed_experts = generate_body.meta_info.routed_experts;
            if settings.return_routed_experts {
                assert!(
                    fixture
                        .routed_experts
                        .as_ref()
                        .is_some_and(|s| !s.is_empty()),
                    "[{case}/{name}] expected non-empty routed_experts because settings.json enables return_routed_experts"
                );
            }
            fixture.response = expected_response(
                &case,
                number,
                &req,
                &fixture.input_tokens,
                &fixture.output_tokens,
            )
            .unwrap_or_else(|e| panic!("[{case}/{name}] building expected response: {e}"));

            std::fs::write(
                &path,
                serde_json::to_string_pretty(&fixture).unwrap() + "\n",
            )
            .unwrap_or_else(|e| panic!("[{case}/{name}] writing {}: {e}", path.display()));
            let mut combined = fixture.input_tokens.clone();
            combined.extend_from_slice(&fixture.output_tokens);
            let decoded = decode_tokens(&req.model, &combined, false)
                .unwrap_or_else(|e| panic!("[{case}/{name}] decoding combined tokens: {e}"));
            std::fs::write(case_dir.join(format!("{name}.txt")), decoded).unwrap_or_else(|e| {
                panic!(
                    "[{case}/{name}] writing {}.txt: {e}",
                    case_dir.join(&name).display()
                )
            });

            regenerated.push(fixture);
            eprintln!("[{case}/{name}] regenerated via {backend_url}");
        }

        if !regenerated.is_empty() {
            let training = training_json(&case, &regenerated);
            std::fs::write(
                case_dir.join("training.json"),
                serde_json::to_string_pretty(&training).unwrap() + "\n",
            )
            .unwrap_or_else(|e| panic!("[{case}] writing training.json: {e}"));
        }
    }
}
