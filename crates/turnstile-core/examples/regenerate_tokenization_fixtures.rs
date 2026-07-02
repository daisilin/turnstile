use std::path::PathBuf;

use async_openai::types::chat::CreateChatCompletionRequest;
use turnstile_core::fixture_support::{
    FixtureCase, LoadedRequestFixture, RequestFixture, backend_url_for_alias, decoded_fixture_text,
    expected_response, fixtures_dir, generate_request_for_chat, image_data_for_chat,
    load_fixture_cases, model_config_for_model, output_logprobs_for_response_checked,
    render_prompt_and_tokens, render_prompt_and_tokens_for_regeneration, request_fixture_path,
    scaffold_request_fixture, write_pretty_json, write_request_fixture, write_training_fixture,
};
use turnstile_core::sglang::GenerateResponse;

enum Command {
    Regenerate {
        only_case: Option<String>,
    },
    Refresh {
        only_case: Option<String>,
        retokenize: bool,
    },
    Validate {
        only_case: Option<String>,
    },
    New {
        case: String,
        from: PathBuf,
    },
}

fn usage() -> &'static str {
    "Usage:
  cargo run -p turnstile-core --example regenerate_tokenization_fixtures -- [regenerate] [--case CASE]
  cargo run -p turnstile-core --example regenerate_tokenization_fixtures -- refresh [--case CASE] [--retokenize]
  cargo run -p turnstile-core --example regenerate_tokenization_fixtures -- validate [--case CASE]
  cargo run -p turnstile-core --example regenerate_tokenization_fixtures -- new --case CASE --from request.json

Environment:
  CASE=<case>                       default case filter for regenerate/validate
  BACKEND_URL=http://localhost:30000
  BACKEND_URL_<MODEL_ALIAS>=...     per-model backend override"
}

fn env_case() -> Option<String> {
    std::env::var("CASE").ok()
}

fn parse_case_filter(args: &[String]) -> Result<Option<String>, String> {
    let mut only_case = env_case();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--case" => {
                i += 1;
                let case = args
                    .get(i)
                    .ok_or_else(|| "--case requires a fixture case name".to_string())?;
                only_case = Some(case.clone());
            }
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument {other:?}\n\n{}", usage())),
        }
        i += 1;
    }
    Ok(only_case)
}

fn parse_refresh(args: &[String]) -> Result<(Option<String>, bool), String> {
    let mut only_case = env_case();
    let mut retokenize = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--case" => {
                i += 1;
                let case = args
                    .get(i)
                    .ok_or_else(|| "--case requires a fixture case name".to_string())?;
                only_case = Some(case.clone());
            }
            "--retokenize" => retokenize = true,
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument {other:?}\n\n{}", usage())),
        }
        i += 1;
    }
    Ok((only_case, retokenize))
}

fn parse_new(args: &[String]) -> Result<Command, String> {
    let mut case = None;
    let mut from = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--case" => {
                i += 1;
                case = Some(
                    args.get(i)
                        .ok_or_else(|| "--case requires a fixture case name".to_string())?
                        .clone(),
                );
            }
            "--from" => {
                i += 1;
                from = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--from requires a JSON path".to_string())?,
                ));
            }
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument {other:?}\n\n{}", usage())),
        }
        i += 1;
    }

    Ok(Command::New {
        case: case.ok_or_else(|| "new requires --case CASE".to_string())?,
        from: from.ok_or_else(|| "new requires --from request.json".to_string())?,
    })
}

fn parse_command() -> Result<Option<Command>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        return Ok(None);
    }

    let Some((first, rest)) = args.split_first() else {
        return Ok(Some(Command::Regenerate {
            only_case: env_case(),
        }));
    };

    match first.as_str() {
        "regenerate" => Ok(Some(Command::Regenerate {
            only_case: parse_case_filter(rest)?,
        })),
        "refresh" => {
            let (only_case, retokenize) = parse_refresh(rest)?;
            Ok(Some(Command::Refresh {
                only_case,
                retokenize,
            }))
        }
        "validate" => Ok(Some(Command::Validate {
            only_case: parse_case_filter(rest)?,
        })),
        "new" => Ok(Some(parse_new(rest)?)),
        _ if first.starts_with('-') => Ok(Some(Command::Regenerate {
            only_case: parse_case_filter(&args)?,
        })),
        other => Err(format!("unknown command {other:?}\n\n{}", usage())),
    }
}

async fn response_json(
    response: reqwest::Response,
    label: &str,
) -> Result<serde_json::Value, String> {
    let status = response.status();
    if !status.is_success() {
        let body = response
            .text()
            .await
            .unwrap_or_else(|e| format!("<failed to read body: {e}>"));
        return Err(format!("{label} returned {status}: {body}"));
    }
    response
        .json()
        .await
        .map_err(|e| format!("{label} response was not JSON: {e}"))
}

async fn regenerate_turn(
    client: &reqwest::Client,
    case: &str,
    previous_fixtures: &[RequestFixture],
    settings: turnstile_core::fixture_support::FixtureSettings,
    turn: LoadedRequestFixture,
) -> Result<RequestFixture, String> {
    let LoadedRequestFixture {
        number,
        name,
        path,
        mut fixture,
        request,
    } = turn;

    let (prompt, local_input_tokens) =
        render_prompt_and_tokens_for_regeneration(previous_fixtures, settings, &request)
            .map_err(|e| format!("[{case}/{name}] rendering prompt: {e}"))?;
    let cfg = model_config_for_model(&request.model)
        .ok_or_else(|| format!("[{case}/{name}] unknown model {}", request.model))?;
    let backend_url = backend_url_for_alias(cfg.alias);

    let tokenize_value = response_json(
        client
            .post(format!("{backend_url}/tokenize"))
            .json(&serde_json::json!({"model": request.model, "prompt": prompt}))
            .send()
            .await
            .map_err(|e| format!("[{case}/{name}] /tokenize failed: {e}"))?,
        &format!("[{case}/{name}] /tokenize"),
    )
    .await?;
    let input_tokens: Vec<u32> = serde_json::from_value(tokenize_value["tokens"].clone())
        .map_err(|e| format!("[{case}/{name}] parsing /tokenize tokens: {e}\n{tokenize_value}"))?;
    if input_tokens != local_input_tokens {
        return Err(format!(
            "[{case}/{name}] local tokenizer and sglang /tokenize disagree"
        ));
    }

    let generate_req = generate_request_for_chat(&request, input_tokens.clone(), settings);
    let generate_value = response_json(
        client
            .post(format!("{backend_url}/generate"))
            .json(&generate_req)
            .send()
            .await
            .map_err(|e| format!("[{case}/{name}] /generate failed: {e}"))?,
        &format!("[{case}/{name}] /generate"),
    )
    .await?;
    let generate_body: GenerateResponse = serde_json::from_value(generate_value.clone())
        .map_err(|e| format!("[{case}/{name}] validating /generate response: {e}"))?;
    output_logprobs_for_response_checked(&generate_body)
        .map_err(|e| format!("[{case}/{name}] {e}"))?;

    if settings.return_routed_experts
        && generate_body
            .meta_info
            .routed_experts
            .as_ref()
            .is_none_or(|s| s.is_empty())
    {
        return Err(format!(
            "[{case}/{name}] expected non-empty routed_experts because settings.json enables return_routed_experts"
        ));
    }

    fixture.input_tokens = input_tokens;
    fixture.image_data = image_data_for_chat(&request);
    fixture.sglang_response = generate_value;
    fixture.response = expected_response(
        case,
        number,
        &request,
        &fixture.input_tokens,
        &generate_body,
        settings,
    )
    .map_err(|e| format!("[{case}/{name}] building expected response: {e}"))?;

    write_request_fixture(&path, &fixture);
    let txt = decoded_fixture_text(&request.model, &fixture)
        .map_err(|e| format!("[{case}/{name}] decoding combined tokens: {e}"))?;
    std::fs::write(path.with_extension("txt"), txt)
        .map_err(|e| format!("[{case}/{name}] writing decoded txt: {e}"))?;

    eprintln!("[{case}/{name}] regenerated via {backend_url}");
    Ok(fixture)
}

async fn regenerate(only_case: Option<String>) -> Result<(), String> {
    let client = reqwest::Client::new();
    for case in load_fixture_cases(&fixtures_dir(), only_case.as_deref()) {
        let mut regenerated = Vec::new();
        let settings = case.settings;
        for turn in case.requests {
            regenerated
                .push(regenerate_turn(&client, &case.name, &regenerated, settings, turn).await?);
        }
        write_training_fixture(&case.dir, &case.name, &regenerated, settings);
    }
    Ok(())
}

fn refresh(only_case: Option<String>, retokenize: bool) -> Result<(), String> {
    for case in load_fixture_cases(&fixtures_dir(), only_case.as_deref()) {
        let mut refreshed = Vec::new();
        let settings = case.settings;
        for turn in case.requests {
            let label = format!("{}/{}", case.name, turn.name);
            let response: GenerateResponse =
                serde_json::from_value(turn.fixture.sglang_response.clone())
                    .map_err(|e| format!("[{label}] parsing sglang_response: {e}"))?;
            output_logprobs_for_response_checked(&response)
                .map_err(|e| format!("[{label}] {e}"))?;

            let mut fixture = turn.fixture;
            if retokenize {
                let (_, input_tokens) = render_prompt_and_tokens(&turn.request)
                    .map_err(|e| format!("[{label}] {e}"))?;
                fixture.input_tokens = input_tokens;
                fixture.image_data = image_data_for_chat(&turn.request);
            }
            fixture.response = expected_response(
                &case.name,
                turn.number,
                &turn.request,
                &fixture.input_tokens,
                &response,
                settings,
            )
            .map_err(|e| format!("[{label}] building expected response: {e}"))?;

            write_request_fixture(&turn.path, &fixture);
            if retokenize {
                let txt = decoded_fixture_text(&turn.request.model, &fixture)
                    .map_err(|e| format!("[{label}] decoding combined tokens: {e}"))?;
                std::fs::write(turn.path.with_extension("txt"), txt)
                    .map_err(|e| format!("[{label}] writing decoded txt: {e}"))?;
            }
            eprintln!("[{label}] refreshed expected response");
            refreshed.push(fixture);
        }
        write_training_fixture(&case.dir, &case.name, &refreshed, settings);
    }
    Ok(())
}

fn validate_case(case: FixtureCase) -> Vec<String> {
    let mut failures = Vec::new();

    for turn in &case.requests {
        let label = format!("{}/{}", case.name, turn.name);
        let response: GenerateResponse =
            match serde_json::from_value(turn.fixture.sglang_response.clone()) {
                Ok(response) => response,
                Err(e) => {
                    failures.push(format!("[{label}] parsing sglang_response: {e}"));
                    continue;
                }
            };
        if let Err(e) = output_logprobs_for_response_checked(&response) {
            failures.push(format!("[{label}] {e}"));
        }
        if case.settings.return_routed_experts
            && response
                .meta_info
                .routed_experts
                .as_ref()
                .is_none_or(|s| s.is_empty())
        {
            failures.push(format!(
                "[{label}] settings.json enables return_routed_experts, but fixture sglang_response has no routed_experts"
            ));
        }

        let expected_txt = std::fs::read_to_string(turn.path.with_extension("txt"));
        match expected_txt {
            Ok(expected_txt) => match decoded_fixture_text(&turn.request.model, &turn.fixture) {
                Ok(decoded) if decoded == expected_txt => {}
                Ok(_) => failures.push(format!("[{label}] decoded txt does not match fixture")),
                Err(e) => failures.push(format!("[{label}] decoding fixture txt: {e}")),
            },
            Err(e) => failures.push(format!("[{label}] reading decoded txt: {e}")),
        }
    }

    let expected_training_path = case.dir.join("training.json");
    match std::fs::read_to_string(&expected_training_path) {
        Ok(body) => {
            if let Err(e) = serde_json::from_str::<serde_json::Value>(&body) {
                failures.push(format!("[{}] parsing training.json: {e}", case.name));
            }
        }
        Err(e) => failures.push(format!("[{}] reading training.json: {e}", case.name)),
    }

    failures
}

fn validate(only_case: Option<String>) -> Result<(), String> {
    let mut failures = Vec::new();
    let mut case_count = 0;
    for case in load_fixture_cases(&fixtures_dir(), only_case.as_deref()) {
        case_count += 1;
        failures.extend(validate_case(case));
    }

    if case_count == 0 {
        return Err("no fixture cases found".to_string());
    }
    if failures.is_empty() {
        eprintln!("validated {case_count} tokenization fixture case(s)");
        Ok(())
    } else {
        Err(format!(
            "tokenization fixture validation failed ({}):\n{}",
            failures.len(),
            failures.join("\n")
        ))
    }
}

fn load_scaffold_request(from: PathBuf) -> Result<serde_json::Value, String> {
    let value: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&from).map_err(|e| format!("reading {}: {e}", from.display()))?,
    )
    .map_err(|e| format!("parsing {}: {e}", from.display()))?;

    let request = value.get("request").cloned().unwrap_or(value);
    serde_json::from_value::<CreateChatCompletionRequest>(request.clone()).map_err(|e| {
        format!(
            "{} does not contain a valid chat completion request: {e}",
            from.display()
        )
    })?;
    Ok(request)
}

fn new_fixture(case: String, from: PathBuf) -> Result<(), String> {
    let request = load_scaffold_request(from)?;
    let case_dir = fixtures_dir().join(&case);
    std::fs::create_dir(&case_dir)
        .map_err(|e| format!("creating fixture dir {}: {e}", case_dir.display()))?;

    let path = request_fixture_path(&case_dir, 1);
    let fixture = scaffold_request_fixture(request);
    write_pretty_json(&path, &fixture, "new request fixture");
    eprintln!("created {}", path.display());
    Ok(())
}

#[tokio::main]
async fn main() {
    pyo3::prepare_freethreaded_python();

    let result = match parse_command() {
        Ok(None) => {
            println!("{}", usage());
            Ok(())
        }
        Ok(Some(Command::Regenerate { only_case })) => regenerate(only_case).await,
        Ok(Some(Command::Refresh {
            only_case,
            retokenize,
        })) => refresh(only_case, retokenize),
        Ok(Some(Command::Validate { only_case })) => validate(only_case),
        Ok(Some(Command::New { case, from })) => new_fixture(case, from),
        Err(e) => Err(e),
    };

    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
