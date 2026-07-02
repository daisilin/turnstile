// Dev helper: render a fixture case's input prompt+tokens the way Turnstile
// serves it (stateful across prior turns), for building feigned fixtures
// offline. Prints JSON {"prompt":..., "input_tokens":[...]} for the given turn.
//
// Usage: render_case_input <request.json> [prev_fixture.json ...]
//
// The response_parser is read from settings.json next to <request.json> (it
// only affects multi-turn prefix matching); it falls back to the default
// parser when no settings.json is present, so this works for any model.
use async_openai::types::chat::CreateChatCompletionRequest;
use turnstile_core::fixture_support::{
    FixtureSettings, RequestFixture, load_fixture_settings,
    render_prompt_and_tokens_for_regeneration,
};

fn main() {
    pyo3::prepare_freethreaded_python();
    let mut args = std::env::args().skip(1);
    let request_path = std::path::PathBuf::from(
        args.next()
            .expect("usage: render_case_input <request.json> [prev_fixture.json ...]"),
    );
    let raw = std::fs::read_to_string(&request_path).unwrap();
    let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let request_value = value.get("request").cloned().unwrap_or(value);
    let req: CreateChatCompletionRequest = serde_json::from_value(request_value).unwrap();

    let mut previous: Vec<RequestFixture> = Vec::new();
    for prev_path in args {
        let raw = std::fs::read_to_string(&prev_path).unwrap();
        let fixture: RequestFixture = serde_json::from_str(&raw).unwrap();
        previous.push(fixture);
    }

    // Read the case's parser from its settings.json (default if absent).
    let settings: FixtureSettings = match request_path.parent() {
        Some(dir) => load_fixture_settings(dir),
        None => FixtureSettings::default(),
    };
    let (prompt, input_tokens) =
        render_prompt_and_tokens_for_regeneration(&previous, settings, &req).expect("render");
    let out = serde_json::json!({"prompt": prompt, "input_tokens": input_tokens});
    println!("{}", serde_json::to_string(&out).unwrap());
}
