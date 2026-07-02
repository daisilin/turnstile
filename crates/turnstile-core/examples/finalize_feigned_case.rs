// Dev helper: finalize a feigned fixture case offline (no backend).
//
// After build_feigned_glm_fixture.py has written input_tokens + sglang_response
// into each request_N.json, this recomputes the derived artifacts exactly as the
// regenerate binary would have, minus the network round-trip:
//   - the Turnstile `response` (expected_response)
//   - the decoded request_N.txt
//   - training.json
//
// The authoritative SGLang `response` is then produced by running
// regenerate_sglang_responses.py, which overwrites the Turnstile placeholder.
use turnstile_core::fixture_support::{
    FixtureSettings, RequestFixture, decoded_fixture_text, expected_response, fixtures_dir,
    load_request_fixtures, parse_sglang_response, write_request_fixture, write_training_fixture,
};

fn main() {
    pyo3::prepare_freethreaded_python();
    let case = std::env::args()
        .nth(1)
        .expect("usage: finalize_feigned_case <case>");
    let case_dir = fixtures_dir().join(&case);
    let settings: FixtureSettings = {
        let raw =
            std::fs::read_to_string(case_dir.join("settings.json")).expect("read settings.json");
        serde_json::from_str(&raw).expect("parse settings.json")
    };

    let turns = load_request_fixtures(&case, &case_dir);
    let mut regenerated: Vec<RequestFixture> = Vec::new();
    for turn in turns {
        let mut fixture = turn.fixture;
        let response = parse_sglang_response(&fixture);
        fixture.response = expected_response(
            &case,
            turn.number,
            &turn.request,
            &fixture.input_tokens,
            &response,
            settings,
        )
        .expect("building expected response");
        write_request_fixture(&turn.path, &fixture);
        let txt =
            decoded_fixture_text(&turn.request.model, &fixture).expect("decoding combined tokens");
        std::fs::write(turn.path.with_extension("txt"), txt).expect("write txt");
        regenerated.push(fixture);
    }
    write_training_fixture(&case_dir, &case, &regenerated, settings);
    eprintln!("[{case}] finalized {} turn(s) offline", regenerated.len());
}
