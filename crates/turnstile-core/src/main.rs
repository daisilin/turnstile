#[tokio::main]
async fn main() {
    pyo3::prepare_freethreaded_python();
    turnstile_core::serve().await;
}
