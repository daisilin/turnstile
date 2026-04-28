use pyo3::prelude::*;

#[pymodule]
fn turnstile(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
