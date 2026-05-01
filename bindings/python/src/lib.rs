mod proxy;

use pyo3::prelude::*;

#[pyclass(frozen)]
pub struct TrainingSequence {
    #[pyo3(get)]
    pub tokens: Vec<u32>,
    #[pyo3(get)]
    pub logprobs: Vec<f64>,
    #[pyo3(get)]
    pub mask: Vec<bool>,
}

#[pymethods]
impl TrainingSequence {
    fn __repr__(&self) -> String {
        format!(
            "TrainingSequence(tokens={}, logprobs={}, mask={})",
            format_vec_short(&self.tokens),
            format_vec_short(&self.logprobs),
            format_vec_short(&self.mask),
        )
    }
}

fn format_vec_short<T: std::fmt::Debug>(v: &[T]) -> String {
    if v.len() <= 6 {
        format!("{v:?}")
    } else {
        format!(
            "[{:?}, {:?}, {:?}, ..., {:?}, {:?}, {:?}]",
            v[0],
            v[1],
            v[2],
            v[v.len() - 3],
            v[v.len() - 2],
            v[v.len() - 1],
        )
    }
}

#[pymodule]
fn turnstile(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<proxy::Proxy>()?;
    m.add_class::<TrainingSequence>()?;
    Ok(())
}
