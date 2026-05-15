mod proxy;

use pyo3::prelude::*;

#[pyclass(frozen)]
pub struct TrainingSequence {
    #[pyo3(get)]
    pub tokens: Vec<u32>,
    #[pyo3(get)]
    pub logprobs: Vec<f64>,
    #[pyo3(get)]
    pub segment_info: Vec<(bool, usize)>,
    #[pyo3(get)]
    pub weight_versions: Vec<(usize, String)>,
    #[pyo3(get)]
    pub routed_experts: Option<String>,
}

#[pymethods]
impl TrainingSequence {
    fn __repr__(&self) -> String {
        format!(
            "TrainingSequence(tokens={}, logprobs={}, segment_info={}, weight_versions={}, routed_experts={})",
            format_vec_short(&self.tokens),
            format_vec_short(&self.logprobs),
            format_vec_short(&self.segment_info),
            format_vec_short(&self.weight_versions),
            format_option_str_short(&self.routed_experts),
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

fn format_option_str_short(v: &Option<String>) -> String {
    match v {
        Some(s) if s.len() <= 32 => format!("Some({s:?})"),
        Some(s) => {
            let prefix: String = s.chars().take(32).collect();
            format!("Some({prefix:?}... len={})", s.len())
        }
        None => "None".to_string(),
    }
}

#[pymodule]
fn turnstile(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<proxy::Proxy>()?;
    m.add_class::<TrainingSequence>()?;
    Ok(())
}
