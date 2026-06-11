mod proxy;

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use turnstile_core::{MultimodalTrainingPayloadMode, RoutedExpertsMode};

#[pyclass(frozen)]
pub struct TrainingImage {
    #[pyo3(get)]
    pub image_ref_hex: String,
    pub bytes: Vec<u8>,
}

#[pymethods]
impl TrainingImage {
    #[getter]
    fn bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.bytes)
    }

    fn __repr__(&self) -> String {
        format!(
            "TrainingImage(image_ref_hex={:?}, len(bytes)={})",
            self.image_ref_hex,
            self.bytes.len(),
        )
    }
}

#[pyclass(frozen)]
pub struct TrainingProcessedImage {
    #[pyo3(get)]
    pub image_ref_hex: String,
    #[pyo3(get)]
    pub processor_family: String,
    #[pyo3(get)]
    pub image_grid_thw: Vec<u32>,
    #[pyo3(get)]
    pub pixel_values_shape: Vec<usize>,
    pub pixel_values_fp32: Vec<u8>,
}

#[pymethods]
impl TrainingProcessedImage {
    #[getter]
    fn pixel_values_fp32<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.pixel_values_fp32)
    }

    fn __repr__(&self) -> String {
        format!(
            "TrainingProcessedImage(image_ref_hex={:?}, processor_family={:?}, image_grid_thw={:?}, pixel_values_shape={:?}, len(pixel_values_fp32)={})",
            self.image_ref_hex,
            self.processor_family,
            self.image_grid_thw,
            self.pixel_values_shape,
            self.pixel_values_fp32.len(),
        )
    }
}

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
    #[pyo3(get)]
    pub images: Vec<Py<TrainingImage>>,
    #[pyo3(get)]
    pub processed_images: Vec<Py<TrainingProcessedImage>>,
}

#[pymethods]
impl TrainingSequence {
    fn __repr__(&self) -> String {
        format!(
            "TrainingSequence(tokens={}, logprobs={}, segment_info={}, weight_versions={}, routed_experts={}, images=[{}], processed_images=[{}])",
            format_vec_short(&self.tokens),
            format_vec_short(&self.logprobs),
            format_vec_short(&self.segment_info),
            format_vec_short(&self.weight_versions),
            format_option_str_short(&self.routed_experts),
            self.images.len(),
            self.processed_images.len(),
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
    m.add_class::<MultimodalTrainingPayloadMode>()?;
    m.add_class::<RoutedExpertsMode>()?;
    m.add_class::<TrainingSequence>()?;
    m.add_class::<TrainingImage>()?;
    m.add_class::<TrainingProcessedImage>()?;
    Ok(())
}
