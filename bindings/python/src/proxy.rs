use std::net::SocketAddr;
use std::str::FromStr;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use turnstile_core::{
    MultimodalTrainingPayloadMode, ResponseParser, RoutedExpertsMode, ServerConfig, ServerHandle,
};

use crate::{TrainingImage, TrainingProcessedImage, TrainingSequence};

#[pyclass]
pub struct Proxy {
    runtime: tokio::runtime::Runtime,
    handle: Option<ServerHandle>,
    addr: Option<SocketAddr>,
}

#[pymethods]
impl Proxy {
    #[new]
    #[pyo3(signature = (backend_url, model, listen_addr=None, return_routed_experts=false, sglang_group_cache_namespace=false, multimodal_training_payload="raw_and_processed_image_data", routed_experts_mode="strict", response_parser="qwen_permissive"))]
    fn new(
        py: Python<'_>,
        backend_url: String,
        model: String,
        listen_addr: Option<String>,
        return_routed_experts: bool,
        sglang_group_cache_namespace: bool,
        multimodal_training_payload: &str,
        routed_experts_mode: &str,
        response_parser: &str,
    ) -> PyResult<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("failed to create tokio runtime: {e}")))?;

        let config = ServerConfig {
            backend_url,
            model,
            listen_addr: listen_addr.unwrap_or_else(|| "127.0.0.1:0".to_string()),
            return_routed_experts,
            routed_experts_mode: RoutedExpertsMode::from_str(routed_experts_mode)
                .map_err(PyRuntimeError::new_err)?,
            sglang_group_cache_namespace,
            multimodal_training_payload: MultimodalTrainingPayloadMode::from_str(
                multimodal_training_payload,
            )
            .map_err(PyRuntimeError::new_err)?,
            response_parser: ResponseParser::from_str(response_parser)
                .map_err(PyRuntimeError::new_err)?,
        };

        let handle = py.allow_threads(|| ServerHandle::new(config));

        Ok(Self {
            runtime,
            handle: Some(handle),
            addr: None,
        })
    }

    fn start(&mut self, py: Python<'_>) -> PyResult<String> {
        let handle = self
            .handle
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("proxy already stopped"))?;

        let addr = py.allow_threads(|| self.runtime.block_on(handle.start()));

        self.addr = Some(addr);
        Ok(addr.to_string())
    }

    fn stop(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(ref mut handle) = self.handle {
            py.allow_threads(|| self.runtime.block_on(handle.stop()));
        }
        self.addr = None;
        Ok(())
    }

    #[getter]
    fn addr(&self) -> PyResult<Option<String>> {
        Ok(self.addr.map(|a| a.to_string()))
    }

    fn get_training_sequences(
        &self,
        py: Python<'_>,
        group_id: &str,
    ) -> PyResult<Vec<TrainingSequence>> {
        let handle = self
            .handle
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("proxy already stopped"))?;

        let seqs = handle
            .training_sequences(group_id)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        seqs.into_iter()
            .map(|s| {
                let images = s
                    .images
                    .into_iter()
                    .map(|image| {
                        Py::new(
                            py,
                            TrainingImage {
                                image_ref_hex: image.image_ref_hex,
                                bytes: image.bytes,
                            },
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let processed_images = s
                    .processed_images
                    .into_iter()
                    .map(|image| {
                        Py::new(
                            py,
                            TrainingProcessedImage {
                                image_ref_hex: image.image_ref_hex,
                                processor_family: image.processor_family,
                                image_grid_thw: image.image_grid_thw,
                                pixel_values_shape: image.pixel_values_shape,
                                pixel_values_fp32: image.pixel_values_fp32,
                            },
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(TrainingSequence {
                    tokens: s.tokens,
                    logprobs: s.logprobs,
                    segment_info: s.segment_info,
                    weight_versions: s.weight_versions,
                    routed_experts: s.routed_experts,
                    images,
                    processed_images,
                })
            })
            .collect::<PyResult<Vec<_>>>()
    }

    #[pyo3(signature = (max_trajectory_tokens=None))]
    fn create_group(&self, max_trajectory_tokens: Option<u32>) -> PyResult<String> {
        let handle = self
            .handle
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("proxy already stopped"))?;
        handle
            .create_group(max_trajectory_tokens)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn clear_group(&self, group_id: &str) -> PyResult<()> {
        let handle = self
            .handle
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("proxy already stopped"))?;
        handle.clear_group(group_id);
        Ok(())
    }

    fn __enter__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if slf.addr.is_none() {
            let this = &mut *slf;
            let handle = this
                .handle
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("proxy already stopped"))?;
            let rt = &this.runtime;
            let addr = py.allow_threads(|| rt.block_on(handle.start()));
            this.addr = Some(addr);
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, pyo3::types::PyAny>>,
        _exc_val: Option<&Bound<'_, pyo3::types::PyAny>>,
        _exc_tb: Option<&Bound<'_, pyo3::types::PyAny>>,
    ) -> PyResult<bool> {
        self.stop(py)?;
        Ok(false)
    }
}
