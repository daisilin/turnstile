//! HuggingFace `AutoProcessor` integration via PyO3.
//!
//! Turnstile keeps chat-template rendering and tokenization in Rust. Python is
//! used only for model-correct image processing metadata, specifically the
//! Qwen-VL `image_grid_thw` values and `merge_size` needed to know how many
//! `<|image_pad|>` tokens each rendered image placeholder expands to.

use std::sync::Arc;

use pyo3::Python;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::image_store::{ImageRef, ImageStore};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct QwenVlProcessedImageData {
    pub(crate) image_ref: ImageRef,
    pub(crate) pixel_values_fp32: Vec<u8>,
    pub(crate) pixel_values_shape: Vec<usize>,
    pub(crate) image_grid_thw: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum ProcessedMultimodalPayload {
    QwenVlImage(QwenVlProcessedImageData),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProcessedMultimodalData {
    pub(crate) payload: ProcessedMultimodalPayload,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProcessorOutput {
    /// Number of `<|image_pad|>` tokens each prompt image placeholder expands to.
    pub(crate) image_token_counts: Vec<usize>,
    /// One processed payload per image occurrence, in left-to-right prompt order.
    pub(crate) processed_multimodal_data: Vec<ProcessedMultimodalData>,
}

/// Wrapper over a Python `transformers.AutoProcessor` instance.
///
/// Loaded once per proxy at startup. Calls go through `process_images`, which
/// acquires the GIL, builds the image-processor input, and returns per-image
/// image-token counts. Text tokenization stays in Rust.
pub(crate) struct MultimodalProcessor {
    processor: PyObject,
}

impl std::fmt::Debug for MultimodalProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultimodalProcessor")
            .finish_non_exhaustive()
    }
}

impl MultimodalProcessor {
    /// Try to load the HF AutoProcessor for `model`. In the Python package this
    /// uses the already-running interpreter that imported `turnstile`; in the
    /// standalone binary it uses the Python runtime PyO3 was configured to
    /// embed. Returns `None` if the optional `transformers` package is not
    /// installed or if the model has no image-capable processor.
    pub(crate) fn try_load(model: &str) -> Result<Option<Arc<Self>>, AppError> {
        let result = Python::with_gil(|py| -> PyResult<Option<MultimodalProcessor>> {
            let transformers = match py.import("transformers") {
                Ok(m) => m,
                Err(e) => {
                    let etype = e.get_type(py).name()?.to_string();
                    if etype.contains("ModuleNotFoundError")
                        && e.to_string().contains("No module named 'transformers'")
                    {
                        tracing::info!(
                            model,
                            error = %e,
                            "transformers is not installed; running text-only"
                        );
                        return Ok(None);
                    }
                    return Err(e);
                }
            };

            let auto_processor = transformers.getattr("AutoProcessor")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("trust_remote_code", true)?;
            let load_result =
                auto_processor.call_method("from_pretrained", (model,), Some(&kwargs));
            let processor = match load_result {
                Ok(processor) => processor,
                Err(e) => {
                    let etype = e.get_type(py).name()?.to_string();
                    if etype.contains("ValueError") || etype.contains("EnvironmentError") {
                        tracing::info!(
                            model,
                            error = %e,
                            "no AutoProcessor available for this model; running text-only"
                        );
                        return Ok(None);
                    }
                    return Err(e);
                }
            };

            if !processor.hasattr("image_processor")? {
                tracing::info!(
                    model,
                    "AutoProcessor has no image_processor; running text-only"
                );
                return Ok(None);
            }

            Ok(Some(MultimodalProcessor {
                processor: processor.unbind(),
            }))
        });

        match result {
            Ok(Some(processor)) => Ok(Some(Arc::new(processor))),
            Ok(None) => Ok(None),
            Err(e) => Err(AppError::Internal(format!(
                "failed to load AutoProcessor for {model}: {e}"
            ))),
        }
    }

    /// Run the AutoProcessor image processor. `image_refs` must be in the same
    /// left-to-right occurrence order as the prompt's image placeholders.
    pub(crate) fn process_images(
        &self,
        image_refs: &[ImageRef],
        image_store: &Arc<ImageStore>,
    ) -> Result<ProcessorOutput, AppError> {
        let mut image_bytes: Vec<Arc<[u8]>> = Vec::with_capacity(image_refs.len());
        for image_ref in image_refs {
            let Some(bytes) = image_store.get(image_ref) else {
                return Err(AppError::Internal(format!(
                    "image_store missing bytes for ref {}",
                    image_ref.to_hex()
                )));
            };
            image_bytes.push(bytes);
        }

        Python::with_gil(|py| -> PyResult<ProcessorOutput> {
            let pil_module = py.import("PIL.Image")?;
            let io_module = py.import("io")?;
            let pil_images = PyList::empty(py);
            for bytes in &image_bytes {
                let py_bytes = PyBytes::new(py, bytes);
                let bytes_io = io_module.call_method1("BytesIO", (py_bytes,))?;
                let image = pil_module
                    .call_method1("open", (bytes_io,))?
                    .call_method1("convert", ("RGB",))?;
                pil_images.append(image)?;
            }

            let proc_kwargs = PyDict::new(py);
            proc_kwargs.set_item("images", &pil_images)?;
            proc_kwargs.set_item("return_tensors", "pt")?;
            let image_processor = self.processor.bind(py).getattr("image_processor")?;
            let processed = image_processor.call((), Some(&proc_kwargs))?;
            let merge_size: u32 = image_processor.getattr("merge_size")?.extract()?;
            let merge_area = merge_size.checked_mul(merge_size).ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "image processor merge_size {merge_size} overflows merge area"
                ))
            })?;

            let pixel_values = processed.get_item("pixel_values")?;
            let image_grid_thw = processed.get_item("image_grid_thw")?;
            let grid_list: Vec<Vec<u32>> = image_grid_thw.call_method0("tolist")?.extract()?;
            if grid_list.len() != image_refs.len() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "image_grid_thw has {} entries but {} images were submitted",
                    grid_list.len(),
                    image_refs.len()
                )));
            }

            let pv_fp32 = pixel_values
                .call_method1("to", (py.import("torch")?.getattr("float32")?,))?
                .call_method0("contiguous")?;
            let pv_shape: Vec<usize> = pv_fp32.getattr("shape")?.extract()?;
            if pv_shape.is_empty() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "pixel_values shape must not be empty",
                ));
            }
            let pv_numpy = pv_fp32.call_method0("numpy")?;
            let pv_bytes_obj = pv_numpy.call_method0("tobytes")?;
            let pv_bytes_full: &[u8] = pv_bytes_obj.extract()?;
            let pv_bytes_full = pv_bytes_full.to_vec();

            let total_patches: u32 = grid_list.iter().map(|g| g[0] * g[1] * g[2]).sum();
            let elements_per_patch = pv_shape.iter().skip(1).copied().product::<usize>().max(1);
            let bytes_per_patch = elements_per_patch * std::mem::size_of::<f32>();
            let expected_total_bytes = total_patches as usize * bytes_per_patch;
            if pv_bytes_full.len() != expected_total_bytes {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "pixel_values byte length {} != expected {} (total_patches={}, elements_per_patch={})",
                    pv_bytes_full.len(),
                    expected_total_bytes,
                    total_patches,
                    elements_per_patch,
                )));
            }

            let mut cursor = 0usize;
            let mut image_token_counts = Vec::with_capacity(image_refs.len());
            let mut processed_multimodal_data = Vec::with_capacity(image_refs.len());
            for (image_ref, grid) in image_refs.iter().zip(grid_list) {
                let patch_count = grid[0]
                    .checked_mul(grid[1])
                    .and_then(|v| v.checked_mul(grid[2]))
                    .ok_or_else(|| {
                        pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "image_grid_thw {:?} patch count overflows",
                            grid
                        ))
                    })?;
                if patch_count % merge_area != 0 {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "image_grid_thw {:?} patch count is not divisible by merge area {}",
                        grid, merge_area
                    )));
                }
                image_token_counts.push((patch_count / merge_area) as usize);

                let bytes_this_image = patch_count as usize * bytes_per_patch;
                let pixel_values_fp32 =
                    pv_bytes_full[cursor..cursor + bytes_this_image].to_vec();
                cursor += bytes_this_image;
                let mut pixel_values_shape = vec![patch_count as usize];
                pixel_values_shape.extend(pv_shape.iter().skip(1).copied());
                processed_multimodal_data.push(ProcessedMultimodalData {
                    payload: ProcessedMultimodalPayload::QwenVlImage(
                        QwenVlProcessedImageData {
                            image_ref: *image_ref,
                            pixel_values_fp32,
                            pixel_values_shape,
                            image_grid_thw: grid,
                        },
                    ),
                });
            }

            Ok(ProcessorOutput {
                image_token_counts,
                processed_multimodal_data,
            })
        })
        .map_err(|e| AppError::Internal(format!("multimodal processor error: {e}")))
    }
}
