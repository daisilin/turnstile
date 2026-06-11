use std::str::FromStr;

use base64::Engine;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::AppError;

pub(crate) type RoutedExperts = Vec<i32>;

#[pyclass(eq, eq_int, rename_all = "SCREAMING_SNAKE_CASE")]
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutedExpertsMode {
    #[default]
    Strict,
    Latest,
}

#[pymethods]
impl RoutedExpertsMode {
    #[getter]
    pub fn value(&self) -> &'static str {
        self.as_str()
    }

    fn __str__(&self) -> &'static str {
        self.as_str()
    }
}

impl RoutedExpertsMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Latest => "latest",
        }
    }
}

impl FromStr for RoutedExpertsMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "strict" => Ok(Self::Strict),
            "latest" => Ok(Self::Latest),
            _ => Err(format!(
                "unknown routed experts mode {value:?}; expected one of strict, latest"
            )),
        }
    }
}

pub(crate) fn decode(routed_experts: &str) -> Result<RoutedExperts, AppError> {
    decode_to_ids(routed_experts)
        .map_err(|e| AppError::Internal(format!("invalid routed_experts from backend: {e}")))
}

pub(crate) fn decode_to_ids(routed_experts: &str) -> Result<RoutedExperts, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(routed_experts)
        .map_err(|e| format!("base64 decode failed: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "decoded byte length {} is not divisible by 4",
            bytes.len()
        ));
    }

    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

pub(crate) fn encode(routed_experts: &[i32]) -> String {
    let mut bytes = Vec::with_capacity(routed_experts.len() * 4);
    for expert_id in routed_experts {
        bytes.extend_from_slice(&expert_id.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(crate) fn incoming_extends_previous(
    previous: Option<&[i32]>,
    incoming: Option<&[i32]>,
) -> bool {
    match (previous, incoming) {
        (Some(previous), Some(incoming)) => incoming.starts_with(previous),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_experts_round_trip_base64_int32_payload() {
        let ids = vec![1, 2, -3, 1024];
        let encoded = encode(&ids);

        assert_eq!(decode_to_ids(&encoded).unwrap(), ids);
    }

    #[test]
    fn routed_experts_reject_invalid_base64() {
        let err = decode_to_ids("not base64").unwrap_err();

        assert!(err.contains("base64 decode failed"));
    }

    #[test]
    fn routed_experts_reject_unaligned_bytes() {
        let err = decode_to_ids("AQI=").unwrap_err();

        assert_eq!(err, "decoded byte length 2 is not divisible by 4");
    }

    #[test]
    fn incoming_routed_experts_must_prefix_extend_previous() {
        assert!(incoming_extends_previous(Some(&[1, 2]), Some(&[1, 2, 3])));
        assert!(!incoming_extends_previous(Some(&[1, 2]), Some(&[1, 9, 3])));
        assert!(incoming_extends_previous(None, Some(&[1, 2, 3])));
        assert!(incoming_extends_previous(Some(&[1, 2]), None));
    }

    #[test]
    fn routed_experts_mode_parses_expected_values() {
        assert_eq!(
            "strict".parse::<RoutedExpertsMode>().unwrap(),
            RoutedExpertsMode::Strict
        );
        assert_eq!(
            "latest".parse::<RoutedExpertsMode>().unwrap(),
            RoutedExpertsMode::Latest
        );
        assert_eq!(RoutedExpertsMode::default(), RoutedExpertsMode::Strict);
    }

    #[test]
    fn routed_experts_mode_rejects_unknown_values() {
        let err = "relaxed".parse::<RoutedExpertsMode>().unwrap_err();

        assert!(err.contains("unknown routed experts mode"));
    }
}
