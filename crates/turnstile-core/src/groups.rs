use std::collections::HashMap;

use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};

use crate::{AppError, AppState};

// sGLang (pre sgl-project/sglang#22546) rejects requests where
// input_tokens + max_new_tokens >= max_model_len.
const BACKEND_TOKEN_BUFFER: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct GroupMetadata {
    pub max_trajectory_tokens: Option<u32>,
}

impl GroupMetadata {
    pub fn new(max_trajectory_tokens: Option<u32>, max_model_len: u32) -> Result<Self, AppError> {
        if max_trajectory_tokens == Some(0) {
            return Err(AppError::BadRequest(
                "max_trajectory_tokens must be greater than 0".to_string(),
            ));
        }
        let cap = max_model_len.saturating_sub(BACKEND_TOKEN_BUFFER);
        let effective = match max_trajectory_tokens {
            None => cap,
            Some(n) => n.min(cap),
        };
        Ok(Self {
            max_trajectory_tokens: Some(effective),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GroupStore {
    groups: HashMap<String, GroupMetadata>,
}

impl GroupStore {
    pub(crate) fn create(&mut self, metadata: GroupMetadata) -> String {
        loop {
            let id = uuid::Uuid::new_v4().to_string();
            if self.groups.insert(id.clone(), metadata).is_none() {
                return id;
            }
        }
    }

    pub(crate) fn contains(&self, id: &str) -> bool {
        self.groups.contains_key(id)
    }

    pub(crate) fn get(&self, id: &str) -> Option<GroupMetadata> {
        self.groups.get(id).copied()
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateGroupRequest {
    #[serde(default)]
    max_trajectory_tokens: Option<u32>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CreateGroupResponse {
    group_id: String,
    max_trajectory_tokens: Option<u32>,
}

pub(crate) async fn create_group(
    State(state): State<AppState>,
    Json(req): Json<CreateGroupRequest>,
) -> Result<Json<CreateGroupResponse>, AppError> {
    let metadata = GroupMetadata::new(req.max_trajectory_tokens, state.max_model_len)?;
    let group_id = state
        .groups
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .create(metadata);

    Ok(Json(CreateGroupResponse {
        group_id,
        max_trajectory_tokens: metadata.max_trajectory_tokens,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn created_groups_are_uuid_strings() {
        let mut store = GroupStore::default();
        let id = store.create(GroupMetadata::new(Some(128), u32::MAX).unwrap());

        uuid::Uuid::parse_str(&id).expect("created group id should be a uuid");
        assert!(store.contains(&id));
        assert_eq!(
            store.get(&id),
            Some(GroupMetadata {
                max_trajectory_tokens: Some(128)
            })
        );
    }

    #[test]
    fn none_defaults_to_max_model_len_minus_one() {
        assert_eq!(
            GroupMetadata::new(None, 4096).unwrap(),
            GroupMetadata {
                max_trajectory_tokens: Some(4095)
            }
        );
    }

    #[test]
    fn clamps_to_max_model_len_minus_one() {
        assert_eq!(
            GroupMetadata::new(Some(8192), 4096).unwrap(),
            GroupMetadata {
                max_trajectory_tokens: Some(4095)
            }
        );
    }

    #[test]
    fn at_max_model_len_is_clamped() {
        assert_eq!(
            GroupMetadata::new(Some(4096), 4096).unwrap(),
            GroupMetadata {
                max_trajectory_tokens: Some(4095)
            }
        );
    }

    #[test]
    fn within_max_model_len_is_preserved() {
        assert_eq!(
            GroupMetadata::new(Some(2048), 4096).unwrap(),
            GroupMetadata {
                max_trajectory_tokens: Some(2048)
            }
        );
    }

    #[test]
    fn rejects_zero_max_trajectory_tokens() {
        assert!(matches!(
            GroupMetadata::new(Some(0), 4096),
            Err(AppError::BadRequest(_))
        ));
    }
}
