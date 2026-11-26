//! `ImageSequence`, the only supported imageset (PLAN §4.2).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSequence {
    #[serde(rename = "__id__")]
    pub id: String,
    /// The Nexus master file (or image template).
    pub template: String,
    /// 0-based indices into the file's images; present for single-file formats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_file_indices: Option<Vec<usize>>,
    pub mask: Option<String>,
    pub gain: Option<String>,
    pub pedestal: Option<String>,
    pub dx: Option<String>,
    pub dy: Option<String>,
    /// `dynamic_shadowing`, `multi_panel`, … kept as written.
    pub params: Map<String, Value>,
}

impl ImageSequence {
    pub fn new(template: String, single_file_indices: Option<Vec<usize>>) -> Self {
        let mut params = Map::new();
        params.insert("dynamic_shadowing".into(), Value::String("Auto".into()));
        params.insert("multi_panel".into(), Value::Bool(false));
        ImageSequence {
            id: "ImageSequence".into(),
            template,
            single_file_indices,
            mask: None,
            gain: None,
            pedestal: None,
            dx: None,
            dy: None,
            params,
        }
    }
}
