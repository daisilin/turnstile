// Qwen tool-call parsers. One file per parser (`permissive`, `sglang`); any code
// shared across them lives here in the parent module.
mod permissive;
mod sglang;

pub(super) use permissive::parse as parse_permissive;
pub(super) use sglang::parse as parse_sglang;
