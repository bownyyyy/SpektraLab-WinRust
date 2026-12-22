//! Public Windows name and compatibility with the pre-fork development builds.
use std::path::{Path, PathBuf};

pub const NAME: &str = "SpektraLab-WinRust";
pub const MCP_NAME: &str = "spektralab-winrust";
pub const WATERMARK: &str = "SPEKTRALAB-WINRUST";

/// Use the existing Windows studio when it has saved preferences. Never move
/// a user's files or create a second settings tree over an existing one.
pub fn data_dir_under(parent: &Path) -> PathBuf {
    let current = parent.join(NAME);
    let legacy = parent.join("SpektraLab");
    if !current.exists() && legacy.join("ui_settings.json").is_file() {
        return legacy;
    }
    current
}

pub fn data_dir() -> PathBuf {
    let local = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    data_dir_under(&local)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_installs_are_separate_and_existing_studios_stay_in_place() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy = tmp.path().join("SpektraLab");
        let current = tmp.path().join(NAME);
        assert_eq!(data_dir_under(tmp.path()), current);
        std::fs::create_dir(&legacy).unwrap();
        assert_eq!(data_dir_under(tmp.path()), current);
        std::fs::write(legacy.join("ui_settings.json"), "{}").unwrap();
        assert_eq!(data_dir_under(tmp.path()), legacy);
        assert!(!current.exists());
        std::fs::create_dir(&current).unwrap();
        assert_eq!(data_dir_under(tmp.path()), current);
    }
}
