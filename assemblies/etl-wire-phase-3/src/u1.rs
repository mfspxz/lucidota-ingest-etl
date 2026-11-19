use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// A discovered source document reference (pre-ingestion).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRef {
    pub path: String,
    pub kind: String,
    pub size_bytes: u64,
}

/// Configuration for a filesystem walk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanConfig {
    pub root: String,
    pub include_extensions: Vec<String>,
    pub exclude_dirs: Vec<String>,
    pub max_depth: usize,
}

impl Default for ScanConfig {
    fn default() -> Self {
        ScanConfig {
            root: ".".to_string(),
            include_extensions: vec![
                "rs".into(),
                "md".into(),
                "txt".into(),
                "toml".into(),
                "json".into(),
                "yaml".into(),
                "yml".into(),
            ],
            exclude_dirs: vec![
                ".git".into(),
                "target".into(),
                "node_modules".into(),
                ".venv".into(),
                "dist".into(),
                "build".into(),
            ],
            max_depth: 64,
        }
    }
}

/// Trait separating source discovery from content ingestion.
pub trait SourceDiscoverer {
    fn discover(&self, config: &ScanConfig) -> Result<Vec<SourceRef>, OrganelleError>;
}

/// Filesystem-walk connector (the only connector from the repository audit).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesystemWalker;

impl FilesystemWalker {
    fn should_exclude_dir(name: &str, excludes: &[String]) -> bool {
        excludes.iter().any(|e| e == name)
    }

    fn has_included_ext(path: &Path, includes: &[String]) -> bool {
        match path.extension().and_then(|e| e.to_str()) {
            Some(ext) => includes.iter().any(|i| i == ext),
            None => false,
        }
    }

    fn walk(
        dir: &Path,
        config: &ScanConfig,
        depth: usize,
        out: &mut Vec<SourceRef>,
    ) -> Result<(), OrganelleError> {
        if depth > config.max_depth {
            return Ok(());
        }
        let entries = std::fs::read_dir(dir).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("read_dir {}: {}", dir.display(), e))
        })?;
        let mut collected: Vec<PathBuf> = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| {
                OrganelleError::ExecutionFailed(format!("dir entry: {}", e))
            })?;
            collected.push(entry.path());
        }
        collected.sort();
        for path in collected {
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                if Self::should_exclude_dir(&name, &config.exclude_dirs) {
                    continue;
                }
                Self::walk(&path, config, depth + 1, out)?;
            } else if meta.is_file() {
                if Self::has_included_ext(&path, &config.include_extensions) {
                    out.push(SourceRef {
                        path: path.to_string_lossy().to_string(),
                        kind: "file".to_string(),
                        size_bytes: meta.len(),
                    });
                }
            }
        }
        Ok(())
    }
}

impl SourceDiscoverer for FilesystemWalker {
    fn discover(&self, config: &ScanConfig) -> Result<Vec<SourceRef>, OrganelleError> {
        let root = Path::new(&config.root);
        if !root.exists() {
            return Err(OrganelleError::ExecutionFailed(format!(
                "root does not exist: {}",
                config.root
            )));
        }
        let mut out = Vec::new();
        Self::walk(root, config, 0, &mut out)?;
        out.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(out)
    }
}

/// SourceDiscovery: WO-040 (wiring): re-implement the accepted WO-040 SourceDiscovery as a typed organelle with input %global:Text and output %global:SourceDoc. Source discovery interface: define a Rust trait for source discovery, separate source discovery from content ingestion, support the existing connectors discovered during repository audit (filesystem walk; do not invent additional connectors). Acceptance: discovery can enumerate sources without modifying database records. [PORT] PORT KORPUS scan: verify scan/exclusion rules against KORPUS at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDiscovery;

impl Organelle for SourceDiscovery {
    fn name(&self) -> &str {
        "source-discovery"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let raw = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        // Input is a JSON-encoded ScanConfig (or empty for defaults).
        let config: ScanConfig = if raw.trim().is_empty() {
            ScanConfig::default()
        } else {
            serde_json::from_str(raw).map_err(|e| {
                OrganelleError::ExecutionFailed(format!("invalid scan config: {}", e))
            })?
        };

        let walker = FilesystemWalker;
        let sources = walker.discover(&config)?;

        let payload = serde_json::json!({
            "root": config.root,
            "count": sources.len(),
            "sources": sources,
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            payload,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_smoke() {
        let o = SourceDiscovery;
        assert_eq!(o.name(), "source-discovery");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Text");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "SourceDoc");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = SourceDiscovery;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_non_string_input() {
        let o = SourceDiscovery;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(42),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn discovers_files_in_temp_dir() {
        let base = std::env::temp_dir().join(format!(
            "sd_test_{}_{}",
            std::process::id(),
            "a"
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("sub")).unwrap();
        std::fs::create_dir_all(base.join("target")).unwrap();
        std::fs::write(base.join("a.rs"), "fn main(){}").unwrap();
        std::fs::write(base.join("b.md"), "# hi").unwrap();
        std::fs::write(base.join("sub").join("c.txt"), "x").unwrap();
        std::fs::write(base.join("target").join("skip.rs"), "x").unwrap();
        std::fs::write(base.join("ignored.bin"), "x").unwrap();

        let cfg = ScanConfig {
            root: base.to_string_lossy().to_string(),
            ..Default::default()
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(serde_json::to_string(&cfg).unwrap()),
        );
        let out = SourceDiscovery.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "SourceDoc");
        let sources = out[0].data["sources"].as_array().unwrap();
        let paths: Vec<String> = sources
            .iter()
            .map(|s| s["path"].as_str().unwrap().to_string())
            .collect();
        assert!(paths.iter().any(|p| p.ends_with("a.rs")));
        assert!(paths.iter().any(|p| p.ends_with("b.md")));
        assert!(paths.iter().any(|p| p.ends_with("c.txt")));
        assert!(!paths.iter().any(|p| p.contains("target")));
        assert!(!paths.iter().any(|p| p.ends_with("ignored.bin")));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn missing_root_errors() {
        let cfg = ScanConfig {
            root: "/definitely/not/a/real/path/xyz".to_string(),
            ..Default::default()
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(serde_json::to_string(&cfg).unwrap()),
        );
        let err = SourceDiscovery.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn empty_input_uses_defaults() {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(""),
        );
        // Default root is "." which exists; should succeed.
        let out = SourceDiscovery.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "SourceDoc");
    }
}