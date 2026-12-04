use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

pub fn ensure_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path).with_context(|| format!("create dir {}", path.display()))?;
    Ok(())
}

pub fn confine_input(path: &str, root: &Path) -> Result<PathBuf> {
    let candidate = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        root.join(path)
    };
    let canonical_root = root.canonicalize().with_context(|| format!("canonicalize root {}", root.display()))?;
    let canonical = candidate.canonicalize().with_context(|| format!("canonicalize input {}", candidate.display()))?;
    anyhow::ensure!(canonical.starts_with(&canonical_root), "input outside root: {}", candidate.display());
    Ok(canonical)
}

pub fn confine_output(path: &Path, root: &Path) -> Result<PathBuf> {
    let canonical_root = root.canonicalize().with_context(|| format!("canonicalize root {}", root.display()))?;
    let parent = path.parent().with_context(|| format!("output path has parent: {}", path.display()))?;
    ensure_dir(parent)?;
    let canonical_parent = parent.canonicalize().with_context(|| format!("canonicalize parent {}", parent.display()))?;
    anyhow::ensure!(canonical_parent.starts_with(&canonical_root), "output outside root: {}", path.display());
    Ok(path.to_path_buf())
}

pub fn atomic_publish(tmp: &Path, dest: &Path) -> Result<()> {
    let file = std::fs::File::open(tmp).with_context(|| format!("open temp {}", tmp.display()))?;
    file.sync_all().with_context(|| format!("sync temp {}", tmp.display()))?;
    drop(file);
    std::fs::rename(tmp, dest).with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
    Ok(())
}
