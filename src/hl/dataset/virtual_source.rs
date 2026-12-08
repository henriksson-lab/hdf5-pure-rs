use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

use super::{Dataset, DatasetAccess};

impl Dataset {
    pub(super) fn resolve_virtual_source_path(
        vds_path: Option<&Path>,
        source: &str,
        access: &DatasetAccess,
    ) -> Result<PathBuf> {
        if source == "." {
            return vds_path.map(Path::to_path_buf).ok_or_else(|| {
                Error::Unsupported("same-file virtual dataset source has no file path".into())
            });
        }
        let source_path = Path::new(source);
        if source_path.is_absolute() && source_path.exists() {
            return Ok(source_path.to_path_buf());
        }
        // An unavailable absolute source is searched by basename. A relative
        // source keeps its directory components in every search location.
        let relative = if source_path.is_absolute() {
            let name = source_path.file_name().ok_or_else(|| {
                Error::InvalidFormat("virtual dataset source has no file name".into())
            })?;
            Path::new(name)
        } else {
            source_path
        };

        let prefixed = match std::env::var_os("HDF5_VDS_PREFIX").filter(|value| !value.is_empty()) {
            Some(prefixes) => {
                Self::resolve_virtual_source_with_env_prefix(vds_path, relative, &prefixes)?
            }
            None => Self::resolve_virtual_source_with_access_prefix(vds_path, relative, access)?,
        };
        if let Some(path) = &prefixed {
            if path.exists() {
                return Ok(path.to_path_buf());
            }
        }
        if let Some(base) = vds_path.and_then(Path::parent) {
            let candidate = base.join(relative);
            if candidate.exists() {
                return Ok(candidate);
            }
            if relative.exists() {
                return Ok(relative.to_path_buf());
            }
            // After trying the caller's path, libhdf5 also searches beside the
            // resolved virtual file if it was opened through a symlink.
            if let Some(resolved) = vds_path.and_then(|path| path.canonicalize().ok()) {
                if let Some(parent) = resolved.parent() {
                    let candidate = parent.join(relative);
                    if candidate.exists() {
                        return Ok(candidate);
                    }
                }
            }
            let fallback = if source_path.is_absolute() {
                source_path.to_path_buf()
            } else {
                candidate
            };
            return Ok(prefixed.unwrap_or(fallback));
        }
        if let Some(path) = prefixed {
            return Ok(path);
        }
        if source_path.is_absolute() {
            return Ok(source_path.to_path_buf());
        }
        Err(Error::Unsupported(
            "relative virtual dataset source has no base file path".into(),
        ))
    }

    fn resolve_virtual_source_with_access_prefix(
        vds_path: Option<&Path>,
        source_path: &Path,
        access: &DatasetAccess,
    ) -> Result<Option<PathBuf>> {
        let Some(raw_prefix) = access.virtual_prefix() else {
            return Ok(None);
        };
        if raw_prefix.as_os_str().is_empty() || raw_prefix == Path::new(".") {
            return Ok(None);
        }

        let prefix = Self::expand_virtual_prefix_origin_path(vds_path, raw_prefix)?;
        Ok(Some(prefix.join(source_path)))
    }

    fn resolve_virtual_source_with_env_prefix(
        vds_path: Option<&Path>,
        source_path: &Path,
        prefixes: &OsStr,
    ) -> Result<Option<PathBuf>> {
        for raw_prefix in std::env::split_paths(prefixes) {
            if raw_prefix.as_os_str().is_empty() {
                continue;
            }
            let prefix = Self::expand_virtual_prefix_origin_path(vds_path, &raw_prefix)?;
            let candidate = prefix.join(source_path);
            if candidate.exists() {
                return Ok(Some(candidate));
            }
        }

        Ok(None)
    }

    fn expand_virtual_prefix_origin_path(
        vds_path: Option<&Path>,
        prefix: &Path,
    ) -> Result<PathBuf> {
        if let Some(prefix_str) = prefix.to_str() {
            if prefix_str.starts_with("${ORIGIN}") {
                return Self::expand_virtual_prefix_origin_str(vds_path, prefix_str);
            }
        }
        Ok(prefix.to_path_buf())
    }

    fn expand_virtual_prefix_origin_str(vds_path: Option<&Path>, prefix: &str) -> Result<PathBuf> {
        const ORIGIN: &str = "${ORIGIN}";

        if let Some(rest) = prefix.strip_prefix(ORIGIN) {
            let origin_dir = vds_path
                .and_then(Path::parent)
                .map(Path::to_path_buf)
                .ok_or_else(|| {
                    Error::Unsupported("VDS ${ORIGIN} prefix has no base file path".into())
                })?;

            let trimmed = rest.strip_prefix(['/', '\\']).unwrap_or(rest);
            if trimmed.is_empty() {
                return Ok(origin_dir);
            }
            return Ok(origin_dir.join(trimmed));
        }

        Ok(PathBuf::from(prefix))
    }
}
