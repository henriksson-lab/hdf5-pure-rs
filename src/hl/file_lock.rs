//! Process-wide open-file table and advisory file locking.
//!
//! Mirrors two pieces of libhdf5's `H5F_open` (H5Fint.c):
//!
//! * the shared-file list (`H5F__sfile_search`): a file that is already open
//!   in this process is shared rather than reopened, and requests that are
//!   incompatible with the existing open (truncate, exclusive create, or
//!   adding write access to a read-only open) are refused;
//! * the sec2 driver lock (`H5FD__sec2_lock`, H5FDsec2.c): the first open of
//!   a file places a non-blocking `flock` on it, shared for read-only opens
//!   and exclusive for read-write/create, and the open fails when another
//!   process holds a conflicting lock.
//!
//! Whether locks are used follows `H5F__check_if_using_file_locks`: the
//! `HDF5_USE_FILE_LOCKING` environment variable overrides the FAPL setting.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::LazyLock;

use parking_lot::Mutex;

use crate::error::{Error, Result};
use crate::hl::plist::file_access::FileAccess;

/// Name of the environment variable libhdf5 reads (`HDF5_USE_FILE_LOCKING`).
pub const FILE_LOCKING_ENV_VAR: &str = "HDF5_USE_FILE_LOCKING";

/// How a file is being opened, in `H5F_ACC_*` terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenRequest {
    /// `H5F_ACC_RDONLY`.
    ReadOnly,
    /// `H5F_ACC_RDWR` on an existing file.
    ReadWrite,
    /// `H5F_ACC_TRUNC` creation.
    Truncate,
    /// `H5F_ACC_EXCL` creation.
    Exclusive,
}

impl OpenRequest {
    fn writes(self) -> bool {
        !matches!(self, OpenRequest::ReadOnly)
    }
}

/// Effective file-locking policy for one open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LockPolicy {
    pub use_locking: bool,
    pub ignore_disabled_locks: bool,
}

impl LockPolicy {
    /// Resolve the policy from the environment variable and the FAPL, the
    /// way `H5F__check_if_using_file_locks` does.
    pub(crate) fn resolve(fapl: &FileAccess) -> Self {
        let env = std::env::var(FILE_LOCKING_ENV_VAR).ok();
        Self::resolve_with_env(fapl.file_locking(), env.as_deref())
    }

    pub(crate) fn resolve_with_env(fapl_setting: (bool, bool), env: Option<&str>) -> Self {
        let (env_use, env_ignore) = parse_file_lock_env(env);
        Self {
            use_locking: env_use.unwrap_or(fapl_setting.0),
            ignore_disabled_locks: env_ignore.unwrap_or(fapl_setting.1),
        }
    }
}

/// Parse an `HDF5_USE_FILE_LOCKING` value as `H5F__parse_file_lock_env_var`
/// does. `None` in either slot means "not overridden, use the FAPL".
pub(crate) fn parse_file_lock_env(value: Option<&str>) -> (Option<bool>, Option<bool>) {
    match value {
        Some("FALSE") | Some("0") => (Some(false), None),
        Some("BEST_EFFORT") => (Some(true), Some(true)),
        Some("TRUE") | Some("1") => (Some(true), Some(false)),
        _ => (None, None),
    }
}

#[cfg(unix)]
type FileKey = (u64, u64);
#[cfg(not(unix))]
type FileKey = std::path::PathBuf;

#[cfg(unix)]
fn file_key(file: &fs::File, _path: &Path) -> Result<FileKey> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata()?;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(not(unix))]
fn file_key(_file: &fs::File, path: &Path) -> Result<FileKey> {
    Ok(path.canonicalize()?)
}

struct OpenEntry {
    nrefs: usize,
    read_write: bool,
    policy: LockPolicy,
    /// Duplicate of the descriptor that holds the `flock`, so the lock lives
    /// as long as any handle of this file is open (libhdf5 keeps one
    /// `H5FD_t` per shared file).
    lock_holder: Option<fs::File>,
}

static OPEN_FILES: LazyLock<Mutex<HashMap<FileKey, OpenEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Registration of one open of a file in the process-wide open-file table.
/// Dropping it releases the registration and, on the last one, the lock.
#[derive(Debug)]
pub(crate) struct OpenFileGuard {
    key: Option<FileKey>,
}

impl OpenFileGuard {
    /// Release this registration now (idempotent).
    pub(crate) fn release(&mut self) {
        let Some(key) = self.key.take() else {
            return;
        };
        let mut table = OPEN_FILES.lock();
        let Some(entry) = table.get_mut(&key) else {
            return;
        };
        entry.nrefs = entry.nrefs.saturating_sub(1);
        if entry.nrefs == 0 {
            if let Some(entry) = table.remove(&key) {
                if let Some(holder) = entry.lock_holder {
                    // Explicitly unlock: other descriptors of the same open
                    // file description (e.g. a reader kept alive by an object
                    // after a strong close) must not keep the lock.
                    let _ = holder.unlock();
                }
            }
        }
    }
}

impl Drop for OpenFileGuard {
    fn drop(&mut self) {
        self.release();
    }
}

fn busy(path: &Path, message: &str) -> Error {
    Error::Io(io::Error::new(
        io::ErrorKind::ResourceBusy,
        format!("{message}: {}", path.display()),
    ))
}

/// Check `request` against an already-open file, as the shared-file branch
/// of `H5F_open` does.
fn check_shared_open(
    entry: &OpenEntry,
    request: OpenRequest,
    policy: LockPolicy,
    path: &Path,
) -> Result<()> {
    match request {
        OpenRequest::Truncate => {
            return Err(busy(
                path,
                "unable to truncate a file which is already open",
            ))
        }
        OpenRequest::Exclusive => {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("file exists: {}", path.display()),
            )))
        }
        OpenRequest::ReadWrite if !entry.read_write => {
            return Err(busy(path, "file is already open for read-only"))
        }
        _ => {}
    }
    if entry.policy.use_locking != policy.use_locking {
        return Err(busy(path, "file locking flag values don't match"));
    }
    if entry.policy.use_locking
        && entry.policy.ignore_disabled_locks != policy.ignore_disabled_locks
    {
        return Err(busy(
            path,
            "file locking 'ignore disabled locks' flag values don't match",
        ));
    }
    Ok(())
}

/// Place the sec2 advisory lock on `file` (`H5FD__sec2_lock`).
fn lock_file(file: &fs::File, exclusive: bool, policy: LockPolicy, path: &Path) -> Result<()> {
    let result = if exclusive {
        file.try_lock()
    } else {
        file.try_lock_shared()
    };
    match result {
        Ok(()) => Ok(()),
        Err(fs::TryLockError::Error(err))
            if policy.ignore_disabled_locks && lock_unsupported(&err) =>
        {
            Ok(())
        }
        Err(fs::TryLockError::WouldBlock) => Err(Error::Io(io::Error::new(
            io::ErrorKind::WouldBlock,
            format!(
                "unable to lock the file {}: it is locked by another open \
                 (set {FILE_LOCKING_ENV_VAR}=FALSE or FileAccess::set_file_locking \
                 to disable file locking)",
                path.display()
            ),
        ))),
        Err(fs::TryLockError::Error(err)) => Err(Error::Io(io::Error::new(
            err.kind(),
            format!("unable to lock the file {}: {err}", path.display()),
        ))),
    }
}

/// Whether a lock error means the file system has locking disabled (ENOSYS).
fn lock_unsupported(err: &io::Error) -> bool {
    #[cfg(unix)]
    if err.raw_os_error() == Some(38) {
        return true;
    }
    err.kind() == io::ErrorKind::Unsupported
}

/// Register an open of `file` (already opened, not yet truncated) in the
/// process-wide table, locking it on the first open.
///
/// Callers creating with truncation must only truncate after this succeeds,
/// so a refused create never destroys the existing contents.
// `FileKey` is `Copy` on Unix but a `PathBuf` elsewhere.
#[allow(clippy::clone_on_copy)]
pub(crate) fn register_open(
    file: &fs::File,
    path: &Path,
    request: OpenRequest,
    policy: LockPolicy,
) -> Result<OpenFileGuard> {
    let key = file_key(file, path)?;
    let mut table = OPEN_FILES.lock();
    if let Some(entry) = table.get_mut(&key) {
        check_shared_open(entry, request, policy, path)?;
        entry.nrefs += 1;
        return Ok(OpenFileGuard { key: Some(key) });
    }
    let lock_holder = if policy.use_locking {
        lock_file(file, request.writes(), policy, path)?;
        Some(file.try_clone()?)
    } else {
        None
    };
    table.insert(
        key.clone(),
        OpenEntry {
            nrefs: 1,
            read_write: request.writes(),
            policy,
            lock_holder,
        },
    );
    Ok(OpenFileGuard { key: Some(key) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing_matches_libhdf5() {
        assert_eq!(parse_file_lock_env(Some("FALSE")), (Some(false), None));
        assert_eq!(parse_file_lock_env(Some("0")), (Some(false), None));
        assert_eq!(
            parse_file_lock_env(Some("BEST_EFFORT")),
            (Some(true), Some(true))
        );
        assert_eq!(parse_file_lock_env(Some("TRUE")), (Some(true), Some(false)));
        assert_eq!(parse_file_lock_env(Some("1")), (Some(true), Some(false)));
        assert_eq!(parse_file_lock_env(Some("false")), (None, None));
        assert_eq!(parse_file_lock_env(None), (None, None));
    }

    #[test]
    fn env_overrides_fapl() {
        let policy = LockPolicy::resolve_with_env((true, false), Some("FALSE"));
        assert!(!policy.use_locking);
        assert!(!policy.ignore_disabled_locks);
        let policy = LockPolicy::resolve_with_env((false, false), Some("BEST_EFFORT"));
        assert!(policy.use_locking && policy.ignore_disabled_locks);
        let policy = LockPolicy::resolve_with_env((false, true), None);
        assert!(!policy.use_locking && policy.ignore_disabled_locks);
    }
}
