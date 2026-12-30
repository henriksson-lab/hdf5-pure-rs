use std::collections::HashMap;
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Error, Result};
use crate::format::superblock::Superblock;
use crate::hl::dataset::Dataset;
use crate::hl::file::{FileInner, FileIntent};
use crate::hl::group::Group;
use crate::io::reader::HdfReader;

#[path = "mutable_file/attr_mutation.rs"]
mod attr_mutation;
#[path = "mutable_file/chunk_btree_v1.rs"]
mod chunk_btree_v1;
#[path = "mutable_file/chunk_btree_v1_insert.rs"]
mod chunk_btree_v1_insert;
#[path = "mutable_file/chunk_btree_v2.rs"]
mod chunk_btree_v2;
#[path = "mutable_file/chunk_btree_v2_insert.rs"]
mod chunk_btree_v2_insert;
#[path = "mutable_file/chunk_extensible_array.rs"]
mod chunk_extensible_array;
#[path = "mutable_file/chunk_extensible_array_edit.rs"]
mod chunk_extensible_array_edit;
#[path = "mutable_file/chunk_fill.rs"]
mod chunk_fill;
#[path = "mutable_file/chunk_fixed_array.rs"]
mod chunk_fixed_array;
#[path = "mutable_file/chunk_implicit.rs"]
mod chunk_implicit;
#[path = "mutable_file/chunk_single.rs"]
mod chunk_single;
#[path = "mutable_file/group_mutation.rs"]
mod group_mutation;
#[path = "mutable_file/journal.rs"]
mod journal;
#[path = "mutable_file/resize.rs"]
mod resize;
#[path = "mutable_file/support.rs"]
mod support;
#[path = "mutable_file/write_chunk.rs"]
mod write_chunk;

/// A mutable HDF5 file opened for read-write access.
///
/// Supports resizing chunked datasets and writing new chunks.
pub struct MutableFile {
    /// Read path (for parsing)
    inner: Arc<Mutex<FileInner<BufReader<fs::File>>>>,
    /// Write path (for modifying)
    write_handle: journal::JournaledFile,
    superblock: Superblock,
    path: PathBuf,
}

impl MutableFile {
    /// Open an existing HDF5 file for read-write access.
    ///
    /// The file is registered and locked like libhdf5's `H5Fopen` with
    /// `H5F_ACC_RDWR`: opening fails when this process already has the file
    /// open read-only, or another process holds a lock on it.
    pub fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_rw_with_access(path, &crate::hl::plist::file_access::FileAccess::default())
    }

    /// Open an existing HDF5 file for read-write access with an explicit
    /// file-access property list (governs file locking).
    pub fn open_rw_with_access<P: AsRef<Path>>(
        path: P,
        access: &crate::hl::plist::file_access::FileAccess,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        // Open for reading
        let read_file = fs::File::open(&path)?;
        let open_guard = crate::hl::file_lock::register_open(
            &read_file,
            &path,
            crate::hl::file_lock::OpenRequest::ReadWrite,
            crate::hl::file_lock::LockPolicy::resolve(access),
        )?;
        let mut reader = HdfReader::new(BufReader::new(read_file));
        reader.set_write_intent(true);
        let superblock = Superblock::read_on_open(&mut reader)?;

        let inner = Arc::new(Mutex::new(FileInner {
            reader,
            superblock: superblock.clone(),
            path: Some(path.clone()),
            origins: crate::hl::file::FileOrigins::for_open_path(&path),
            intent: FileIntent::ReadWrite,
            access_plist: access.clone(),
            dset_no_attrs_hint: false,
            open_objects: HashMap::new(),
            next_object_id: 1,
            open_guard: Some(open_guard),
        }));

        // Open separately for writing
        // Readable too, so a rollback scope can save what it overwrites.
        let write_handle =
            journal::JournaledFile::new(fs::OpenOptions::new().read(true).write(true).open(&path)?);

        Ok(Self {
            inner,
            write_handle,
            superblock,
            path,
        })
    }

    /// Get the root group (read-only access).
    pub fn root_group(&self) -> Result<Group> {
        Group::open(self.inner.clone(), "/", self.superblock.root_addr)
    }

    /// Visit member names in the root group.
    pub fn visit_member_names<F>(&self, visitor: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        self.root_group()?.visit_member_names(visitor)
    }

    /// Open a dataset by path.
    pub fn dataset(&self, path: &str) -> Result<Dataset> {
        let path_str = path.trim_start_matches('/');
        if let Some(last_slash) = path_str.rfind('/') {
            let group_path = &path_str[..last_slash];
            let ds_name = &path_str[last_slash + 1..];
            let root = self.root_group()?;
            let mut current = root;
            for part in group_path.split('/').filter(|s| !s.is_empty()) {
                current = current.open_group(part)?;
            }
            current.open_dataset(ds_name)
        } else {
            self.root_group()?.open_dataset(path_str)
        }
    }

    /// Open a dataset to change it: one in this file. A path through an
    /// external link leads to an object in another file, whose address
    /// means nothing here; libhdf5 would change it in that file, which this
    /// handle cannot write.
    pub(crate) fn local_dataset(&self, path: &str) -> Result<Dataset> {
        let dataset = self.dataset(path)?;
        self.ensure_local(dataset.file_inner(), path)?;
        Ok(dataset)
    }

    /// Open a group to change it: one in this file (see `local_dataset`).
    pub(crate) fn local_group(&self, path: &str) -> Result<Group> {
        let group = self.group(path)?;
        self.ensure_local(group.file_inner(), path)?;
        Ok(group)
    }

    fn ensure_local(
        &self,
        target: &Arc<Mutex<FileInner<BufReader<fs::File>>>>,
        path: &str,
    ) -> Result<()> {
        if Arc::ptr_eq(&self.inner, target) || self.is_same_physical_file(target)? {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "'{path}' leads through an external link to another file, which MutableFile cannot modify"
        )))
    }

    fn is_same_physical_file(
        &self,
        target: &Mutex<FileInner<BufReader<fs::File>>>,
    ) -> Result<bool> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let source = self.write_handle.metadata()?;
            let target = target.lock().reader.get_ref().get_ref().metadata()?;
            Ok((source.dev(), source.ino()) == (target.dev(), target.ino()))
        }
        #[cfg(not(unix))]
        {
            match target.lock().path.clone() {
                Some(target) => Ok(fs::canonicalize(&self.path)? == fs::canonicalize(target)?),
                None => Ok(false),
            }
        }
    }

    /// Open a group by path.
    pub fn group(&self, path: &str) -> Result<Group> {
        let path_str = path.trim_matches('/');
        if path_str.is_empty() {
            return self.root_group();
        }
        let mut current = self.root_group()?;
        for part in path_str.split('/').filter(|s| !s.is_empty()) {
            current = current.open_group(part)?;
        }
        Ok(current)
    }
}
