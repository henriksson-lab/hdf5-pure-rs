use std::fs;
use std::path::{Path, PathBuf};

use crate::engine::writer::{AttrSpec, HdfFileWriter, SharedMessageIndexConfig};
use crate::error::{Error, Result};
use crate::hl::dataset_builder::DatasetBuilder;
use crate::hl::file_lock::{register_open, LockPolicy, OpenFileGuard, OpenRequest};
use crate::hl::plist::file_access::{FileAccess, LibverBound};
use crate::hl::plist::file_create::FileSpaceStrategy;
use crate::hl::types::{values_as_bytes_checked, H5Type};

/// A writable HDF5 file under construction.
///
/// Use the builder methods to create groups, datasets, and attributes,
/// then call `flush()` or `close()` to finalize and write to disk.
///
/// Dropping a `WritableFile` without calling `close()` finalizes it on a
/// best-effort basis (errors are ignored), the way libhdf5 flushes files
/// still open at library shutdown. Call `close()` to observe errors.
pub struct WritableFile {
    writer: HdfFileWriter<fs::File>,
    path: PathBuf,
    #[allow(dead_code)]
    current_group: String,
    access: FileAccess,
    /// Set once `close()` has finalized the file, so `Drop` does not
    /// finalize it a second time.
    closed: bool,
    /// Registration in the process-wide open-file table (holds the
    /// exclusive file lock while the file is being written).
    #[allow(dead_code)]
    open_guard: OpenFileGuard,
}

impl Drop for WritableFile {
    fn drop(&mut self) {
        // A panic while already unwinding would abort the process, so a file
        // dropped during a panic is left as is.
        if !self.closed && !std::thread::panicking() {
            let _ = self.writer.finalize();
        }
    }
}

fn encode_file_space_strategy(strategy: FileSpaceStrategy) -> u8 {
    match strategy {
        FileSpaceStrategy::FreeSpaceManager => 0,
        FileSpaceStrategy::Page => 1,
        FileSpaceStrategy::Aggregate => 2,
        FileSpaceStrategy::None => 3,
    }
}

/// File-creation layout options shared by the `create*` constructors.
struct FileCreateLayout<'a> {
    superblock_version: u8,
    sizeof_addr: u8,
    sizeof_size: u8,
    file_space_strategy: FileSpaceStrategy,
    file_space_persist: bool,
    file_space_threshold: u64,
    file_space_page_size: u64,
    shared_mesg_indexes: &'a [crate::hl::plist::file_create::SharedMessageIndex],
    shared_mesg_phase_change: (u32, u32),
}

/// Superblock version for a new file under library-version bounds,
/// following `H5F__super_init` (H5Fsuper.c): the version is raised to the
/// low bound's minimum and must not exceed the high bound's maximum
/// (`HDF5_superblock_ver_bounds`). libhdf5 derives the version from the
/// bounds and the features used; the pure-Rust writer only emits v2/v3
/// superblocks, so the requested version is lowered to the high bound when
/// that still leaves a writable version.
fn superblock_version_for_bounds(requested: u8, low: LibverBound, high: LibverBound) -> Result<u8> {
    if !FileAccess::valid_libver_bounds(low, high) {
        return Err(Error::InvalidFormat(format!(
            "invalid (low, high) combination of library version bounds: ({low:?}, {high:?})"
        )));
    }
    if !matches!(requested, 2 | 3) {
        // Not a version this writer emits; `set_superblock_version` reports it.
        return Ok(requested);
    }
    let version = requested
        .min(high.superblock_version_bound())
        .max(low.superblock_version_bound());
    if version > high.superblock_version_bound() {
        return Err(Error::Unsupported(format!(
            "superblock version out of bounds for library version bounds ({low:?}, {high:?})"
        )));
    }
    Ok(version)
}

/// Refuse file-space settings whose superblock-extension message the high
/// bound does not allow: the file-space info message needs the 1.10 format
/// (`H5O_fsinfo_ver_bounds`, H5Ofsinfo.c).
fn check_file_space_bounds(high: LibverBound, layout: &FileCreateLayout<'_>) -> Result<()> {
    let non_default = layout.file_space_strategy != FileSpaceStrategy::FreeSpaceManager
        || layout.file_space_persist
        || layout.file_space_threshold != 1
        || layout.file_space_page_size != 4096;
    if non_default && high.as_raw() < LibverBound::V110.as_raw() {
        return Err(Error::Unsupported(format!(
            "non-default file-space settings need the 1.10 file format, \
             above the library version high bound {high:?}"
        )));
    }
    Ok(())
}

impl WritableFile {
    /// Create a new HDF5 file (truncating if it exists).
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::create_with_options(
            path,
            0,
            2,
            8,
            8,
            FileSpaceStrategy::FreeSpaceManager,
            false,
            1,
            4096,
        )
    }

    /// Create a new HDF5 file (truncating if it exists) with an explicit
    /// file-access property list. The FAPL's file-locking setting and
    /// library-version bounds are honoured, like `H5Fcreate` with a FAPL.
    pub fn create_with_access<P: AsRef<Path>>(path: P, access: &FileAccess) -> Result<Self> {
        Self::create_with_options_and_shared_messages(
            path,
            0,
            2,
            8,
            8,
            FileSpaceStrategy::FreeSpaceManager,
            false,
            1,
            4096,
            &[],
            (50, 40),
            access,
        )
    }

    /// Create a new HDF5 file with a userblock prefix.
    pub fn create_with_userblock<P: AsRef<Path>>(path: P, userblock: u64) -> Result<Self> {
        Self::create_with_options(
            path,
            userblock,
            2,
            8,
            8,
            FileSpaceStrategy::FreeSpaceManager,
            false,
            1,
            4096,
        )
    }

    /// Create a new HDF5 file with selected FCPL-backed file layout options.
    #[allow(clippy::too_many_arguments)]
    pub fn create_with_options<P: AsRef<Path>>(
        path: P,
        userblock: u64,
        superblock_version: u8,
        sizeof_addr: u8,
        sizeof_size: u8,
        file_space_strategy: FileSpaceStrategy,
        file_space_persist: bool,
        file_space_threshold: u64,
        file_space_page_size: u64,
    ) -> Result<Self> {
        Self::create_with_options_and_shared_messages(
            path,
            userblock,
            superblock_version,
            sizeof_addr,
            sizeof_size,
            file_space_strategy,
            file_space_persist,
            file_space_threshold,
            file_space_page_size,
            &[],
            (50, 40),
            &FileAccess::default(),
        )
    }

    /// Create a new HDF5 file with selected FCPL-backed file layout options,
    /// including the shared-message table subset supported by this writer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_with_options_and_shared_messages<P: AsRef<Path>>(
        path: P,
        userblock: u64,
        superblock_version: u8,
        sizeof_addr: u8,
        sizeof_size: u8,
        file_space_strategy: FileSpaceStrategy,
        file_space_persist: bool,
        file_space_threshold: u64,
        file_space_page_size: u64,
        shared_mesg_indexes: &[crate::hl::plist::file_create::SharedMessageIndex],
        shared_mesg_phase_change: (u32, u32),
        access: &FileAccess,
    ) -> Result<Self> {
        Self::create_impl(
            path.as_ref(),
            OpenRequest::Truncate,
            access,
            userblock,
            FileCreateLayout {
                superblock_version,
                sizeof_addr,
                sizeof_size,
                file_space_strategy,
                file_space_persist,
                file_space_threshold,
                file_space_page_size,
                shared_mesg_indexes,
                shared_mesg_phase_change,
            },
        )
    }

    /// Validate the layout options and library-version bounds, then create
    /// (or, with `OpenRequest::Exclusive`, atomically create-new) the file
    /// and write its initial structure. Options are checked on an in-memory
    /// writer first so invalid options never truncate an existing file, as
    /// H5Fcreate checks its property lists before opening.
    fn create_impl(
        path: &Path,
        request: OpenRequest,
        access: &FileAccess,
        userblock: u64,
        mut layout: FileCreateLayout<'_>,
    ) -> Result<Self> {
        crate::engine::writer::validate_userblock_size(userblock)?;
        let (low, high) = access.libver_bounds();
        layout.superblock_version =
            superblock_version_for_bounds(layout.superblock_version, low, high)?;
        check_file_space_bounds(high, &layout)?;
        let mut probe =
            HdfFileWriter::new_with_base_addr(std::io::Cursor::new(Vec::new()), userblock);
        Self::configure_writer(&mut probe, &layout)?;

        let (f, open_guard) = Self::open_for_create(path, request, access)?;
        let mut writer = HdfFileWriter::new_with_base_addr(f, userblock);
        Self::configure_writer(&mut writer, &layout)?;
        writer.set_libver_high_bound(high.as_raw());
        writer.begin()?;
        writer.create_root_group()?;

        Ok(Self {
            writer,
            path: path.to_path_buf(),
            current_group: String::from("/"),
            access: access.clone(),
            closed: false,
            open_guard,
        })
    }

    /// Open (without truncating), register and lock the file, and only then
    /// truncate it, so a create refused because the file is open (in this
    /// process, `H5Fint.c` "unable to truncate a file which is already
    /// open", or locked by another process) leaves its contents intact.
    fn open_for_create(
        path: &Path,
        request: OpenRequest,
        access: &FileAccess,
    ) -> Result<(fs::File, OpenFileGuard)> {
        let mut options = fs::OpenOptions::new();
        options.read(true).write(true);
        if request == OpenRequest::Exclusive {
            options.create_new(true);
        } else {
            options.create(true).truncate(false);
        }
        let f = options.open(path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("file already exists: {}", path.display()),
                ))
            } else {
                Error::Io(err)
            }
        })?;
        let guard = register_open(&f, path, request, LockPolicy::resolve(access))?;
        f.set_len(0)?;
        Ok((f, guard))
    }

    /// Apply the file-creation layout options to a writer.
    fn configure_writer<W: std::io::Write + std::io::Seek>(
        writer: &mut HdfFileWriter<W>,
        layout: &FileCreateLayout<'_>,
    ) -> Result<()> {
        writer.set_superblock_version(layout.superblock_version)?;
        writer.set_file_size_widths(layout.sizeof_addr, layout.sizeof_size)?;
        writer.set_file_space_info(
            encode_file_space_strategy(layout.file_space_strategy),
            layout.file_space_persist,
            layout.file_space_threshold,
            layout.file_space_page_size,
        )?;
        let shared_mesg_indexes: Vec<_> = layout
            .shared_mesg_indexes
            .iter()
            .map(|index| SharedMessageIndexConfig {
                message_type_flags: index.message_type_flags,
                minimum_message_size: index.minimum_message_size,
            })
            .collect();
        writer.set_shared_message_info(&shared_mesg_indexes, layout.shared_mesg_phase_change)?;
        Ok(())
    }

    /// Create a new HDF5 file, failing if it already exists.
    pub fn create_excl<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::create_excl_with_userblock(path, 0)
    }

    /// Create a new HDF5 file with a userblock prefix, failing if it already exists.
    pub fn create_excl_with_userblock<P: AsRef<Path>>(path: P, userblock: u64) -> Result<Self> {
        Self::create_excl_with_options(
            path,
            userblock,
            2,
            8,
            8,
            FileSpaceStrategy::FreeSpaceManager,
            false,
            1,
            4096,
        )
    }

    /// Create a new HDF5 file with selected FCPL-backed file layout options,
    /// failing if it already exists.
    #[allow(clippy::too_many_arguments)]
    pub fn create_excl_with_options<P: AsRef<Path>>(
        path: P,
        userblock: u64,
        superblock_version: u8,
        sizeof_addr: u8,
        sizeof_size: u8,
        file_space_strategy: FileSpaceStrategy,
        file_space_persist: bool,
        file_space_threshold: u64,
        file_space_page_size: u64,
    ) -> Result<Self> {
        Self::create_excl_with_options_and_shared_messages(
            path,
            userblock,
            superblock_version,
            sizeof_addr,
            sizeof_size,
            file_space_strategy,
            file_space_persist,
            file_space_threshold,
            file_space_page_size,
            &[],
            (50, 40),
            &FileAccess::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_excl_with_options_and_shared_messages<P: AsRef<Path>>(
        path: P,
        userblock: u64,
        superblock_version: u8,
        sizeof_addr: u8,
        sizeof_size: u8,
        file_space_strategy: FileSpaceStrategy,
        file_space_persist: bool,
        file_space_threshold: u64,
        file_space_page_size: u64,
        shared_mesg_indexes: &[crate::hl::plist::file_create::SharedMessageIndex],
        shared_mesg_phase_change: (u32, u32),
        access: &FileAccess,
    ) -> Result<Self> {
        Self::create_impl(
            path.as_ref(),
            OpenRequest::Exclusive,
            access,
            userblock,
            FileCreateLayout {
                superblock_version,
                sizeof_addr,
                sizeof_size,
                file_space_strategy,
                file_space_persist,
                file_space_threshold,
                file_space_page_size,
                shared_mesg_indexes,
                shared_mesg_phase_change,
            },
        )
    }

    /// Create a subgroup in the root group.
    pub fn create_group(&mut self, name: &str) -> Result<WritableGroup<'_>> {
        self.writer.create_group("/", name)?;
        let mut full_path = String::with_capacity(name.len() + 1);
        full_path.push('/');
        full_path.push_str(name);
        Ok(WritableGroup {
            writer: &mut self.writer,
            path: full_path,
        })
    }

    /// Get a builder for creating a dataset in the root group.
    pub fn new_dataset_builder(&mut self, name: &str) -> DatasetBuilder<'_> {
        DatasetBuilder::new(&mut self.writer, "/", name)
    }

    /// Add an attribute to the root group.
    pub fn add_attr<T: H5Type>(&mut self, name: &str, value: T) -> Result<()> {
        let dtype = crate::hl::dataset_builder::dtype_for_type::<T>()?;
        let data = values_as_bytes_checked(std::slice::from_ref(&value))?;
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &[],
            dtype,
            data: data.as_ref(),
        })
    }

    /// Add a one-dimensional array attribute to the root group.
    pub fn add_attr_array<T: H5Type>(&mut self, name: &str, values: &[T]) -> Result<()> {
        let dtype = crate::hl::dataset_builder::dtype_for_type::<T>()?;
        let byte_len = values
            .len()
            .checked_mul(T::type_size())
            .ok_or_else(|| Error::InvalidFormat("attribute byte size overflow".into()))?;
        let data = values_as_bytes_checked(values)?;
        debug_assert_eq!(data.len(), byte_len);
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &shape,
            dtype,
            data: data.as_ref(),
        })
    }

    /// Add a fixed-length ASCII string attribute to the root group.
    pub fn add_fixed_ascii_attr(&mut self, name: &str, value: &str, len: usize) -> Result<()> {
        let (dtype, data) = fixed_string_attr(&[value], len, false)?;
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &[],
            dtype,
            data: &data,
        })
    }

    /// Add a fixed-length UTF-8 string attribute to the root group.
    pub fn add_fixed_utf8_attr(&mut self, name: &str, value: &str, len: usize) -> Result<()> {
        let (dtype, data) = fixed_string_attr(&[value], len, true)?;
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &[],
            dtype,
            data: &data,
        })
    }

    /// Add a one-dimensional fixed-length ASCII string array attribute to the root group.
    pub fn add_fixed_ascii_attr_array(
        &mut self,
        name: &str,
        values: &[&str],
        len: usize,
    ) -> Result<()> {
        let (dtype, data) = fixed_string_attr(values, len, false)?;
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &shape,
            dtype,
            data: &data,
        })
    }

    /// Add a one-dimensional fixed-length UTF-8 string array attribute to the root group.
    pub fn add_fixed_utf8_attr_array(
        &mut self,
        name: &str,
        values: &[&str],
        len: usize,
    ) -> Result<()> {
        let (dtype, data) = fixed_string_attr(values, len, true)?;
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &shape,
            dtype,
            data: &data,
        })
    }

    /// Add a string attribute stored as a one-dimensional array of
    /// single-byte, null-terminated ASCII strings (`H5T_C_S1`, size 1,
    /// `H5T_STR_NULLTERM`), one element per byte, with no terminator stored.
    /// This is how Imaris and other HDF5 1.6-era writers store text
    /// attributes. The value must be non-empty ASCII.
    pub fn add_char_array_attr(&mut self, name: &str, value: &str) -> Result<()> {
        let (dtype, data, shape) = char_array_attr(value)?;
        self.writer.add_root_attr(&AttrSpec {
            name,
            shape: &shape,
            dtype,
            data: &data,
        })
    }

    /// A handle on a group created earlier (by absolute path, such as
    /// `/a/b`), for adding attributes, datasets or subgroups to it later.
    pub fn group(&mut self, path: &str) -> Result<WritableGroup<'_>> {
        if !self.writer.has_group(path) {
            return Err(Error::InvalidFormat(format!(
                "no group was created at {path:?}"
            )));
        }
        let trimmed = path.trim_matches('/');
        Ok(WritableGroup {
            writer: &mut self.writer,
            path: if trimmed.is_empty() {
                String::from("/")
            } else {
                format!("/{trimmed}")
            },
        })
    }

    /// Create every missing group along an absolute path (like `mkdir -p`)
    /// and return a handle on the last one.
    pub fn create_groups(&mut self, path: &str) -> Result<WritableGroup<'_>> {
        let mut current = String::from("/");
        for part in path.split('/').filter(|part| !part.is_empty()) {
            let next = if current == "/" {
                format!("/{part}")
            } else {
                format!("{current}/{part}")
            };
            if !self.writer.has_group(&next) {
                self.writer.create_group(&current, part)?;
            }
            current = next;
        }
        self.group(&current)
    }

    /// Mutable access to the low-level writer, for the streamed chunk API
    /// ([`crate::hl::chunk_stream::ChunkedDatasetStream`]).
    pub(crate) fn engine(&mut self) -> &mut HdfFileWriter<fs::File> {
        &mut self.writer
    }

    /// Create a soft link in the root group.
    pub fn link_soft(&mut self, name: &str, target_path: &str) -> Result<()> {
        self.writer.create_soft_link("/", name, target_path)
    }

    /// Create a hard-link alias in the root group.
    pub fn link_hard(&mut self, name: &str, target_path: &str) -> Result<()> {
        self.writer.create_hard_link("/", name, target_path)
    }

    /// Create an external link in the root group.
    pub fn link_external(&mut self, name: &str, filename: &str, obj_path: &str) -> Result<()> {
        self.writer
            .create_external_link("/", name, filename, obj_path)
    }

    /// Finalize and close the file. Returns a read-only File handle.
    pub fn close(mut self) -> Result<crate::hl::file::File> {
        self.writer.finalize()?;
        self.closed = true;
        let path = std::mem::take(&mut self.path);
        let access = self.access.clone();
        // Release the writer's descriptor and exclusive lock before reopening.
        drop(self);
        crate::hl::file::File::open_with_access(
            &path,
            crate::hl::file::FileIntent::ReadOnly,
            access,
        )
    }

    /// Finalize the file (writes superblock and all metadata).
    pub fn flush(&mut self) -> Result<()> {
        self.writer.finalize()
    }
}

/// A writable group within a WritableFile.
pub struct WritableGroup<'a> {
    writer: &'a mut HdfFileWriter<fs::File>,
    path: String,
}

impl<'a> WritableGroup<'a> {
    /// Create a subgroup.
    pub fn create_group(&mut self, name: &str) -> Result<WritableGroup<'_>> {
        self.writer.create_group(&self.path, name)?;
        let mut full_path = String::with_capacity(self.path.len() + name.len() + 1);
        full_path.push_str(&self.path);
        full_path.push('/');
        full_path.push_str(name);
        Ok(WritableGroup {
            writer: self.writer,
            path: full_path,
        })
    }

    /// Get a builder for creating a dataset in this group.
    pub fn new_dataset_builder(&mut self, name: &str) -> DatasetBuilder<'_> {
        DatasetBuilder::new(self.writer, &self.path, name)
    }

    /// Add an attribute to this group.
    pub fn add_attr<T: H5Type>(&mut self, name: &str, value: T) -> Result<()> {
        let dtype = crate::hl::dataset_builder::dtype_for_type::<T>()?;
        let data = values_as_bytes_checked(std::slice::from_ref(&value))?;
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &[],
                dtype,
                data: data.as_ref(),
            },
        )
    }

    /// Add a one-dimensional array attribute to this group.
    pub fn add_attr_array<T: H5Type>(&mut self, name: &str, values: &[T]) -> Result<()> {
        let dtype = crate::hl::dataset_builder::dtype_for_type::<T>()?;
        let byte_len = values
            .len()
            .checked_mul(T::type_size())
            .ok_or_else(|| Error::InvalidFormat("attribute byte size overflow".into()))?;
        let data = values_as_bytes_checked(values)?;
        debug_assert_eq!(data.len(), byte_len);
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &shape,
                dtype,
                data: data.as_ref(),
            },
        )
    }

    /// Add a fixed-length ASCII string attribute to this group.
    pub fn add_fixed_ascii_attr(&mut self, name: &str, value: &str, len: usize) -> Result<()> {
        let (dtype, data) = fixed_string_attr(&[value], len, false)?;
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &[],
                dtype,
                data: &data,
            },
        )
    }

    /// Add a fixed-length UTF-8 string attribute to this group.
    pub fn add_fixed_utf8_attr(&mut self, name: &str, value: &str, len: usize) -> Result<()> {
        let (dtype, data) = fixed_string_attr(&[value], len, true)?;
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &[],
                dtype,
                data: &data,
            },
        )
    }

    /// Add a one-dimensional fixed-length ASCII string array attribute to this group.
    pub fn add_fixed_ascii_attr_array(
        &mut self,
        name: &str,
        values: &[&str],
        len: usize,
    ) -> Result<()> {
        let (dtype, data) = fixed_string_attr(values, len, false)?;
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &shape,
                dtype,
                data: &data,
            },
        )
    }

    /// Add a one-dimensional fixed-length UTF-8 string array attribute to this group.
    pub fn add_fixed_utf8_attr_array(
        &mut self,
        name: &str,
        values: &[&str],
        len: usize,
    ) -> Result<()> {
        let (dtype, data) = fixed_string_attr(values, len, true)?;
        let shape = [usize_to_u64(values.len(), "attribute element count")?];
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &shape,
                dtype,
                data: &data,
            },
        )
    }

    /// Add a string attribute stored as a character array; see
    /// [`WritableFile::add_char_array_attr`].
    pub fn add_char_array_attr(&mut self, name: &str, value: &str) -> Result<()> {
        let (dtype, data, shape) = char_array_attr(value)?;
        self.writer.add_group_attr(
            &self.path,
            &AttrSpec {
                name,
                shape: &shape,
                dtype,
                data: &data,
            },
        )
    }

    /// This group's absolute path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Create a soft link in this group.
    pub fn link_soft(&mut self, name: &str, target_path: &str) -> Result<()> {
        self.writer.create_soft_link(&self.path, name, target_path)
    }

    /// Create a hard-link alias in this group.
    pub fn link_hard(&mut self, name: &str, target_path: &str) -> Result<()> {
        self.writer.create_hard_link(&self.path, name, target_path)
    }

    /// Create an external link in this group.
    pub fn link_external(&mut self, name: &str, filename: &str, obj_path: &str) -> Result<()> {
        self.writer
            .create_external_link(&self.path, name, filename, obj_path)
    }
}

fn fixed_string_attr(
    values: &[&str],
    len: usize,
    utf8: bool,
) -> Result<(crate::engine::writer::DtypeSpec, Vec<u8>)> {
    let len_u32 = usize_to_u32(len, "fixed string length")?;
    let dtype = if utf8 {
        crate::engine::writer::DtypeSpec::FixedUtf8String {
            len: len_u32,
            padding: 1,
        }
    } else {
        crate::engine::writer::DtypeSpec::FixedAsciiString {
            len: len_u32,
            padding: 1,
        }
    };
    // A fixed-length string type needs a nonzero size (H5Tset_size
    // rejects 0).
    if len == 0 {
        return Err(Error::InvalidFormat(
            "fixed string length must be nonzero".into(),
        ));
    }
    let data_len = values.len().checked_mul(len).ok_or_else(|| {
        Error::InvalidFormat("fixed string attribute payload size overflow".into())
    })?;
    for value in values {
        let bytes = value.as_bytes();
        if bytes.len() > len {
            return Err(Error::InvalidFormat(format!(
                "fixed string attribute has {} bytes, maximum is {len}",
                bytes.len()
            )));
        }
    }
    let mut data = vec![0; data_len];
    for (slot, value) in data.chunks_exact_mut(len).zip(values.iter()) {
        let bytes = value.as_bytes();
        slot[..bytes.len()].copy_from_slice(bytes);
    }
    Ok((dtype, data))
}

/// `(datatype, payload, shape)` of a character-array string attribute.
fn char_array_attr(value: &str) -> Result<(crate::engine::writer::DtypeSpec, Vec<u8>, [u64; 1])> {
    if value.is_empty() {
        return Err(Error::InvalidFormat(
            "a character-array attribute cannot be empty".into(),
        ));
    }
    if !value.is_ascii() {
        return Err(Error::InvalidFormat(
            "a character-array attribute must be ASCII".into(),
        ));
    }
    let dtype = crate::engine::writer::DtypeSpec::FixedAsciiString {
        len: 1,
        padding: 0, // H5T_STR_NULLTERM
    };
    let shape = [usize_to_u64(value.len(), "attribute element count")?];
    Ok((dtype, value.as_bytes().to_vec(), shape))
}

fn usize_to_u64(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u64")))
}

fn usize_to_u32(value: usize, context: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidFormat(format!("{context} exceeds u32")))
}
