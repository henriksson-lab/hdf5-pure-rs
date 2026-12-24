use std::path::{Path, PathBuf};

/// View policy for virtual datasets with unlimited dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdsView {
    LastAvailable,
    FirstMissing,
}

/// Policy for virtual dataset mappings whose source files are absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdsMissingSourcePolicy {
    Error,
    Fill,
}

/// Dataset access properties used by high-level reads.
///
/// This currently models the VDS access properties that affect pure-Rust
/// dataset reads: virtual view policy and explicit virtual source prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetAccess {
    pub(super) virtual_view: VdsView,
    pub(super) virtual_prefix: Option<PathBuf>,
    pub(super) virtual_missing_source_policy: VdsMissingSourcePolicy,
    virtual_printf_gap: u64,
    append_flush: bool,
    efile_prefix: Option<PathBuf>,
    io_threads: bool,
}

impl Default for DatasetAccess {
    fn default() -> Self {
        Self {
            virtual_view: VdsView::LastAvailable,
            virtual_prefix: None,
            virtual_missing_source_policy: VdsMissingSourcePolicy::Error,
            virtual_printf_gap: 0,
            append_flush: false,
            efile_prefix: None,
            io_threads: true,
        }
    }
}

impl DatasetAccess {
    /// Create default dataset access properties.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the VDS view policy.
    pub fn with_virtual_view(mut self, view: VdsView) -> Self {
        self.virtual_view = view;
        self
    }

    /// Set the VDS view policy in place.
    pub fn set_virtual_view(&mut self, view: VdsView) {
        self.virtual_view = view;
    }

    /// Set an explicit VDS source-file prefix.
    ///
    /// `${ORIGIN}` is expanded to the virtual dataset file's containing
    /// directory, matching HDF5's virtual-prefix convention.
    pub fn with_virtual_prefix<P: Into<PathBuf>>(mut self, prefix: P) -> Self {
        self.virtual_prefix = Some(prefix.into());
        self
    }

    /// Set an explicit VDS source-file prefix in place.
    pub fn set_virtual_prefix<P: Into<PathBuf>>(&mut self, prefix: Option<P>) {
        self.virtual_prefix = prefix.map(Into::into);
    }

    /// Set the behavior for absent VDS source files.
    pub fn with_virtual_missing_source_policy(mut self, policy: VdsMissingSourcePolicy) -> Self {
        self.virtual_missing_source_policy = policy;
        self
    }

    /// How many missing printf-named source files in a row an unlimited
    /// VDS looks past when finding its extent (`H5Pset_virtual_printf_gap`;
    /// default 0: stop at the first missing one).
    pub fn with_virtual_printf_gap(mut self, gap: u64) -> Self {
        self.virtual_printf_gap = gap;
        self
    }

    /// See [`with_virtual_printf_gap`](Self::with_virtual_printf_gap).
    pub fn set_virtual_printf_gap(&mut self, gap: u64) {
        self.virtual_printf_gap = gap;
    }

    pub fn virtual_printf_gap(&self) -> u64 {
        self.virtual_printf_gap
    }

    pub fn virtual_view(&self) -> VdsView {
        self.virtual_view
    }

    pub fn virtual_prefix(&self) -> Option<&Path> {
        self.virtual_prefix.as_deref()
    }

    pub fn virtual_missing_source_policy(&self) -> VdsMissingSourcePolicy {
        self.virtual_missing_source_policy
    }

    /// Whether append-flush callback state is installed.
    pub fn append_flush(&self) -> bool {
        self.append_flush
    }

    /// Set append-flush callback presence.
    pub fn set_append_flush(&mut self, installed: bool) {
        self.append_flush = installed;
    }

    /// External raw-storage file prefix.
    pub fn efile_prefix(&self) -> Option<&Path> {
        self.efile_prefix.as_deref()
    }

    /// Set external raw-storage file prefix.
    pub fn set_efile_prefix<P: Into<PathBuf>>(&mut self, prefix: Option<P>) {
        self.efile_prefix = prefix.map(Into::into);
    }

    /// Whether reads may use internal multithreading (`H5Pget_io_threads`).
    /// Defaults to `true`; threads are only used once
    /// `engine::threading::H5TSset_internal_threads` has created a pool.
    pub fn io_threads(&self) -> bool {
        self.io_threads
    }

    /// Allow or forbid internal multithreading for reads made with these
    /// properties (`H5Pset_io_threads`).
    pub fn set_io_threads(&mut self, enabled: bool) {
        self.io_threads = enabled;
    }
}
