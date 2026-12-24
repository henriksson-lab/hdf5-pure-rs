/// Object-copy properties.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ObjectCopy {
    copy_object: u32,
    mcdt_search_cb: bool,
}

impl ObjectCopy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Object-copy option flags.
    pub fn copy_object(&self) -> u32 {
        self.copy_object
    }

    /// `H5O_COPY_ALL` (H5Opublic.h): every known object-copy flag.
    pub const COPY_ALL: u32 = 0x007F;

    /// Set object-copy option flags.
    ///
    /// Mirrors `H5Pset_copy_object` (H5Pocpypl.c): unknown flag bits are
    /// rejected and leave the flags unchanged. Returns whether they were
    /// stored.
    pub fn set_copy_object(&mut self, flags: u32) -> bool {
        if flags & !Self::COPY_ALL != 0 {
            return false;
        }
        self.copy_object = flags;
        true
    }

    /// Committed-datatype search callback.
    pub fn mcdt_search_cb(&self) -> Option<()> {
        self.mcdt_search_cb.then_some(())
    }

    /// Set committed-datatype search callback presence.
    pub fn set_mcdt_search_cb(&mut self, installed: bool) {
        self.mcdt_search_cb = installed;
    }
}
