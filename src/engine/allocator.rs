/// Simple bump allocator for file space.
/// Allocates space sequentially from the end of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileAllocator {
    /// Current end-of-file position.
    next_offset: u64,
}

impl FileAllocator {
    /// Create a new allocator starting at the given offset.
    pub fn new(start_offset: u64) -> Self {
        Self {
            next_offset: start_offset,
        }
    }

    /// Allocate `size` bytes, optionally aligned to `align` bytes.
    /// Returns the starting offset of the allocated block.
    pub fn allocate(&mut self, size: u64, align: u64) -> u64 {
        if align > 1 {
            let remainder = self.next_offset % align;
            if remainder != 0 {
                self.next_offset += align - remainder;
            }
        }

        let offset = self.next_offset;
        self.next_offset += size;
        offset
    }

    /// Like `allocate`, but fail instead of wrapping when the aligned end of
    /// the block would overflow the address space (a wrapped offset would
    /// place later objects on top of earlier ones).
    pub fn try_allocate(&mut self, size: u64, align: u64) -> crate::Result<u64> {
        let overflow = || {
            crate::Error::InvalidFormat("file space allocation overflows the address space".into())
        };
        let offset = if align > 1 {
            self.next_offset
                .checked_next_multiple_of(align)
                .ok_or_else(overflow)?
        } else {
            self.next_offset
        };
        self.next_offset = offset.checked_add(size).ok_or_else(overflow)?;
        Ok(offset)
    }

    /// Get the current end-of-file position.
    pub fn eof(&self) -> u64 {
        self.next_offset
    }
}
