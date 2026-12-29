use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::io::reader::{HdfReader, UNDEF_ADDR};

/// HDF5 file signature: `\211HDF\r\n\032\n`
pub const HDF5_SIGNATURE: [u8; 8] = [0x89, 0x48, 0x44, 0x46, 0x0D, 0x0A, 0x1A, 0x0A];

/// Hardcoded version numbers used in superblock v0/v1.
const HDF5_FREESPACE_VERSION: u8 = 0;
const HDF5_OBJECTDIR_VERSION: u8 = 0;
const HDF5_SHAREDHEADER_VERSION: u8 = 0;

/// Parsed HDF5 superblock.
#[derive(Debug, Clone)]
pub struct Superblock {
    /// Superblock version (0, 1, 2, or 3).
    pub version: u8,
    /// Size of file addresses in bytes.
    pub sizeof_addr: u8,
    /// Size of file lengths in bytes.
    pub sizeof_size: u8,
    /// File status flags.
    pub status_flags: u8,
    /// Base address of the file (usually 0).
    pub base_addr: u64,
    /// Address of the superblock extension object header (UNDEF if none).
    pub ext_addr: u64,
    /// End-of-file address.
    pub eof_addr: u64,
    /// Root group object header address (v2+) or root symbol table entry header (v0/v1).
    pub root_addr: u64,
    /// Driver information block address (v0/v1 only, UNDEF for v2+).
    pub driver_addr: u64,

    // V0/V1 specific fields
    /// Symbol table leaf node 1/2 rank (K value).
    pub sym_leaf_k: u16,
    /// B-tree symbol table internal node 1/2 rank (K value).
    pub snode_btree_k: u16,
    /// B-tree chunk internal node 1/2 rank (K value, v1 only).
    pub chunk_btree_k: u16,

    // V0/V1: root group symbol table entry
    /// Root group symbol table entry: link name offset in local heap.
    pub root_entry_name_offset: u64,
    /// Root group symbol table entry: object header address.
    pub root_entry_obj_header_addr: u64,
    /// Root group symbol table entry: cache type.
    pub root_entry_cache_type: u32,
    /// Root group symbol table entry: B-tree address (if cache_type == 1).
    pub root_entry_btree_addr: u64,
    /// Root group symbol table entry: name heap address (if cache_type == 1).
    pub root_entry_name_heap_addr: u64,
}

impl Default for Superblock {
    fn default() -> Self {
        Self {
            version: 2,
            sizeof_addr: 8,
            sizeof_size: 8,
            status_flags: 0,
            base_addr: 0,
            ext_addr: UNDEF_ADDR,
            eof_addr: 0,
            root_addr: UNDEF_ADDR,
            driver_addr: UNDEF_ADDR,
            sym_leaf_k: 4,
            snode_btree_k: 16,
            chunk_btree_k: 32,
            root_entry_name_offset: 0,
            root_entry_obj_header_addr: UNDEF_ADDR,
            root_entry_cache_type: 0,
            root_entry_btree_addr: UNDEF_ADDR,
            root_entry_name_heap_addr: UNDEF_ADDR,
        }
    }
}

impl Superblock {
    /// Read and parse the superblock from the beginning of an HDF5 file.
    pub fn read<R: Read + Seek>(reader: &mut HdfReader<R>) -> Result<Self> {
        let superblock = Self::read_fields(reader)?;
        superblock.read_extension(reader)?;
        Ok(superblock)
    }

    /// Read the superblock of a file which is being opened, and refuse the
    /// file if its end is missing, as H5F__super_read does.
    pub(crate) fn read_on_open<R: Read + Seek>(reader: &mut HdfReader<R>) -> Result<Self> {
        let superblock = Self::read_fields(reader)?;
        let extension = superblock.read_extension(reader);
        // One part of a file split by a driver isn't truncated, but unsupported
        if !matches!(extension, Err(Error::Unsupported(_))) {
            // The stored EOF is an absolute offset, so includes the base address
            let physical_len = reader.len_physical()?;
            if physical_len < superblock.eof_addr {
                return Err(Error::InvalidFormat(format!(
                    "truncated file: it has {physical_len} bytes rather than {}",
                    superblock.eof_addr
                )));
            }
        }
        extension?;
        Ok(superblock)
    }

    fn read_fields<R: Read + Seek>(reader: &mut HdfReader<R>) -> Result<Self> {
        reader.set_base_addr(0);
        reader.set_superblock_extension(None);
        reader.set_cache_image(None);
        let superblock_offset = Self::find_signature(reader)?;

        let version = reader.read_u8()?;
        if version > 3 {
            return Err(Error::Unsupported(format!(
                "superblock version {version} not supported"
            )));
        }

        let mut superblock = if version < 2 {
            Self::read_v0_v1(reader, version)
        } else {
            Self::read_v2_v3(reader, version, superblock_offset)
        }?;
        // A superblock found somewhere other than its stored base address
        // (e.g. a userblock prepended after writing, as h5jam does) means
        // all addresses are relative to where it actually is
        // (H5F__super_read). The stored EOF stays relative to the base.
        if superblock.base_addr != superblock_offset {
            superblock.base_addr = superblock_offset;
        }
        reader.set_base_addr(superblock.base_addr);
        if superblock.driver_addr != UNDEF_ADDR {
            Self::check_driver_info(reader, superblock.driver_addr)?;
        }
        // libhdf5 2.x and 1.x share these flag bits for every version.
        const SUPER_WRITE_ACCESS: u8 = 0x01;
        const SUPER_SWMR_WRITE_ACCESS: u8 = 0x04;
        const SUPER_ALL_FLAGS: u8 = 0x07;
        if superblock.status_flags & !SUPER_ALL_FLAGS != 0 {
            return Err(Error::InvalidFormat(format!(
                "bad flag value {:#x} for superblock",
                superblock.status_flags
            )));
        }
        // H5F_open: a v3 file still marked as open for writing (a writer
        // is active or crashed) can't be opened for writing again.
        if reader.write_intent()
            && superblock.version >= 3
            && superblock.status_flags & (SUPER_WRITE_ACCESS | SUPER_SWMR_WRITE_ACCESS) != 0
        {
            return Err(Error::InvalidFormat(
                "file is already open for write (may use h5clear to clear file consistency flags)"
                    .into(),
            ));
        }
        Ok(superblock)
    }

    /// Check and use what the superblock extension says.
    fn read_extension<R: Read + Seek>(&self, reader: &mut HdfReader<R>) -> Result<()> {
        if self.ext_addr != UNDEF_ADDR {
            if self.version < 2 {
                return Err(Error::InvalidFormat(
                    "invalid superblock - extension should not be defined for version < 2".into(),
                ));
            }
            let cache_image =
                Self::check_superblock_extension(reader, self.ext_addr, self.eof_addr)?;
            reader.set_superblock_extension(Some(self.ext_addr));
            if let Some((addr, len)) = cache_image {
                Self::load_cache_image(reader, addr, len, self.eof_addr)?;
            }
        }
        Ok(())
    }

    /// Load the metadata cache image named by the superblock extension's
    /// MDCI message, as H5C__load_cache_image does on the first protect
    /// after H5F__super_read calls H5C_load_cache_image_on_next_protect:
    /// read the block, decode it, and serve its entries ahead of the file.
    ///
    /// On a read-write open libhdf5 also removes the MDCI message and frees
    /// the image block once the entries are in its cache, so that they are
    /// written to their own addresses on close; this crate's writers patch
    /// the file in place and cannot do that, so such opens are refused.
    fn load_cache_image<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        addr: u64,
        len: u64,
        eoa: u64,
    ) -> Result<()> {
        if reader.write_intent() {
            return Err(Error::Unsupported(
                "opening a file with a metadata cache image for writing is not supported; \
                 open it read-only (or replay the image with libhdf5 first)"
                    .into(),
            ));
        }
        // check_superblock_extension has checked the block lies in the file.
        let len = usize::try_from(len)
            .map_err(|_| Error::InvalidFormat("metadata cache image length overflows".into()))?;
        let mut block = vec![0u8; len];
        reader.seek(addr)?;
        reader.read_bytes_into(&mut block)?;
        let image = crate::format::cache_image::decode_cache_image(
            block,
            reader.sizeof_addr(),
            reader.sizeof_size(),
            eoa,
        )
        .map_err(|err| {
            Error::InvalidFormat(format!(
                "can't reconstruct cache contents from image block: {err}"
            ))
        })?;
        reader.set_cache_image(Some(crate::format::cache_image::CacheImageOverlay::new(
            image,
        )));
        Ok(())
    }

    /// Check the driver info block. Family and multi/split files keep
    /// their data in other member files, which this reader cannot open;
    /// refuse them as libhdf5 does without the matching driver
    /// (H5FD_sb_load), instead of serving reads that run off the file.
    fn check_driver_info<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        driver_addr: u64,
    ) -> Result<()> {
        // version(1) reserved(3) info size(4) driver name(8)
        let mut header = [0u8; 16];
        reader.seek(driver_addr)?;
        reader.read_bytes_into(&mut header)?;
        if header[0] != 0 {
            return Err(Error::InvalidFormat(format!(
                "bad driver information block version number {}",
                header[0]
            )));
        }
        Self::check_driver_name(&header[8..16])
    }

    /// Open and check the superblock extension as H5F__super_read does:
    /// its driver info (refusing family/multi files, which keep data in
    /// other member files), shared-message table, B-tree K, file-space info
    /// and metadata cache image messages must decode, and a cache image
    /// must lie inside the file. Returns the address and length of a
    /// defined cache image.
    fn check_superblock_extension<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        ext_addr: u64,
        eof_addr: u64,
    ) -> Result<Option<(u64, u64)>> {
        use crate::format::object_header::{
            validate_message_body, ObjectHeader, MSG_BTREE_K, MSG_DRIVER_INFO, MSG_FILE_SPACE_INFO,
            MSG_MDCI, MSG_SHARED_MSG_TABLE,
        };
        const MSG_FLAG_WAS_UNKNOWN: u8 = 0x20;
        let ext = ObjectHeader::read_at(reader, ext_addr).map_err(|err| {
            Error::InvalidFormat(format!("unable to open file's superblock extension: {err}"))
        })?;
        let (sizeof_addr, sizeof_size) = (reader.sizeof_addr(), reader.sizeof_size());
        let mut cache_image = None;
        for msg in &ext.messages {
            if !matches!(
                msg.msg_type,
                MSG_DRIVER_INFO
                    | MSG_SHARED_MSG_TABLE
                    | MSG_BTREE_K
                    | MSG_FILE_SPACE_INFO
                    | MSG_MDCI
            ) {
                continue;
            }
            // A file-space info message marked "was unknown" is skipped.
            if msg.msg_type == MSG_FILE_SPACE_INFO && msg.flags & MSG_FLAG_WAS_UNKNOWN != 0 {
                continue;
            }
            validate_message_body(msg.msg_type, msg.flags, &msg.data, sizeof_addr, sizeof_size)
                .map_err(|err| {
                    Error::InvalidFormat(format!(
                        "superblock extension message {:#06x}: {err}",
                        msg.msg_type
                    ))
                })?;
            match msg.msg_type {
                MSG_DRIVER_INFO => {
                    let name = msg.data.get(1..9).ok_or_else(|| {
                        Error::InvalidFormat("driver info message is truncated".into())
                    })?;
                    Self::check_driver_name(name)?;
                }
                MSG_MDCI => {
                    let addr_len = usize::from(sizeof_addr);
                    let size_len = usize::from(sizeof_size);
                    let field = |start: usize, len: usize| -> u64 {
                        msg.data[start..start + len]
                            .iter()
                            .rev()
                            .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte))
                    };
                    let addr = field(1, addr_len);
                    let size = field(1 + addr_len, size_len);
                    let undefined = addr_len >= 8 && addr == u64::MAX
                        || addr_len < 8 && addr == (1u64 << (addr_len * 8)) - 1;
                    if !undefined && addr.checked_add(size).is_none_or(|end| end > eof_addr) {
                        return Err(Error::InvalidFormat(format!(
                            "metadata cache image at {addr} ({size} bytes) lies beyond the end of the file"
                        )));
                    }
                    // An undefined address means "no image" (H5C__load_cache_image
                    // skips the load silently).
                    if !undefined {
                        cache_image = Some((addr, size));
                    }
                }
                _ => {}
            }
        }
        Ok(cache_image)
    }

    fn check_driver_name(name: &[u8]) -> Result<()> {
        if name == b"NCSAfami" {
            return Err(Error::Unsupported(
                "file uses the family driver (data is split across member files)".into(),
            ));
        }
        if name == b"NCSAmult" {
            return Err(Error::Unsupported(
                "file uses the multi/split driver (data is split across member files)".into(),
            ));
        }
        Ok(())
    }

    fn find_signature<R: Read + Seek>(reader: &mut HdfReader<R>) -> Result<u64> {
        let mut sig = [0u8; 8];
        // Powers of two from 512 up to the file size (H5FD_locate_signature);
        // userblocks are not limited to 16 MiB.
        let file_len = reader.len_physical()?;
        let candidates = std::iter::once(0u64).chain(
            (9u32..64)
                .map(|shift| 1u64 << shift)
                .take_while(move |&offset| offset < file_len),
        );
        for offset in candidates {
            if reader.seek_physical(offset).is_err() {
                break;
            }
            if reader.read_bytes_into(&mut sig).is_err() {
                break;
            }
            if sig == HDF5_SIGNATURE {
                return Ok(offset);
            }
        }
        Err(Error::InvalidFormat("invalid HDF5 file signature".into()))
    }

    /// Read superblock version 0 or 1.
    fn read_v0_v1<R: Read + Seek>(reader: &mut HdfReader<R>, version: u8) -> Result<Self> {
        // Freespace version (must be 0)
        let freespace_ver = reader.read_u8()?;
        if freespace_ver != HDF5_FREESPACE_VERSION {
            return Err(Error::InvalidFormat(format!(
                "bad free space version: {freespace_ver}"
            )));
        }

        // Root group version (must be 0)
        let rootgrp_ver = reader.read_u8()?;
        if rootgrp_ver != HDF5_OBJECTDIR_VERSION {
            return Err(Error::InvalidFormat(format!(
                "bad object directory version: {rootgrp_ver}"
            )));
        }

        // Reserved; libhdf5 skips it without checking.
        reader.read_u8()?;

        // Shared header version (must be 0)
        let shared_ver = reader.read_u8()?;
        if shared_ver != HDF5_SHAREDHEADER_VERSION {
            return Err(Error::InvalidFormat(format!(
                "bad shared header version: {shared_ver}"
            )));
        }

        // Size of offsets and lengths
        let sizeof_addr = reader.read_u8()?;
        let sizeof_size = reader.read_u8()?;
        Self::validate_sizes(sizeof_addr, sizeof_size)?;

        // Update the reader with the correct sizes
        reader.set_sizeof_addr(sizeof_addr);
        reader.set_sizeof_size(sizeof_size);

        // Reserved; skipped without checking, as in libhdf5.
        reader.read_u8()?;

        // B-tree K values
        let sym_leaf_k = reader.read_u16()?;
        let snode_btree_k = reader.read_u16()?;

        // File consistency flags (4 bytes in v0/v1)
        let status_flags = reader.read_u32()?;
        // Only the low byte is defined (H5F_SUPER_ALL_FLAGS); libhdf5
        // rejects anything else instead of truncating it.
        let status_flags = u8::try_from(status_flags).map_err(|_| {
            Error::InvalidFormat(format!("bad superblock status flags {status_flags:#x}"))
        })?;

        // Indexed storage B-tree internal K (v1 only)
        let chunk_btree_k = if version > 0 {
            let k = reader.read_u16()?;
            if version == 1 {
                // Reserved; skipped without checking, as in libhdf5.
                reader.read_u16()?;
            }
            k
        } else {
            32 // HDF5_BTREE_CHUNK_IK_DEF
        };

        // Addresses
        // Get and verify base address, delay additional verification
        let base_addr = reader.read_addr()?;
        if base_addr == UNDEF_ADDR {
            return Err(Error::InvalidFormat("base address is undefined".into()));
        }
        // Get extension address, delay verification until stored eof is avail
        let ext_addr = reader.read_addr()?; // "free space info" / unused in v0/v1
                                            // Get and verify stored eof
        let eof_addr = reader.read_addr()?;
        Self::verify_stored_eof(eof_addr)?;
        // Get driver address
        let driver_addr = reader.read_addr()?;
        if driver_addr != UNDEF_ADDR && driver_addr >= eof_addr {
            return Err(Error::InvalidFormat(
                "driver info block address exceeds end of file".into(),
            ));
        }
        // Validate base and extension addresses against stored_eof
        if base_addr >= eof_addr {
            return Err(Error::InvalidFormat(
                "base address exceeds stored EOF".into(),
            ));
        }
        if ext_addr != UNDEF_ADDR && ext_addr >= eof_addr {
            return Err(Error::InvalidFormat(
                "superblock extension address exceeds stored EOF".into(),
            ));
        }

        // Root group symbol table entry
        // H5G_SIZEOF_ENTRY = sizeof_addr + sizeof_size + 4 + 16
        let root_entry_name_offset = reader.read_length()?;
        let root_entry_obj_header_addr = reader.read_addr()?;
        let root_entry_cache_type = reader.read_u32()?;
        // Reserved; skipped without checking, as in libhdf5.
        reader.read_u32()?;

        // Scratch-pad space (16 bytes) -- for cache_type == 1, contains btree + heap addr
        let (root_entry_btree_addr, root_entry_name_heap_addr) = match root_entry_cache_type {
            0 | 2 => {
                reader.skip(16)?;
                (UNDEF_ADDR, UNDEF_ADDR)
            }
            1 => {
                let btree = reader.read_addr()?;
                let heap = reader.read_addr()?;
                // Skip remaining scratch-pad bytes
                let used = u64::from(sizeof_addr).checked_mul(2).ok_or_else(|| {
                    Error::InvalidFormat("root symbol table scratch-pad size overflow".into())
                })?;
                if used > 16 {
                    return Err(Error::InvalidFormat(
                        "root symbol table scratch-pad exceeds fixed size".into(),
                    ));
                }
                if used < 16 {
                    reader.skip(16 - used)?;
                }
                (btree, heap)
            }
            other => {
                return Err(Error::InvalidFormat(format!(
                    "invalid root symbol table cache type {other}"
                )));
            }
        };

        Ok(Superblock {
            version,
            sizeof_addr,
            sizeof_size,
            status_flags,
            base_addr,
            ext_addr,
            eof_addr,
            root_addr: root_entry_obj_header_addr,
            driver_addr,
            sym_leaf_k,
            snode_btree_k,
            chunk_btree_k,
            root_entry_name_offset,
            root_entry_obj_header_addr,
            root_entry_cache_type,
            root_entry_btree_addr,
            root_entry_name_heap_addr,
        })
    }

    /// Read superblock version 2 or 3.
    fn read_v2_v3<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        version: u8,
        superblock_offset: u64,
    ) -> Result<Self> {
        // For v2+, we need to capture raw bytes for checksum verification.
        // The superblock starts at offset 0 (signature already read at 0..8, version at 8).
        // After version byte: sizeof_addr, sizeof_size, status_flags, then 4 addresses, then checksum.

        let sizeof_addr = reader.read_u8()?;
        let sizeof_size = reader.read_u8()?;
        Self::validate_sizes(sizeof_addr, sizeof_size)?;

        reader.set_sizeof_addr(sizeof_addr);
        reader.set_sizeof_size(sizeof_size);

        let status_flags = reader.read_u8()?;

        let base_addr = reader.read_addr()?;
        let ext_addr = reader.read_addr()?;
        let eof_addr = reader.read_addr()?;
        let root_addr = reader.read_addr()?;

        // Read checksum
        let stored_checksum = reader.read_checksum()?;

        // Verify checksum: compute over the entire superblock except the checksum itself.
        // Superblock v2: signature(8) + version(1) + sizeof_addr(1) + sizeof_size(1) +
        //                status_flags(1) + 4*sizeof_addr addresses = 12 + 4*sizeof_addr bytes
        let sb_size = Self::v2_checksum_span(sizeof_addr)?;
        reader.seek_physical(superblock_offset)?;
        let mut checksum_input = [0u8; 44];
        let checksum_input = checksum_input.get_mut(..sb_size).ok_or_else(|| {
            Error::InvalidFormat("superblock checksum span exceeds stack buffer".into())
        })?;
        reader.read_bytes_into(checksum_input)?;
        let computed_checksum = checksum_metadata(checksum_input);

        if stored_checksum != computed_checksum {
            return Err(Error::InvalidFormat(format!(
                "superblock checksum mismatch: stored={stored_checksum:#010x}, computed={computed_checksum:#010x}"
            )));
        }

        // Verify addresses (libhdf5 does this in the deserialize callback,
        // after the verify_chksum callback has accepted the image).
        if base_addr == UNDEF_ADDR {
            return Err(Error::InvalidFormat("base address is undefined".into()));
        }
        Self::verify_stored_eof(eof_addr)?;
        if root_addr == UNDEF_ADDR {
            return Err(Error::InvalidFormat("root address is undefined".into()));
        }
        if root_addr == 0 {
            return Err(Error::InvalidFormat("root address cannot be 0".into()));
        }
        // Validate addresses against stored_eof. libhdf5 skips this for VFDs
        // without H5FD_FEAT_DEFAULT_VFD_COMPATIBLE (multi/split); this reader
        // only opens single-file images, which are always default-compatible.
        if base_addr >= eof_addr {
            return Err(Error::InvalidFormat(
                "base address exceeds stored EOF".into(),
            ));
        }
        if root_addr >= eof_addr - base_addr {
            return Err(Error::InvalidFormat(
                "root group address beyond stored EOF".into(),
            ));
        }
        if ext_addr != UNDEF_ADDR && ext_addr >= eof_addr - base_addr {
            return Err(Error::InvalidFormat(
                "superblock extension address exceeds stored EOF".into(),
            ));
        }

        // Seek past the checksum to leave reader in correct position
        let checksum_end = u64::try_from(sb_size)
            .ok()
            .and_then(|value| value.checked_add(4))
            .ok_or_else(|| Error::InvalidFormat("superblock checksum offset overflow".into()))?;
        reader.seek_physical(superblock_offset.checked_add(checksum_end).ok_or_else(|| {
            Error::InvalidFormat("superblock checksum end offset overflow".into())
        })?)?;

        Ok(Superblock {
            version,
            sizeof_addr,
            sizeof_size,
            status_flags,
            base_addr,
            ext_addr,
            eof_addr,
            root_addr,
            driver_addr: UNDEF_ADDR,
            sym_leaf_k: 4,
            snode_btree_k: 16,
            chunk_btree_k: 32,
            root_entry_name_offset: 0,
            root_entry_obj_header_addr: root_addr,
            root_entry_cache_type: 0,
            root_entry_btree_addr: UNDEF_ADDR,
            root_entry_name_heap_addr: UNDEF_ADDR,
        })
    }

    /// Write a v2 superblock to a writer.
    pub fn write_v2(&self, buf: &mut Vec<u8>) -> Result<()> {
        Self::validate_sizes(self.sizeof_addr, self.sizeof_size)?;
        let mut image = Vec::new();
        image
            .try_reserve_exact(self.checked_size()?)
            .map_err(|_| Error::InvalidFormat("superblock v2 image allocation failed".into()))?;
        // Signature
        image.extend_from_slice(&HDF5_SIGNATURE);
        // Version
        image.push(self.version);
        // sizeof_addr, sizeof_size
        image.push(self.sizeof_addr);
        image.push(self.sizeof_size);
        // Status flags
        image.push(self.status_flags);

        // Addresses (little-endian, sizeof_addr bytes each)
        write_addr(
            &mut image,
            self.base_addr,
            self.sizeof_addr,
            "superblock base address",
        )?;
        write_addr(
            &mut image,
            self.ext_addr,
            self.sizeof_addr,
            "superblock extension address",
        )?;
        write_addr(
            &mut image,
            self.eof_addr,
            self.sizeof_addr,
            "superblock EOF address",
        )?;
        write_addr(
            &mut image,
            self.root_addr,
            self.sizeof_addr,
            "superblock root address",
        )?;

        // Checksum (over everything before this point)
        let checksum = checksum_metadata(&image);
        image.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(&image);
        Ok(())
    }

    /// Compute the total size of the superblock in bytes.
    ///
    /// This infallible helper saturates on arithmetic overflow. Use
    /// [`Superblock::checked_size`] when malformed metadata should surface as
    /// an error.
    pub fn size(&self) -> usize {
        self.checked_size().unwrap_or(usize::MAX)
    }

    /// Compute the total size of the superblock in bytes with checked arithmetic.
    pub fn checked_size(&self) -> Result<usize> {
        if self.version < 2 {
            // Fixed: sig(8) + version(1) = 9
            // Variable v0: 16 + 4*sizeof_addr + H5G_SIZEOF_ENTRY
            // H5G_SIZEOF_ENTRY = sizeof_size + sizeof_addr + 4 + 4 + 16
            let entry_size = usize::from(self.sizeof_size)
                .checked_add(usize::from(self.sizeof_addr))
                .and_then(|value| value.checked_add(24))
                .ok_or_else(|| Error::InvalidFormat("superblock size overflow".into()))?;
            let common = 16; // freespace(1) + rootgrp(1) + reserved(1) + shared(1) + sizes(2) + reserved(1) + btree_k(4) + flags(4) + 1 extra reserved
            let addrs = 4usize
                .checked_mul(usize::from(self.sizeof_addr))
                .ok_or_else(|| Error::InvalidFormat("superblock size overflow".into()))?;
            let v1_extra = if self.version > 0 {
                2 + if self.version == 1 { 2 } else { 0 }
            } else {
                0
            };
            9usize
                .checked_add(common)
                .and_then(|value| value.checked_add(v1_extra))
                .and_then(|value| value.checked_add(addrs))
                .and_then(|value| value.checked_add(entry_size))
                .ok_or_else(|| Error::InvalidFormat("superblock size overflow".into()))
        } else {
            // Fixed: sig(8) + version(1) + sizeof_addr(1) + sizeof_size(1) + flags(1) +
            //        4*sizeof_addr + checksum(4)
            Self::v2_checksum_span(self.sizeof_addr)?
                .checked_add(4)
                .ok_or_else(|| Error::InvalidFormat("superblock size overflow".into()))
        }
    }

    /// Stored-EOF checks shared by all superblock versions
    /// (`H5F__cache_superblock_deserialize`).
    fn verify_stored_eof(eof_addr: u64) -> Result<()> {
        if eof_addr == UNDEF_ADDR {
            return Err(Error::InvalidFormat(
                "stored EOF address is undefined".into(),
            ));
        }
        if eof_addr == 0 {
            return Err(Error::InvalidFormat(
                "stored EOF address cannot be 0".into(),
            ));
        }
        Ok(())
    }

    fn v2_checksum_span(sizeof_addr: u8) -> Result<usize> {
        4usize
            .checked_mul(usize::from(sizeof_addr))
            .and_then(|addr_bytes| 12usize.checked_add(addr_bytes))
            .ok_or_else(|| Error::InvalidFormat("superblock checksum span overflow".into()))
    }

    fn validate_sizes(sizeof_addr: u8, sizeof_size: u8) -> Result<()> {
        let valid = [2, 4, 8, 16, 32];
        if !valid.contains(&sizeof_addr) {
            return Err(Error::InvalidFormat(format!(
                "invalid sizeof_addr: {sizeof_addr}"
            )));
        }
        if !valid.contains(&sizeof_size) {
            return Err(Error::InvalidFormat(format!(
                "invalid sizeof_size: {sizeof_size}"
            )));
        }
        if sizeof_addr > 8 {
            return Err(Error::Unsupported(format!(
                "sizeof_addr {sizeof_addr} exceeds current 64-bit address support"
            )));
        }
        if sizeof_size > 8 {
            return Err(Error::Unsupported(format!(
                "sizeof_size {sizeof_size} exceeds current 64-bit length support"
            )));
        }
        Ok(())
    }
}

/// Write an address as little-endian bytes of the given width.
fn write_addr(buf: &mut Vec<u8>, addr: u64, size: u8, context: &str) -> Result<()> {
    let size = usize::from(size);
    if !(1..=8).contains(&size) {
        return Err(Error::InvalidFormat(format!("{context} width is invalid")));
    }
    if addr == UNDEF_ADDR {
        buf.extend(std::iter::repeat_n(0xff, size));
        return Ok(());
    }
    if size < 8 {
        let bits = size
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} width overflow")))?;
        if addr >= (1u64 << bits) {
            return Err(Error::InvalidFormat(format!(
                "{context} does not fit in {size} bytes"
            )));
        }
    }
    buf.extend_from_slice(&addr.to_le_bytes()[..size]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_v2_superblock_roundtrip() {
        let sb = Superblock {
            version: 2,
            sizeof_addr: 8,
            sizeof_size: 8,
            status_flags: 0,
            base_addr: 0,
            ext_addr: UNDEF_ADDR,
            eof_addr: 0x1000,
            root_addr: 0x60,
            ..Default::default()
        };

        // Write
        let mut buf = Vec::new();
        sb.write_v2(&mut buf).unwrap();

        // Expected size: 8 + 1 + 1 + 1 + 1 + 4*8 + 4 = 48
        assert_eq!(buf.len(), 48);

        // Read back
        let mut reader = HdfReader::new(Cursor::new(buf));
        let sb2 = Superblock::read(&mut reader).unwrap();

        assert_eq!(sb2.version, 2);
        assert_eq!(sb2.sizeof_addr, 8);
        assert_eq!(sb2.sizeof_size, 8);
        assert_eq!(sb2.status_flags, 0);
        assert_eq!(sb2.base_addr, 0);
        assert_eq!(sb2.ext_addr, UNDEF_ADDR);
        assert_eq!(sb2.eof_addr, 0x1000);
        assert_eq!(sb2.root_addr, 0x60);
    }

    #[test]
    fn rejects_wide_address_and_length_sizes() {
        assert!(matches!(
            Superblock::validate_sizes(16, 8),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            Superblock::validate_sizes(8, 16),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn write_v2_rejects_unrepresentable_address_width() {
        let sb = Superblock {
            version: 2,
            sizeof_addr: 2,
            sizeof_size: 8,
            eof_addr: 0x1_0000,
            ..Default::default()
        };
        let mut buf = b"stale".to_vec();
        let err = sb.write_v2(&mut buf).unwrap_err();
        assert!(
            err.to_string()
                .contains("superblock EOF address does not fit in 2 bytes"),
            "unexpected error: {err}"
        );
        assert_eq!(buf, b"stale");
    }

    #[test]
    fn write_v2_appends_complete_image_and_checksums_only_superblock_bytes() {
        let sb = Superblock {
            version: 2,
            sizeof_addr: 4,
            sizeof_size: 4,
            status_flags: 1,
            base_addr: 0,
            ext_addr: UNDEF_ADDR,
            eof_addr: 0x1000,
            root_addr: 0x60,
            ..Default::default()
        };
        let mut buf = b"prefix".to_vec();
        sb.write_v2(&mut buf).unwrap();
        assert_eq!(&buf[..6], b"prefix");
        assert_eq!(buf.len(), 6 + sb.checked_size().unwrap());
        assert_eq!(&buf[6 + 16..6 + 20], &[0xff; 4]);

        let mut reader = HdfReader::new(Cursor::new(buf[6..].to_vec()));
        let decoded = Superblock::read(&mut reader).unwrap();
        assert_eq!(decoded.sizeof_addr, 4);
        assert_eq!(decoded.sizeof_size, 4);
        assert_eq!(decoded.ext_addr, UNDEF_ADDR);
        assert_eq!(decoded.eof_addr, 0x1000);
        assert_eq!(decoded.root_addr, 0x60);
    }

    fn v2_read_err(base: u64, ext: u64, eof: u64, root: u64) -> String {
        let sb = Superblock {
            version: 2,
            base_addr: base,
            ext_addr: ext,
            eof_addr: eof,
            root_addr: root,
            ..Default::default()
        };
        let mut buf = Vec::new();
        sb.write_v2(&mut buf).unwrap();
        let mut reader = HdfReader::new(Cursor::new(buf));
        Superblock::read(&mut reader).unwrap_err().to_string()
    }

    // Upstream 1da455e53a: superblock addresses are validated against the
    // stored EOF in H5F__cache_superblock_deserialize.
    #[test]
    fn v2_rejects_addresses_beyond_stored_eof() {
        assert!(v2_read_err(0, UNDEF_ADDR, 0, 0x60).contains("stored EOF address cannot be 0"));
        assert!(v2_read_err(0, UNDEF_ADDR, UNDEF_ADDR, 0x60)
            .contains("stored EOF address is undefined"));
        assert!(v2_read_err(0, UNDEF_ADDR, 0x1000, 0).contains("root address cannot be 0"));
        assert!(
            v2_read_err(0, UNDEF_ADDR, 0x1000, UNDEF_ADDR).contains("root address is undefined")
        );
        assert!(v2_read_err(0x1000, UNDEF_ADDR, 0x1000, 0x60)
            .contains("base address exceeds stored EOF"));
        assert!(v2_read_err(0x800, UNDEF_ADDR, 0x1000, 0x800)
            .contains("root group address beyond stored EOF"));
        assert!(v2_read_err(0, 0x1000, 0x1000, 0x60)
            .contains("superblock extension address exceeds stored EOF"));
    }

    #[test]
    fn test_invalid_signature() {
        let data = vec![0u8; 64];
        let mut reader = HdfReader::new(Cursor::new(data));
        assert!(Superblock::read(&mut reader).is_err());
    }

    #[test]
    fn test_superblock_size_v2() {
        let sb = Superblock::default();
        assert_eq!(sb.size(), 48); // 12 + 4*8 + 4
        assert_eq!(sb.checked_size().unwrap(), 48);
    }

    #[test]
    fn v2_checksum_span_uses_checked_arithmetic() {
        assert_eq!(Superblock::v2_checksum_span(8).unwrap(), 44);
    }
}
