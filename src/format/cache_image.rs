//! Metadata cache image block — mirrors the read side of libhdf5's
//! `H5Cimage.c`.
//!
//! A file closed with `H5Pset_mdc_image_config(generate_image = true)`
//! stores the metadata cache contents (object headers, heaps, B-tree nodes,
//! ...) in one block named by the superblock extension's MDCI message. The
//! nominal addresses of those entries may hold stale data or nothing at all
//! until the image is replayed, so a reader must serve the entry images
//! ahead of the file (`H5C__load_cache_image`).
//!
//! [`decode_cache_image`] decodes the block (`H5C__decode_cache_image_header`
//! plus one `H5C__reconstruct_cache_entry` per entry, with the duplicate
//! and flush-dependency-parent checks of
//! `H5C__reconstruct_cache_contents`); [`CacheImageOverlay`] then answers
//! which bytes of a read the entries cover.

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;

use crate::error::{Error, Result};

/// `H5C__MDCI_BLOCK_SIGNATURE`.
const MDCI_BLOCK_SIGNATURE: &[u8; 4] = b"MDCI";
/// `H5C__MDCI_BLOCK_VERSION_0`.
const MDCI_BLOCK_VERSION_0: u8 = 0;
/// `H5C__MDCI_HEADER_HAVE_RESIZE_STATUS`.
const MDCI_HEADER_HAVE_RESIZE_STATUS: u8 = 0x01;
/// `H5C__MDCI_ENTRY_DIRTY_FLAG`.
pub const MDCI_ENTRY_DIRTY_FLAG: u8 = 0x01;
/// `H5C__MDCI_ENTRY_IN_LRU_FLAG`.
pub const MDCI_ENTRY_IN_LRU_FLAG: u8 = 0x02;
/// `H5C__MDCI_ENTRY_IS_FD_PARENT_FLAG`.
pub const MDCI_ENTRY_IS_FD_PARENT_FLAG: u8 = 0x04;
/// `H5C__MDCI_ENTRY_IS_FD_CHILD_FLAG`.
pub const MDCI_ENTRY_IS_FD_CHILD_FLAG: u8 = 0x08;
/// `H5AC_NTYPES`: entry type ids are `H5AC_BT_ID` (0) up to
/// `H5AC_PREFETCHED_ENTRY_ID` (29).
const H5AC_NTYPES: u8 = 30;
/// `H5C_RING_NTYPES`.
const H5C_RING_NTYPES: u8 = 6;
/// `H5AC__CACHE_IMAGE__ENTRY_AGEOUT__MAX`.
const ENTRY_AGEOUT_MAX: u8 = 100;

/// One metadata cache entry stored in the image (`H5C_cache_entry_t` as
/// `H5C__reconstruct_cache_entry` fills it in).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheImageEntry {
    /// Client type id (`H5AC_type_t`) of the entry.
    pub type_id: u8,
    /// `H5C__MDCI_ENTRY_*` flags.
    pub flags: u8,
    pub ring: u8,
    pub age: u8,
    pub fd_child_count: u16,
    /// Stored dirty flush-dependency child count. libhdf5 zeroes it on a
    /// read-only open; it is kept as stored here.
    pub fd_dirty_child_count: u16,
    pub fd_parent_addrs: Vec<u64>,
    pub lru_rank: i32,
    /// Logical file address the entry belongs at.
    pub addr: u64,
    /// Length of the entry's on-disk image.
    pub size: u64,
    /// Where the entry's image lies inside the decoded block.
    pub image: Range<usize>,
}

/// A decoded metadata cache image block.
#[derive(Debug, Clone)]
pub struct CacheImage {
    /// The whole block as read from the file.
    pub block: Vec<u8>,
    /// The entries, in image order (flush-dependency parents first).
    pub entries: Vec<CacheImageEntry>,
}

impl CacheImage {
    /// The on-disk image of `entry`.
    pub fn entry_image(&self, entry: &CacheImageEntry) -> &[u8] {
        &self.block[entry.image.clone()]
    }
}

/// Little-endian cursor over the image block with the bounds checks of
/// `H5_IS_BUFFER_OVERFLOW`.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.buf.len())
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "metadata cache image: ran off end of input buffer while decoding".into(),
                )
            })?;
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn uint(&mut self, n: usize) -> Result<u64> {
        Ok(self
            .take(n)?
            .iter()
            .rev()
            .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte)))
    }

    /// `H5F_addr_decode`: an all-ones address of any width is undefined.
    fn addr(&mut self, sizeof_addr: usize) -> Result<Option<u64>> {
        let bytes = self.take(sizeof_addr)?;
        if bytes.iter().all(|&byte| byte == 0xff) {
            return Ok(None);
        }
        Ok(Some(
            bytes
                .iter()
                .rev()
                .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte)),
        ))
    }
}

fn invalid(msg: &str) -> Error {
    Error::InvalidFormat(format!("metadata cache image: {msg}"))
}

/// `H5C__cache_image_block_header_size`.
fn block_header_size(sizeof_size: usize) -> usize {
    4 + 1 + 1 + sizeof_size + 4
}

/// `H5C__cache_image_block_entry_header_size`.
fn entry_header_size(sizeof_addr: usize, sizeof_size: usize) -> usize {
    1 + 1 + 1 + 1 + 2 + 2 + 2 + 4 + sizeof_addr + sizeof_size
}

/// Decode a cache image block read from the address and length of the
/// MDCI message (`H5C__reconstruct_cache_contents`). `eoa` is the file's
/// end-of-allocation address; every entry must lie below it.
pub fn decode_cache_image(
    block: Vec<u8>,
    sizeof_addr: u8,
    sizeof_size: u8,
    eoa: u64,
) -> Result<CacheImage> {
    let (sizeof_addr, sizeof_size) = (usize::from(sizeof_addr), usize::from(sizeof_size));
    let mut cur = Cursor {
        buf: &block,
        pos: 0,
    };
    let num_entries = decode_header(&mut cur, sizeof_size)?;

    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..num_entries {
        let entry = decode_entry(&mut cur, sizeof_addr, sizeof_size, eoa)?;
        // H5C__check_for_duplicates.
        if !seen.insert(entry.addr) {
            return Err(invalid("duplicate addresses in cache"));
        }
        // Flush-dependency parents precede their children in the image;
        // H5C__reconstruct_cache_contents looks each one up in the index.
        if entry
            .fd_parent_addrs
            .iter()
            .any(|parent| !seen.contains(parent))
        {
            return Err(invalid("fd parent not in cache"));
        }
        entries.push(entry);
    }
    Ok(CacheImage { block, entries })
}

/// `H5C__decode_cache_image_header`: returns the entry count.
fn decode_header(cur: &mut Cursor<'_>, sizeof_size: usize) -> Result<u32> {
    if cur.take(MDCI_BLOCK_SIGNATURE.len())? != MDCI_BLOCK_SIGNATURE {
        return Err(invalid("bad metadata cache image header signature"));
    }
    if cur.u8()? != MDCI_BLOCK_VERSION_0 {
        return Err(invalid("bad metadata cache image version"));
    }
    let flags = cur.u8()?;
    if flags & MDCI_HEADER_HAVE_RESIZE_STATUS != 0 {
        return Err(Error::Unsupported(
            "metadata cache image: MDC resize status not yet supported".into(),
        ));
    }
    let image_data_len = cur.uint(sizeof_size)?;
    if image_data_len != cur.buf.len() as u64 {
        return Err(invalid("bad metadata cache image data length"));
    }
    let num_entries = cur.uint(4)? as u32;
    if num_entries == 0 {
        return Err(invalid("bad metadata cache entry count"));
    }
    debug_assert_eq!(cur.pos, block_header_size(sizeof_size));
    Ok(num_entries)
}

/// `H5C__reconstruct_cache_entry`, as for a read-only open.
fn decode_entry(
    cur: &mut Cursor<'_>,
    sizeof_addr: usize,
    sizeof_size: usize,
    eoa: u64,
) -> Result<CacheImageEntry> {
    let start = cur.pos;
    let type_id = cur.u8()?;
    if type_id >= H5AC_NTYPES {
        return Err(invalid("type id is out of valid range"));
    }
    let flags = cur.u8()?;
    let ring = cur.u8()?;
    if ring >= H5C_RING_NTYPES {
        return Err(invalid("ring is out of valid range"));
    }
    let age = cur.u8()?;
    if age > ENTRY_AGEOUT_MAX {
        return Err(invalid("entry age is out of policy range"));
    }
    let fd_child_count = cur.uint(2)? as u16;
    let is_fd_parent = flags & MDCI_ENTRY_IS_FD_PARENT_FLAG != 0;
    if is_fd_parent && fd_child_count == 0 {
        return Err(invalid("parent entry has no children"));
    }
    if !is_fd_parent && fd_child_count != 0 {
        return Err(invalid("non-parent entry has children"));
    }
    // libhdf5 zeroes the dirty child count before checking it when the file
    // is read-only, so the check cannot fail there.
    let fd_dirty_child_count = cur.uint(2)? as u16;
    let fd_parent_count = cur.uint(2)? as u16;
    let lru_rank = cur.uint(4)? as u32 as i32;
    let addr = cur.addr(sizeof_addr)?;
    let size = cur.uint(sizeof_size)?;
    if size == 0 {
        return Err(invalid("invalid entry size"));
    }
    // libhdf5 validates the range before it has decoded the size (so it
    // only checks `addr < eoa`); the whole entry is checked here.
    let addr = addr
        .filter(|&addr| addr.checked_add(size).is_some_and(|end| end <= eoa))
        .ok_or_else(|| invalid("invalid entry address range"))?;
    debug_assert_eq!(cur.pos - start, entry_header_size(sizeof_addr, sizeof_size));

    let fd_parent_addrs = (0..fd_parent_count)
        .map(|_| {
            cur.addr(sizeof_addr)?
                .ok_or_else(|| invalid("invalid flush dependency parent offset"))
        })
        .collect::<Result<Vec<_>>>()?;

    let image_len = usize::try_from(size).map_err(|_| invalid("invalid entry size"))?;
    let image_start = cur.pos;
    cur.take(image_len)?;
    Ok(CacheImageEntry {
        type_id,
        flags,
        ring,
        age,
        fd_child_count,
        fd_dirty_child_count,
        fd_parent_addrs,
        lru_rank,
        addr,
        size,
        image: image_start..cur.pos,
    })
}

/// The entry images of a decoded cache image, indexed by file address, to
/// be laid over reads of the file (the prefetched entries libhdf5 serves
/// from its cache instead of reading the file).
#[derive(Debug)]
pub struct CacheImageOverlay {
    block: Vec<u8>,
    /// Entry start address -> (end address, offset of the image in `block`).
    entries: BTreeMap<u64, (u64, usize)>,
    /// Largest entry size, bounding how far before a read an entry that
    /// overlaps it can start.
    max_size: u64,
}

impl CacheImageOverlay {
    pub fn new(image: CacheImage) -> Self {
        let entries: BTreeMap<u64, (u64, usize)> = image
            .entries
            .iter()
            .map(|entry| (entry.addr, (entry.addr + entry.size, entry.image.start)))
            .collect();
        let max_size = image
            .entries
            .iter()
            .map(|entry| entry.size)
            .max()
            .unwrap_or(0);
        Self {
            block: image.block,
            entries,
            max_size,
        }
    }

    /// Length of the image block in the file.
    pub fn block_len(&self) -> usize {
        self.block.len()
    }

    /// Number of entries in the image.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Replace the bytes of `buf`, which holds the file contents at logical
    /// address `addr`, that the image's entries cover. Entries are applied
    /// in address order, so where (malformed) entries overlap, the one
    /// starting later wins.
    pub fn apply(&self, addr: u64, buf: &mut [u8]) {
        let Some(read_end) = addr.checked_add(buf.len() as u64) else {
            return;
        };
        if buf.is_empty() {
            return;
        }
        let lowest_start = addr.saturating_sub(self.max_size);
        for (&start, &(end, offset)) in self.entries.range(lowest_start..read_end) {
            if end <= addr {
                continue;
            }
            let lo = start.max(addr);
            let hi = end.min(read_end);
            let src = offset + (lo - start) as usize;
            let dst = (lo - addr) as usize;
            let n = (hi - lo) as usize;
            buf[dst..dst + n].copy_from_slice(&self.block[src..src + n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry_bytes(addr: u64, image: &[u8], flags: u8, children: u16, parents: &[u64]) -> Vec<u8> {
        let mut out = vec![5, flags, 1, 0];
        out.extend_from_slice(&children.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(parents.len() as u16).to_le_bytes());
        out.extend_from_slice(&(-1i32).to_le_bytes());
        out.extend_from_slice(&addr.to_le_bytes());
        out.extend_from_slice(&(image.len() as u64).to_le_bytes());
        for parent in parents {
            out.extend_from_slice(&parent.to_le_bytes());
        }
        out.extend_from_slice(image);
        out
    }

    fn block(entries: &[Vec<u8>]) -> Vec<u8> {
        let body: Vec<u8> = entries.concat();
        let len = (block_header_size(8) + body.len() + 4) as u64;
        let mut out = b"MDCI".to_vec();
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&[0; 4]); // checksum, not verified on load
        out
    }

    #[test]
    fn decodes_entries_and_overlays_reads() {
        let image = block(&[
            entry_bytes(100, b"abcd", MDCI_ENTRY_IS_FD_PARENT_FLAG, 1, &[]),
            entry_bytes(110, b"XY", MDCI_ENTRY_IS_FD_CHILD_FLAG, 0, &[100]),
        ]);
        let decoded = decode_cache_image(image, 8, 8, 1000).unwrap();
        assert_eq!(decoded.entries.len(), 2);
        assert_eq!(decoded.entry_image(&decoded.entries[0]), b"abcd");
        assert_eq!(decoded.entries[1].fd_parent_addrs, [100]);

        let overlay = CacheImageOverlay::new(decoded);
        let mut buf = [b'.'; 16];
        overlay.apply(98, &mut buf);
        assert_eq!(&buf, b"..abcd......XY..");
        let mut buf = [b'.'; 3];
        overlay.apply(102, &mut buf);
        assert_eq!(&buf, b"cd.");
        let mut buf = [b'.'; 4];
        overlay.apply(200, &mut buf);
        assert_eq!(&buf, b"....");
    }

    #[test]
    fn rejects_malformed_images() {
        let ok = entry_bytes(100, b"abcd", 0, 0, &[]);
        let err = |image: Vec<u8>| {
            decode_cache_image(image, 8, 8, 1000)
                .unwrap_err()
                .to_string()
        };

        let mut bad_sig = block(std::slice::from_ref(&ok));
        bad_sig[0] = b'X';
        assert!(err(bad_sig).contains("signature"));

        let mut bad_len = block(std::slice::from_ref(&ok));
        bad_len.push(0);
        assert!(err(bad_len).contains("data length"));

        assert!(err(block(&[ok.clone(), ok.clone()])).contains("duplicate"));
        assert!(
            err(block(&[entry_bytes(990, b"abcdefghijklmnop", 0, 0, &[])]))
                .contains("address range")
        );
        assert!(err(block(&[entry_bytes(
            100,
            b"ab",
            MDCI_ENTRY_IS_FD_CHILD_FLAG,
            0,
            &[50]
        )]))
        .contains("fd parent"));
        assert!(err(block(&[entry_bytes(
            100,
            b"ab",
            MDCI_ENTRY_IS_FD_PARENT_FLAG,
            0,
            &[]
        )]))
        .contains("no children"));

        let mut truncated = block(std::slice::from_ref(&ok));
        let n = truncated.len();
        truncated.truncate(n - 6);
        let len = truncated.len() as u64;
        truncated[6..14].copy_from_slice(&len.to_le_bytes());
        assert!(err(truncated).contains("ran off end"));
    }
}
