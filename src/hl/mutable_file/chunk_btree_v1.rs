use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::object_header::{ObjectHeader, MSG_BTREE_K, MSG_LAYOUT};
use crate::io::reader::{is_undef_addr, HdfReader};

use super::chunk_implicit::NewIndexChunks;
use super::MutableFile;

struct ChunkBTreeNodeEntry {
    key: Vec<u8>,
    addr: u64,
}

struct PrunedChunkBTreeNode {
    addr: u64,
    entries: Vec<ChunkBTreeNodeEntry>,
}

#[derive(Default)]
struct PrunedChunkBTreeLevel {
    nodes: Vec<PrunedChunkBTreeNode>,
    right_key: Vec<u8>,
}

pub(super) struct NewBTreeV1ChunkIndex {
    layout_addr_position: u64,
    layout_checksum: Option<(u64, usize)>,
    element_size: u32,
    node_size: usize,
}

impl MutableFile {
    pub(super) fn prepare_new_btree_v1_chunk_index(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_dims: &[u64],
        chunk_counts: &[u64],
    ) -> Result<NewBTreeV1ChunkIndex> {
        let location = self.find_message_in_oh(dataset_addr, MSG_LAYOUT)?;
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        let mut layout = vec![0; location.msg_data_len];
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let addr_offset = match layout.as_slice() {
            [3, 2, _, ..] => 3,
            [1 | 2, _, 2, ..] => 8,
            _ => {
                return Err(Error::InvalidFormat(
                    "invalid v1 B-tree chunk layout".into(),
                ))
            }
        };
        let sa = usize::from(self.superblock.sizeof_addr);
        if !layout
            .get(addr_offset..addr_offset + sa)
            .is_some_and(|bytes| bytes.iter().all(|&byte| byte == u8::MAX))
        {
            return Err(Error::InvalidFormat(
                "expected an unallocated v1 B-tree layout address".into(),
            ));
        }
        let layout_addr_position = layout_pos
            .checked_add(Self::usize_to_u64(
                addr_offset,
                "v1 B-tree layout address offset",
            )?)
            .ok_or_else(|| {
                Error::InvalidFormat("v1 B-tree layout address position overflow".into())
            })?;

        let node_capacity = self.chunk_btree_node_capacity()?;
        if let Some((&count, &dim)) = chunk_counts.last().zip(chunk_dims.last()) {
            count.checked_mul(dim).ok_or_else(|| {
                Error::InvalidFormat("v1 B-tree upper bound coordinate overflow".into())
            })?;
        }
        let node_size = Self::chunk_btree_node_size(chunk_dims.len(), sa, node_capacity)?;
        self.validate_new_btree_v1_append(node_size, 1)?;
        Ok(NewBTreeV1ChunkIndex {
            layout_addr_position,
            layout_checksum: location.v2_checksum,
            element_size: info.datatype.size,
            node_size,
        })
    }

    /// Create the index with an empty root leaf and insert the chunks one
    /// by one, as libhdf5 does (`H5D__btree_idx_create`, then
    /// `H5D__btree_idx_insert` per chunk).
    pub(super) fn allocate_new_btree_v1_chunk_index(
        &mut self,
        index: NewBTreeV1ChunkIndex,
        chunks: NewIndexChunks<'_>,
        chunk_dims: &[u64],
        mut allocate_chunk: impl FnMut(&mut Self, &[u64], usize) -> Result<(u64, u64)>,
    ) -> Result<()> {
        let sa = usize::from(self.superblock.sizeof_addr);
        self.validate_new_btree_v1_append(index.node_size, 1)?;
        let physical_root = self.append_aligned_zeros(index.node_size, 8)?;
        let root_addr = self.logical_addr_from_physical(physical_root, "v1 B-tree root address")?;
        let mut editor =
            self.create_btree_v1_chunk_editor(root_addr, chunk_dims, index.element_size)?;
        chunks.visit(chunk_dims, |offset| {
            let (addr, size) = allocate_chunk(self, offset, 4)?;
            let size = Self::u64_to_u32(size, "v1 B-tree chunk size")?;
            self.insert_btree_v1_chunk(&mut editor, offset, size, 0, addr)
        })?;
        self.finish_btree_v1_chunk_editor(editor)?;

        let mut encoded = [0; 8];
        let address =
            Self::encode_uint_le_into(root_addr, &mut encoded, sa, "v1 B-tree layout address")?;
        self.write_handle
            .seek(SeekFrom::Start(index.layout_addr_position))?;
        self.write_handle.write_all(address)?;
        if let Some((oh_start, oh_check_len)) = index.layout_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        Ok(())
    }

    pub(super) fn validate_new_btree_v1_append(
        &mut self,
        node_size: usize,
        node_count: usize,
    ) -> Result<()> {
        let eof = self.write_handle.seek(SeekFrom::End(0))?;
        let size = Self::usize_to_u64(node_size, "v1 B-tree node size")?;
        let stride =
            Self::chunk_btree_checked_u64_add(size, (8 - size % 8) % 8, "v1 B-tree node stride")?;
        let stride_bytes = stride
            .checked_mul(Self::usize_to_u64(
                node_count - 1,
                "v1 B-tree preceding nodes",
            )?)
            .ok_or_else(|| {
                Error::InvalidFormat("v1 B-tree node allocation size overflow".into())
            })?;
        let eof = eof
            .checked_add((8 - eof % 8) % 8)
            .and_then(|start| start.checked_add(stride_bytes))
            .and_then(|last| last.checked_add(size))
            .ok_or_else(|| Error::InvalidFormat("v1 B-tree end address overflow".into()))?;
        let mut encoded = [0; 8];
        let encoded = Self::encode_uint_le_into(
            eof,
            &mut encoded,
            usize::from(self.superblock.sizeof_addr),
            "v1 B-tree end address",
        )?;
        if encoded.iter().all(|&byte| byte == u8::MAX) {
            return Err(Error::InvalidFormat(
                "v1 B-tree end address exceeds file address range".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn chunk_btree_node_capacity(&self) -> Result<usize> {
        let mut k = self.superblock.chunk_btree_k;
        if self.superblock.version >= 2 && !is_undef_addr(self.superblock.ext_addr) {
            let mut guard = self.inner.lock();
            let extension = ObjectHeader::read_at(&mut guard.reader, self.superblock.ext_addr)?;
            if let Some(message) = extension
                .messages
                .iter()
                .find(|msg| msg.msg_type == MSG_BTREE_K)
            {
                let [_, lo, hi, ..] = message.data.as_slice() else {
                    return Err(Error::InvalidFormat(
                        "B-tree K values message is truncated".into(),
                    ));
                };
                k = u16::from_le_bytes([*lo, *hi]);
            }
        }
        let capacity = usize::from(k) * 2;
        if capacity == 0 || capacity > usize::from(u16::MAX) {
            return Err(Error::InvalidFormat(
                "invalid v1 chunk B-tree node capacity".into(),
            ));
        }
        Ok(capacity)
    }

    pub(super) fn prune_btree_v1_chunks_outside_extent(
        &mut self,
        root_addr: u64,
        new_dims: &[u64],
    ) -> Result<()> {
        if crate::io::reader::is_undef_addr(root_addr) {
            return Ok(());
        }

        let mut levels = Vec::new();
        let mut removed_chunk = false;
        let mut guard = self.inner.lock();
        let reader = &mut guard.reader;
        let root_key = Self::plan_chunk_btree_prune(
            reader,
            root_addr,
            None,
            new_dims,
            &mut levels,
            &mut HashSet::new(),
            &mut removed_chunk,
        )?;
        if !removed_chunk {
            return Ok(());
        }
        if root_key.is_none() {
            levels[0].nodes.push(PrunedChunkBTreeNode {
                addr: root_addr,
                entries: Vec::new(),
            });
        }

        let sizeof_addr = usize::from(reader.sizeof_addr());
        let mut rewrites = Vec::new();
        let mut old_image = Vec::new();
        // Traversal collects each level in key order. Link surviving siblings
        // bottom up and make each right boundary agree with its new neighbor.
        for (level, tree_level) in levels.iter().enumerate() {
            for (i, node) in tree_level.nodes.iter().enumerate() {
                let prev = i.checked_sub(1).map(|p| tree_level.nodes[p].addr);
                let next = tree_level.nodes.get(i + 1);
                let right_key = next.map_or(tree_level.right_key.as_slice(), |sibling| {
                    sibling.entries[0].key.as_slice()
                });
                let image = Self::encode_pruned_chunk_btree_node(
                    node,
                    u8::try_from(level)
                        .map_err(|_| Error::InvalidFormat("chunk B-tree level overflow".into()))?,
                    prev,
                    next.map(|sibling| sibling.addr),
                    right_key,
                    sizeof_addr,
                )?;
                old_image.resize(image.len(), 0);
                reader.seek(node.addr)?;
                reader.read_bytes_into(&mut old_image)?;
                if image != old_image {
                    let physical = self.physical_addr(node.addr, "chunk B-tree node address")?;
                    rewrites.push((physical, image));
                }
            }
        }
        drop(guard);

        for (physical, image) in rewrites {
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(&image)?;
        }
        Ok(())
    }

    fn plan_chunk_btree_prune<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        addr: u64,
        expected_level: Option<u8>,
        new_dims: &[u64],
        levels: &mut Vec<PrunedChunkBTreeLevel>,
        visited: &mut HashSet<u64>,
        removed_chunk: &mut bool,
    ) -> Result<Option<Vec<u8>>> {
        if crate::io::reader::is_undef_addr(addr) || !visited.insert(addr) {
            return Err(Error::InvalidFormat(
                "undefined or repeated chunk B-tree node address".into(),
            ));
        }
        reader.seek(addr)?;
        let mut magic = [0; 4];
        reader.read_bytes_into(&mut magic)?;
        if &magic != b"TREE" || reader.read_u8()? != 1 {
            return Err(Error::InvalidFormat(
                "invalid raw-data chunk B-tree node".into(),
            ));
        }
        let level = reader.read_u8()?;
        if expected_level.is_some_and(|expected| level != expected) {
            return Err(Error::InvalidFormat(
                "chunk B-tree child level does not match expected level".into(),
            ));
        }
        let level_index = usize::from(level);
        if levels.len() <= level_index {
            levels.resize_with(level_index + 1, PrunedChunkBTreeLevel::default);
        }
        let entry_count = usize::from(reader.read_u16()?);
        let _left = reader.read_addr()?;
        let _right = reader.read_addr()?;
        let key_size = Self::chunk_btree_key_size(new_dims.len())?;
        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let mut key = vec![0; key_size];
            reader.read_bytes_into(&mut key)?;
            let addr = reader.read_addr()?;
            entries.push(ChunkBTreeNodeEntry { key, addr });
        }
        if entry_count != 0 {
            // The final visited node at each level supplies the original
            // rightmost boundary, even if that node is emptied by pruning.
            let right_key = &mut levels[level_index].right_key;
            right_key.resize(key_size, 0);
            reader.read_bytes_into(right_key)?;
        }

        if level == 0 {
            entries.retain(|entry| {
                let inside =
                    entry.key[8..]
                        .chunks_exact(8)
                        .zip(new_dims)
                        .all(|(coordinate, &dim)| {
                            u64::from_le_bytes(coordinate.try_into().expect("chunk key coordinate"))
                                < dim
                        });
                *removed_chunk |= !inside;
                inside
            });
        } else {
            let mut children = Vec::with_capacity(entries.len());
            for entry in entries {
                if let Some(key) = Self::plan_chunk_btree_prune(
                    reader,
                    entry.addr,
                    Some(level - 1),
                    new_dims,
                    levels,
                    visited,
                    removed_chunk,
                )? {
                    children.push(ChunkBTreeNodeEntry {
                        key,
                        addr: entry.addr,
                    });
                }
            }
            entries = children;
        }

        let Some(first) = entries.first() else {
            return Ok(None);
        };
        let first_key = first.key.clone();
        levels[level_index]
            .nodes
            .push(PrunedChunkBTreeNode { addr, entries });
        Ok(Some(first_key))
    }

    fn encode_pruned_chunk_btree_node(
        node: &PrunedChunkBTreeNode,
        level: u8,
        left: Option<u64>,
        right: Option<u64>,
        right_key: &[u8],
        sizeof_addr: usize,
    ) -> Result<Vec<u8>> {
        // A node cannot gain entries during pruning. Write only its occupied
        // prefix so the original allocation and the file's B-tree K are preserved.
        let mut image = Vec::new();
        image.extend_from_slice(b"TREE");
        image.extend_from_slice(&[1, level]);
        let count = Self::usize_to_u16(node.entries.len(), "chunk B-tree entry count")?;
        image.extend_from_slice(&count.to_le_bytes());
        let mut address = [0; 8];
        for sibling in [left, right] {
            let encoded = match sibling {
                Some(addr) => Self::encode_uint_le_into(
                    addr,
                    &mut address,
                    sizeof_addr,
                    "chunk B-tree sibling",
                )?,
                None => Self::undefined_addr_bytes_into(
                    &mut address,
                    sizeof_addr,
                    "chunk B-tree sibling",
                )?,
            };
            image.extend_from_slice(encoded);
        }
        for entry in &node.entries {
            image.extend_from_slice(&entry.key);
            image.extend_from_slice(Self::encode_uint_le_into(
                entry.addr,
                &mut address,
                sizeof_addr,
                "chunk B-tree entry",
            )?);
        }
        if !node.entries.is_empty() {
            image.extend_from_slice(right_key);
        }
        Ok(image)
    }

    /// Point the chunk at `chunk_coords` to new storage, inserting it into
    /// the B-tree if it is new.
    pub(super) fn rewrite_leaf_chunk_btree(
        &mut self,
        btree_addr: u64,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u32,
        chunk_addr: u64,
        element_size: u32,
    ) -> Result<()> {
        let mut editor = self.open_btree_v1_chunk_editor(btree_addr, chunk_dims, element_size)?;
        self.insert_btree_v1_chunk(&mut editor, chunk_coords, chunk_size, 0, chunk_addr)?;
        self.finish_btree_v1_chunk_editor(editor)
    }

    /// Check that the root of the chunk B-tree at `btree_addr` is a
    /// raw-data chunk node that insertion can start from.
    pub(super) fn validate_btree_v1_chunk_mutation(&self, btree_addr: u64) -> Result<()> {
        let node_capacity = self.chunk_btree_node_capacity()?;
        let mut guard = self.inner.lock();
        Self::read_chunk_btree_node_header(&mut guard.reader, btree_addr, node_capacity, None)?;
        Ok(())
    }

    fn read_chunk_btree_node_header<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        node_addr: u64,
        node_capacity: usize,
        expected_level: Option<u8>,
    ) -> Result<(u8, usize)> {
        reader.seek(node_addr)?;
        let mut magic = [0u8; 4];
        reader.read_bytes_into(&mut magic)?;
        if magic != [b'T', b'R', b'E', b'E'] {
            return Err(Error::InvalidFormat("invalid chunk B-tree magic".into()));
        }
        let node_type = reader.read_u8()?;
        if node_type != 1 {
            return Err(Error::InvalidFormat(format!(
                "expected raw-data chunk B-tree, got type {node_type}"
            )));
        }
        let level = reader.read_u8()?;
        if let Some(expected_level) = expected_level {
            if level != expected_level {
                return Err(Error::InvalidFormat(format!(
                    "chunk B-tree child level {level} does not match expected {expected_level}"
                )));
            }
        }
        let entries_used = usize::from(reader.read_u16()?);
        if entries_used > node_capacity {
            return Err(Error::InvalidFormat(format!(
                "chunk B-tree node entry count {entries_used} exceeds v1 node capacity"
            )));
        }
        let _left_sibling = reader.read_addr()?;
        let _right_sibling = reader.read_addr()?;
        Ok((level, entries_used))
    }

    fn chunk_btree_checked_usize_add(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
        lhs.checked_add(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn chunk_btree_checked_usize_mul(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
        lhs.checked_mul(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn chunk_btree_checked_u64_add(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
        lhs.checked_add(rhs)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} overflow")))
    }

    fn chunk_btree_key_size(ndims: usize) -> Result<usize> {
        let coord_words = Self::chunk_btree_checked_usize_add(ndims, 1, "chunk B-tree key size")?;
        let coord_bytes =
            Self::chunk_btree_checked_usize_mul(coord_words, 8, "chunk B-tree key size")?;
        Self::chunk_btree_checked_usize_add(4 + 4, coord_bytes, "chunk B-tree key size")
    }

    fn chunk_btree_header_size(sizeof_addr: usize) -> Result<usize> {
        let sibling_bytes =
            Self::chunk_btree_checked_usize_mul(sizeof_addr, 2, "chunk B-tree node header size")?;
        Self::chunk_btree_checked_usize_add(
            4 + 1 + 1 + 2,
            sibling_bytes,
            "chunk B-tree node header size",
        )
    }

    pub(super) fn chunk_btree_node_size(
        ndims: usize,
        sizeof_addr: usize,
        max_entries: usize,
    ) -> Result<usize> {
        let key_size = Self::chunk_btree_key_size(ndims)?;
        let header_size = Self::chunk_btree_header_size(sizeof_addr)?;
        let key_bytes = Self::chunk_btree_checked_usize_mul(
            Self::chunk_btree_checked_usize_add(max_entries, 1, "chunk B-tree node size")?,
            key_size,
            "chunk B-tree node size",
        )?;
        let addr_bytes = Self::chunk_btree_checked_usize_mul(
            max_entries,
            sizeof_addr,
            "chunk B-tree node size",
        )?;
        Self::chunk_btree_checked_usize_add(header_size, key_bytes, "chunk B-tree node size")
            .and_then(|value| {
                Self::chunk_btree_checked_usize_add(value, addr_bytes, "chunk B-tree node size")
            })
    }
}

#[cfg(test)]
mod tests {

    use super::MutableFile;

    #[test]
    fn chunk_btree_key_size_rejects_dimension_overflow() {
        let err = MutableFile::chunk_btree_key_size(usize::MAX).unwrap_err();
        assert!(err.to_string().contains("chunk B-tree key size"));
    }

    #[test]
    fn chunk_btree_child_key_count_rejects_dimension_overflow() {
        let err = MutableFile::chunk_btree_checked_usize_add(
            usize::MAX,
            1,
            "chunk B-tree child key coordinate count",
        )
        .unwrap_err();
        assert!(err.to_string().contains("child key coordinate count"));
    }
}
