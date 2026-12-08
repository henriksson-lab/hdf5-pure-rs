use std::cmp::Ordering;
use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::object_header::{ObjectHeader, MSG_BTREE_K, MSG_LAYOUT};
use crate::io::reader::{is_undef_addr, HdfReader};

use super::chunk_implicit::visit_new_chunks;
use super::MutableFile;

#[derive(Debug, Clone)]
struct ChunkBTreeEntry {
    coords: Vec<u64>,
    chunk_size: u32,
    filter_mask: u32,
    child_addr: u64,
}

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
    chunk_count: usize,
    node_size: usize,
    node_count: usize,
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
        let chunk_count = chunk_counts.iter().try_fold(1usize, |total, &count| {
            total
                .checked_mul(Self::u64_to_usize(count, "v1 B-tree chunk count")?)
                .ok_or_else(|| Error::InvalidFormat("v1 B-tree chunk count overflow".into()))
        })?;
        let leaf_count = chunk_count.div_ceil(node_capacity);
        if leaf_count > node_capacity {
            return Err(Error::Unsupported(
                "resize cannot initialize a v1 chunk B-tree beyond a two-level root".into(),
            ));
        }
        if let Some((&count, &dim)) = chunk_counts.last().zip(chunk_dims.last()) {
            count.checked_mul(dim).ok_or_else(|| {
                Error::InvalidFormat("v1 B-tree upper bound coordinate overflow".into())
            })?;
        }
        let node_count = if leaf_count > 1 { leaf_count + 1 } else { 1 };
        let node_size = Self::chunk_btree_node_size(chunk_dims.len(), sa, node_capacity)?;
        self.validate_new_btree_v1_append(node_size, node_count)?;
        Ok(NewBTreeV1ChunkIndex {
            layout_addr_position,
            layout_checksum: location.v2_checksum,
            element_size: info.datatype.size,
            chunk_count,
            node_size,
            node_count,
        })
    }

    pub(super) fn allocate_new_btree_v1_for_resize(
        &mut self,
        index: NewBTreeV1ChunkIndex,
        old_counts: &[u64],
        new_counts: &[u64],
        chunk_dims: &[u64],
        mut allocate_chunk: impl FnMut(&mut Self, &[u64], usize) -> Result<(u64, u64)>,
    ) -> Result<()> {
        let sa = usize::from(self.superblock.sizeof_addr);
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(index.chunk_count)
            .map_err(|err| {
                Error::InvalidFormat(format!("v1 B-tree chunk record allocation failed: {err}"))
            })?;
        visit_new_chunks(old_counts, new_counts, chunk_dims, |offset| {
            let (addr, size) = allocate_chunk(self, offset, 4)?;
            entries.push(ChunkBTreeEntry {
                coords: offset.to_vec(),
                chunk_size: Self::u64_to_u32(size, "v1 B-tree chunk size")?,
                filter_mask: 0,
                child_addr: addr,
            });
            Ok(())
        })?;
        entries.sort_unstable_by(|left, right| left.coords.cmp(&right.coords));
        self.validate_new_btree_v1_append(index.node_size, index.node_count)?;
        let physical_root = self.append_aligned_zeros(index.node_size, 8)?;
        let root_addr = self.logical_addr_from_physical(physical_root, "v1 B-tree root address")?;
        self.rebuild_chunk_btree_from_entries(
            root_addr,
            entries,
            chunk_dims,
            index.element_size,
            sa,
        )?;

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

    fn validate_new_btree_v1_append(&mut self, node_size: usize, node_count: usize) -> Result<()> {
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

    fn chunk_btree_node_capacity(&self) -> Result<usize> {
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

    pub(super) fn rewrite_leaf_chunk_btree(
        &mut self,
        btree_addr: u64,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_size: u32,
        chunk_addr: u64,
        element_size: u32,
    ) -> Result<()> {
        let ndims = chunk_coords.len();
        let sa = usize::from(self.superblock.sizeof_addr);
        let node_capacity = self.chunk_btree_node_capacity()?;

        let mut guard = self.inner.lock();
        let (level, entries_used) =
            Self::read_chunk_btree_node_header(&mut guard.reader, btree_addr, node_capacity, None)?;
        if level != 0 {
            let existing_entry_pos = Self::locate_chunk_btree_entry_position(
                &mut guard.reader,
                btree_addr,
                ndims,
                sa,
                chunk_coords,
                node_capacity,
                Some(level),
            )?;
            drop(guard);
            if let Some(entry_pos) = existing_entry_pos {
                self.write_btree_entry(entry_pos, chunk_coords, chunk_size, chunk_addr, sa)?;
                return Ok(());
            }

            let mut entries = self.collect_chunk_btree_entries(btree_addr, ndims)?;
            match Self::find_chunk_btree_entry_index(&entries, chunk_coords) {
                Ok(index) => {
                    let entry = &mut entries[index];
                    entry.chunk_size = chunk_size;
                    entry.filter_mask = 0;
                    entry.child_addr = chunk_addr;
                }
                Err(index) => entries.insert(
                    index,
                    ChunkBTreeEntry {
                        coords: chunk_coords.to_vec(),
                        chunk_size,
                        filter_mask: 0,
                        child_addr: chunk_addr,
                    },
                ),
            }
            self.rebuild_chunk_btree_from_entries(
                btree_addr,
                entries,
                chunk_dims,
                element_size,
                sa,
            )?;
            return Ok(());
        }
        let existing_entry_pos = Self::locate_chunk_btree_leaf_entry_position(
            &mut guard.reader,
            btree_addr,
            ndims,
            entries_used,
            sa,
            chunk_coords,
        )?;
        if let Some(entry_pos) = existing_entry_pos {
            drop(guard);
            self.write_btree_entry(entry_pos, chunk_coords, chunk_size, chunk_addr, sa)?;
            return Ok(());
        }
        let mut entries = Self::read_chunk_btree_leaf_entries(
            &mut guard.reader,
            btree_addr,
            ndims,
            entries_used,
            sa,
        )?;
        let entry_lookup = Self::find_chunk_btree_entry_index(&entries, chunk_coords);
        drop(guard);

        match entry_lookup {
            Ok(entry_idx) => {
                let (entries_start, entry_size) =
                    Self::chunk_btree_leaf_layout(btree_addr, ndims, sa)?;
                let entry_pos = Self::chunk_btree_entry_pos(entries_start, entry_idx, entry_size)?;
                self.write_btree_entry(entry_pos, chunk_coords, chunk_size, chunk_addr, sa)?;
                Ok(())
            }
            Err(insert_idx) if entries_used < node_capacity => {
                entries.insert(
                    insert_idx,
                    ChunkBTreeEntry {
                        coords: chunk_coords.to_vec(),
                        chunk_size,
                        filter_mask: 0,
                        child_addr: chunk_addr,
                    },
                );
                self.write_chunk_btree_node(btree_addr, 0, &entries, chunk_dims, element_size, sa)?;
                Ok(())
            }
            Err(insert_idx) => {
                entries.insert(
                    insert_idx,
                    ChunkBTreeEntry {
                        coords: chunk_coords.to_vec(),
                        chunk_size,
                        filter_mask: 0,
                        child_addr: chunk_addr,
                    },
                );
                self.rebuild_chunk_btree_from_entries(
                    btree_addr,
                    entries,
                    chunk_dims,
                    element_size,
                    sa,
                )?;
                Ok(())
            }
        }
    }

    pub(super) fn validate_btree_v1_chunk_mutation(
        &self,
        btree_addr: u64,
        chunk_coords: &[u64],
    ) -> Result<()> {
        let node_capacity = self.chunk_btree_node_capacity()?;
        let ndims = chunk_coords.len();
        let sa = usize::from(self.superblock.sizeof_addr);
        let mut guard = self.inner.lock();
        let reader = &mut guard.reader;
        let (level, entries_used) =
            Self::read_chunk_btree_node_header(reader, btree_addr, node_capacity, None)?;
        if level == 0
            || (level == 1 && entries_used < node_capacity)
            || Self::locate_chunk_btree_entry_position(
                reader,
                btree_addr,
                ndims,
                sa,
                chunk_coords,
                node_capacity,
                Some(level),
            )?
            .is_some()
        {
            return Ok(());
        }
        if level > 1 {
            return Err(Error::Unsupported(
                "write_chunk cannot insert into v1 chunk B-trees deeper than two levels".into(),
            ));
        }
        // A two-level tree is at its limit only when the root and every leaf
        // are full. Read leaf headers without allocating or decoding records.
        let (entries_start, entry_size) = Self::chunk_btree_leaf_layout(btree_addr, ndims, sa)?;
        let key_size = Self::chunk_btree_u64_from_usize(
            Self::chunk_btree_key_size(ndims)?,
            "chunk B-tree key size",
        )?;
        for i in 0..entries_used {
            let entry_pos = Self::chunk_btree_entry_pos(entries_start, i, entry_size)?;
            let addr_pos = Self::chunk_btree_checked_u64_add(
                entry_pos,
                key_size,
                "chunk B-tree child address",
            )?;
            reader.seek(addr_pos)?;
            let child_addr = reader.read_addr()?;
            let (_, child_entries) =
                Self::read_chunk_btree_node_header(reader, child_addr, node_capacity, Some(0))?;
            if child_entries < node_capacity {
                return Ok(());
            }
        }
        Err(Error::Unsupported(
            "write_chunk cannot grow v1 chunk B-tree beyond a two-level root".into(),
        ))
    }

    fn find_chunk_btree_entry_index(
        entries: &[ChunkBTreeEntry],
        chunk_coords: &[u64],
    ) -> std::result::Result<usize, usize> {
        entries.binary_search_by(|entry| entry.coords.as_slice().cmp(chunk_coords))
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

    fn locate_chunk_btree_entry_position<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        node_addr: u64,
        ndims: usize,
        sizeof_addr: usize,
        chunk_coords: &[u64],
        node_capacity: usize,
        expected_level: Option<u8>,
    ) -> Result<Option<u64>> {
        let (level, entries_used) =
            Self::read_chunk_btree_node_header(reader, node_addr, node_capacity, expected_level)?;
        if level == 0 {
            return Self::locate_chunk_btree_leaf_entry_position(
                reader,
                node_addr,
                ndims,
                entries_used,
                sizeof_addr,
                chunk_coords,
            );
        }

        let mut child_addr = None;
        for _ in 0..entries_used {
            let _chunk_size = reader.read_u32()?;
            let _filter_mask = reader.read_u32()?;
            let key_order = Self::read_chunk_btree_coords_cmp(reader, ndims, chunk_coords)?;
            let _extra = reader.read_u64()?;
            let entry_child_addr = reader.read_addr()?;
            if key_order != Ordering::Greater {
                child_addr = Some(entry_child_addr);
            }
        }

        let Some(child_addr) = child_addr else {
            return Ok(None);
        };
        if crate::io::reader::is_undef_addr(child_addr) {
            return Err(Error::InvalidFormat(
                "chunk B-tree child address is undefined".into(),
            ));
        }
        Self::locate_chunk_btree_entry_position(
            reader,
            child_addr,
            ndims,
            sizeof_addr,
            chunk_coords,
            node_capacity,
            Some(level - 1),
        )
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

    fn chunk_btree_u64_from_usize(value: usize, context: &str) -> Result<u64> {
        u64::try_from(value)
            .map_err(|_| Error::InvalidFormat(format!("{context} does not fit in u64")))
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

    fn chunk_btree_leaf_layout(
        node_addr: u64,
        ndims: usize,
        sizeof_addr: usize,
    ) -> Result<(u64, usize)> {
        let key_size = Self::chunk_btree_key_size(ndims)?;
        let entry_size =
            Self::chunk_btree_checked_usize_add(key_size, sizeof_addr, "chunk B-tree entry size")?;
        let header_size = Self::chunk_btree_header_size(sizeof_addr)?;
        let entries_start = Self::chunk_btree_checked_u64_add(
            node_addr,
            Self::chunk_btree_u64_from_usize(header_size, "chunk B-tree node header size")?,
            "chunk B-tree entries start",
        )?;
        Ok((entries_start, entry_size))
    }

    fn chunk_btree_entry_pos(
        entries_start: u64,
        entry_idx: usize,
        entry_size: usize,
    ) -> Result<u64> {
        let entry_offset = Self::chunk_btree_checked_usize_mul(
            entry_idx,
            entry_size,
            "chunk B-tree entry offset",
        )?;
        Self::chunk_btree_checked_u64_add(
            entries_start,
            Self::chunk_btree_u64_from_usize(entry_offset, "chunk B-tree entry offset")?,
            "chunk B-tree entry position",
        )
    }

    fn read_chunk_btree_leaf_entries<R: std::io::Read + Seek>(
        reader: &mut HdfReader<R>,
        node_addr: u64,
        ndims: usize,
        entries_used: usize,
        sizeof_addr: usize,
    ) -> Result<Vec<ChunkBTreeEntry>> {
        let (entries_start, entry_size) =
            Self::chunk_btree_leaf_layout(node_addr, ndims, sizeof_addr)?;
        let mut entries = Vec::with_capacity(Self::chunk_btree_checked_usize_add(
            entries_used,
            1,
            "chunk B-tree entries",
        )?);
        for entry_idx in 0..entries_used {
            let key_pos = Self::chunk_btree_entry_pos(entries_start, entry_idx, entry_size)?;
            reader.seek(key_pos)?;
            let chunk_size = reader.read_u32()?;
            let filter_mask = reader.read_u32()?;
            let mut coords = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                coords.push(reader.read_u64()?);
            }
            let _extra = reader.read_u64()?;
            let child_addr = reader.read_addr()?;
            entries.push(ChunkBTreeEntry {
                coords,
                chunk_size,
                filter_mask,
                child_addr,
            });
        }
        Ok(entries)
    }

    fn read_chunk_btree_coords_cmp<R: std::io::Read + Seek>(
        reader: &mut HdfReader<R>,
        ndims: usize,
        chunk_coords: &[u64],
    ) -> Result<Ordering> {
        let mut ordering = Ordering::Equal;
        for dim_idx in 0..ndims {
            let coord = reader.read_u64()?;
            if ordering == Ordering::Equal {
                ordering = match chunk_coords.get(dim_idx) {
                    Some(target) => coord.cmp(target),
                    None => Ordering::Greater,
                };
            }
        }
        if ordering == Ordering::Equal && chunk_coords.len() > ndims {
            Ok(Ordering::Less)
        } else {
            Ok(ordering)
        }
    }

    fn locate_chunk_btree_leaf_entry_position<R: std::io::Read + Seek>(
        reader: &mut HdfReader<R>,
        node_addr: u64,
        ndims: usize,
        entries_used: usize,
        sizeof_addr: usize,
        chunk_coords: &[u64],
    ) -> Result<Option<u64>> {
        let (entries_start, entry_size) =
            Self::chunk_btree_leaf_layout(node_addr, ndims, sizeof_addr)?;
        for entry_idx in 0..entries_used {
            let key_pos = Self::chunk_btree_entry_pos(entries_start, entry_idx, entry_size)?;
            reader.seek(key_pos)?;
            let _chunk_size = reader.read_u32()?;
            let _filter_mask = reader.read_u32()?;
            let matches =
                Self::read_chunk_btree_coords_cmp(reader, ndims, chunk_coords)? == Ordering::Equal;
            let _extra = reader.read_u64()?;
            let _child_addr = reader.read_addr()?;
            if matches {
                return Ok(Some(key_pos));
            }
        }
        Ok(None)
    }

    fn collect_chunk_btree_entries(
        &mut self,
        node_addr: u64,
        ndims: usize,
    ) -> Result<Vec<ChunkBTreeEntry>> {
        let node_capacity = self.chunk_btree_node_capacity()?;
        let mut guard = self.inner.lock();
        Self::collect_chunk_btree_entries_with_reader(
            &mut guard.reader,
            node_addr,
            ndims,
            node_capacity,
            None,
        )
    }

    fn collect_chunk_btree_entries_with_reader<R: std::io::Read + Seek>(
        reader: &mut HdfReader<R>,
        node_addr: u64,
        ndims: usize,
        node_capacity: usize,
        expected_level: Option<u8>,
    ) -> Result<Vec<ChunkBTreeEntry>> {
        let (level, entries_used) =
            Self::read_chunk_btree_node_header(reader, node_addr, node_capacity, expected_level)?;
        if level == 0 {
            let mut entries = Vec::with_capacity(entries_used);
            for _ in 0..entries_used {
                let chunk_size = reader.read_u32()?;
                let filter_mask = reader.read_u32()?;
                let mut coords = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    coords.push(reader.read_u64()?);
                }
                let _extra = reader.read_u64()?;
                let child_addr = reader.read_addr()?;
                entries.push(ChunkBTreeEntry {
                    coords,
                    chunk_size,
                    filter_mask,
                    child_addr,
                });
            }
            Ok(entries)
        } else {
            if level > 1 {
                return Err(Error::Unsupported(
                    "write_chunk cannot collect v1 chunk B-trees deeper than two levels".into(),
                ));
            }
            let mut entries = Vec::new();
            for _ in 0..entries_used {
                let _chunk_size = reader.read_u32()?;
                let _filter_mask = reader.read_u32()?;
                let key_words = Self::chunk_btree_checked_usize_add(
                    ndims,
                    1,
                    "chunk B-tree child key coordinate count",
                )?;
                for _ in 0..key_words {
                    let _ = reader.read_u64()?;
                }
                let child_addr = reader.read_addr()?;
                if crate::io::reader::is_undef_addr(child_addr) {
                    return Err(Error::InvalidFormat(
                        "chunk B-tree child address is undefined".into(),
                    ));
                }
                let next_entry_pos = reader.position()?;
                let child_entries = Self::collect_chunk_btree_entries_with_reader(
                    reader,
                    child_addr,
                    ndims,
                    node_capacity,
                    Some(level - 1),
                )?;
                let new_len = Self::chunk_btree_checked_usize_add(
                    entries.len(),
                    child_entries.len(),
                    "chunk B-tree collected entry count",
                )?;
                if new_len > node_capacity * node_capacity {
                    return Err(Error::Unsupported(
                        "write_chunk cannot collect v1 chunk B-trees beyond a two-level root"
                            .into(),
                    ));
                }
                entries.reserve(child_entries.len());
                entries.extend(child_entries);
                reader.seek(next_entry_pos)?;
            }
            Ok(entries)
        }
    }

    fn rebuild_chunk_btree_from_entries(
        &mut self,
        root_addr: u64,
        mut entries: Vec<ChunkBTreeEntry>,
        chunk_dims: &[u64],
        element_size: u32,
        sizeof_addr: usize,
    ) -> Result<()> {
        let ndims = entries
            .first()
            .map(|entry| entry.coords.len())
            .ok_or_else(|| Error::InvalidFormat("cannot rebuild empty chunk B-tree".into()))?;
        let node_capacity = self.chunk_btree_node_capacity()?;
        let node_size = Self::chunk_btree_node_size(ndims, sizeof_addr, node_capacity)?;

        if entries.len() <= node_capacity {
            let mut scratch = Vec::new();
            let final_key_coords = Self::chunk_btree_upper_bound_coords(
                &entries,
                chunk_dims,
                "chunk B-tree node key",
            )?;
            self.write_chunk_btree_node_with_buf(
                root_addr,
                0,
                &entries,
                &final_key_coords,
                element_size,
                sizeof_addr,
                &mut scratch,
            )?;
            return Ok(());
        }

        let leaf_count = entries.len().div_ceil(node_capacity);
        if leaf_count > node_capacity {
            return Err(Error::Unsupported(
                "write_chunk cannot grow v1 chunk B-tree beyond a two-level root".into(),
            ));
        }

        let base_leaf_entries = entries.len() / leaf_count;
        let extra_leaf_entries = entries.len() % leaf_count;
        let root_final_key =
            Self::chunk_btree_upper_bound_coords(&entries, chunk_dims, "chunk B-tree root key")?;
        let mut root_entries = Vec::with_capacity(leaf_count);
        let mut scratch = Vec::new();
        let mut start = 0;
        for leaf_idx in 0..leaf_count {
            let count = base_leaf_entries + usize::from(leaf_idx < extra_leaf_entries);
            let end = Self::chunk_btree_checked_usize_add(
                start,
                count,
                "chunk B-tree rebuilt leaf range",
            )?;
            let leaf_entries = entries.get_mut(start..end).ok_or_else(|| {
                Error::InvalidFormat("chunk B-tree rebuilt leaf range is out of bounds".into())
            })?;
            let leaf_final_key = Self::chunk_btree_upper_bound_coords(
                leaf_entries,
                chunk_dims,
                "chunk B-tree leaf key",
            )?;
            let leaf_physical_addr = self.append_aligned_zeros(node_size, 8)?;
            let leaf_addr =
                self.logical_addr_from_physical(leaf_physical_addr, "chunk B-tree leaf address")?;
            self.write_chunk_btree_node_with_buf(
                leaf_addr,
                0,
                leaf_entries,
                &leaf_final_key,
                element_size,
                sizeof_addr,
                &mut scratch,
            )?;
            let coords = std::mem::take(&mut leaf_entries[0].coords);
            root_entries.push(ChunkBTreeEntry {
                coords,
                chunk_size: leaf_entries[0].chunk_size,
                filter_mask: leaf_entries[0].filter_mask,
                child_addr: leaf_addr,
            });
            start = end;
        }
        self.write_chunk_btree_node_with_buf(
            root_addr,
            1,
            &root_entries,
            &root_final_key,
            element_size,
            sizeof_addr,
            &mut scratch,
        )?;

        Ok(())
    }

    fn chunk_btree_node_size(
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

    /// Pure encoder for a v1 chunk-index B-tree node (TREE magic, header,
    /// up to 2*K (key, child) pairs, trailing key, zero-padded to
    /// `chunk_btree_node_size`). Mirrors libhdf5's `H5B__cache_serialize`
    /// for chunk-index B-trees.
    fn encode_chunk_btree_node_into(
        &self,
        level: u8,
        entries: &[ChunkBTreeEntry],
        final_key_coords: &[u64],
        element_size: u32,
        sizeof_addr: usize,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let node_capacity = self.chunk_btree_node_capacity()?;
        if entries.len() > node_capacity {
            return Err(Error::InvalidFormat(
                "chunk B-tree node entry count exceeds v1 node capacity".into(),
            ));
        }
        let ndims = entries
            .first()
            .map(|entry| entry.coords.len())
            .ok_or_else(|| Error::InvalidFormat("cannot write empty chunk B-tree node".into()))?;
        let node_size = Self::chunk_btree_node_size(ndims, sizeof_addr, node_capacity)?;
        buf.clear();
        buf.reserve(node_size);
        buf.extend_from_slice(b"TREE");
        buf.push(1);
        buf.push(level);
        buf.extend_from_slice(
            &Self::usize_to_u16(entries.len(), "chunk B-tree entry count")?.to_le_bytes(),
        );
        let mut addr_buf = [0u8; 8];
        let undef = Self::undefined_addr_bytes_into(
            &mut addr_buf,
            sizeof_addr,
            "chunk B-tree sibling address",
        )?;
        buf.extend_from_slice(undef);
        buf.extend_from_slice(undef);

        for entry in entries {
            buf.extend_from_slice(&entry.chunk_size.to_le_bytes());
            buf.extend_from_slice(&entry.filter_mask.to_le_bytes());
            for &coord in &entry.coords {
                buf.extend_from_slice(&coord.to_le_bytes());
            }
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(Self::encode_uint_le_into(
                entry.child_addr,
                &mut addr_buf,
                sizeof_addr,
                "chunk B-tree child address",
            )?);
        }

        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        if final_key_coords.len() != ndims {
            return Err(Error::InvalidFormat(
                "chunk B-tree final key rank does not match entries".into(),
            ));
        }
        for &coord in final_key_coords {
            buf.extend_from_slice(&coord.to_le_bytes());
        }
        buf.extend_from_slice(&u64::from(element_size).to_le_bytes());
        buf.resize(node_size, 0);
        Ok(())
    }

    fn encode_chunk_btree_node(
        &self,
        level: u8,
        entries: &[ChunkBTreeEntry],
        final_key_coords: &[u64],
        element_size: u32,
        sizeof_addr: usize,
    ) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.encode_chunk_btree_node_into(
            level,
            entries,
            final_key_coords,
            element_size,
            sizeof_addr,
            &mut buf,
        )?;
        Ok(buf)
    }

    /// Encode + write a v1 chunk-index B-tree node.
    fn write_chunk_btree_node(
        &mut self,
        pos: u64,
        level: u8,
        entries: &[ChunkBTreeEntry],
        chunk_dims: &[u64],
        element_size: u32,
        sizeof_addr: usize,
    ) -> Result<()> {
        let final_key_coords =
            Self::chunk_btree_upper_bound_coords(entries, chunk_dims, "chunk B-tree node key")?;
        let buf = self.encode_chunk_btree_node(
            level,
            entries,
            &final_key_coords,
            element_size,
            sizeof_addr,
        )?;
        let pos = self.physical_addr(pos, "chunk B-tree node")?;
        self.write_handle.seek(SeekFrom::Start(pos))?;
        self.write_handle.write_all(&buf)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_chunk_btree_node_with_buf(
        &mut self,
        pos: u64,
        level: u8,
        entries: &[ChunkBTreeEntry],
        final_key_coords: &[u64],
        element_size: u32,
        sizeof_addr: usize,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        self.encode_chunk_btree_node_into(
            level,
            entries,
            final_key_coords,
            element_size,
            sizeof_addr,
            buf,
        )?;
        let pos = self.physical_addr(pos, "chunk B-tree node")?;
        self.write_handle.seek(SeekFrom::Start(pos))?;
        self.write_handle.write_all(buf)?;
        Ok(())
    }

    fn write_btree_entry(
        &mut self,
        pos: u64,
        chunk_coords: &[u64],
        chunk_size: u32,
        chunk_addr: u64,
        sizeof_addr: usize,
    ) -> Result<()> {
        let pos = self.physical_addr(pos, "chunk B-tree entry")?;
        self.write_handle.seek(SeekFrom::Start(pos))?;
        self.write_handle.write_all(&chunk_size.to_le_bytes())?;
        self.write_handle.write_all(&0u32.to_le_bytes())?;
        for &coord in chunk_coords {
            self.write_handle.write_all(&coord.to_le_bytes())?;
        }
        self.write_handle.write_all(&0u64.to_le_bytes())?;
        let mut addr_buf = [0u8; 8];
        let addr_bytes = Self::encode_uint_le_into(
            chunk_addr,
            &mut addr_buf,
            sizeof_addr,
            "chunk B-tree child address",
        )?;
        self.write_handle.write_all(addr_bytes)?;

        Ok(())
    }

    fn chunk_btree_upper_bound_coords(
        entries: &[ChunkBTreeEntry],
        chunk_dims: &[u64],
        context: &str,
    ) -> Result<Vec<u64>> {
        let last = entries
            .last()
            .ok_or_else(|| Error::InvalidFormat(format!("{context} cannot be empty")))?;
        if last.coords.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(format!(
                "{context} rank {} does not match chunk rank {}",
                last.coords.len(),
                chunk_dims.len()
            )));
        }
        let mut upper = last.coords.clone();
        if let Some((coord, dim)) = upper.last_mut().zip(chunk_dims.last()) {
            *coord = coord
                .checked_add(*dim)
                .ok_or_else(|| Error::InvalidFormat(format!("{context} coordinate overflow")))?;
        }
        Ok(upper)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::io::HdfReader;

    use super::MutableFile;

    #[test]
    fn chunk_btree_key_size_rejects_dimension_overflow() {
        let err = MutableFile::chunk_btree_key_size(usize::MAX).unwrap_err();
        assert!(err.to_string().contains("chunk B-tree key size"));
    }

    #[test]
    fn chunk_btree_leaf_layout_rejects_address_overflow() {
        let err = MutableFile::chunk_btree_leaf_layout(u64::MAX, 1, 8).unwrap_err();
        assert!(err.to_string().contains("entries start"));
    }

    #[test]
    fn chunk_btree_entry_pos_rejects_offset_overflow() {
        let err = MutableFile::chunk_btree_entry_pos(0, usize::MAX, 2).unwrap_err();
        assert!(err.to_string().contains("entry offset"));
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

    #[test]
    fn chunk_btree_collect_rejects_child_level_mismatch() {
        fn leaf_node(level: u8, addr: u64) -> Vec<u8> {
            let mut node = Vec::new();
            node.extend_from_slice(b"TREE");
            node.push(1);
            node.push(level);
            node.extend_from_slice(&1u16.to_le_bytes());
            node.extend_from_slice(&u64::MAX.to_le_bytes());
            node.extend_from_slice(&u64::MAX.to_le_bytes());
            node.extend_from_slice(&16u32.to_le_bytes());
            node.extend_from_slice(&0u32.to_le_bytes());
            node.extend_from_slice(&0u64.to_le_bytes());
            node.extend_from_slice(&0u64.to_le_bytes());
            node.extend_from_slice(&addr.to_le_bytes());
            node.extend_from_slice(&0u32.to_le_bytes());
            node.extend_from_slice(&0u32.to_le_bytes());
            node.extend_from_slice(&0u64.to_le_bytes());
            node.extend_from_slice(&0u64.to_le_bytes());
            node
        }

        let mut root = Vec::new();
        root.extend_from_slice(b"TREE");
        root.push(1);
        root.push(1);
        root.extend_from_slice(&1u16.to_le_bytes());
        root.extend_from_slice(&u64::MAX.to_le_bytes());
        root.extend_from_slice(&u64::MAX.to_le_bytes());
        root.extend_from_slice(&0u32.to_le_bytes());
        root.extend_from_slice(&0u32.to_le_bytes());
        root.extend_from_slice(&0u64.to_le_bytes());
        root.extend_from_slice(&0u64.to_le_bytes());
        root.extend_from_slice(&128u64.to_le_bytes());
        root.extend_from_slice(&0u32.to_le_bytes());
        root.extend_from_slice(&0u32.to_le_bytes());
        root.extend_from_slice(&0u64.to_le_bytes());
        root.extend_from_slice(&0u64.to_le_bytes());

        let mut file = root;
        file.resize(128, 0);
        file.extend_from_slice(&leaf_node(1, 256)); // should be level 0 under root level 1.

        let mut reader = HdfReader::new(Cursor::new(file));
        reader.set_sizeof_addr(8);
        let err = MutableFile::collect_chunk_btree_entries_with_reader(&mut reader, 0, 1, 64, None)
            .expect_err("child level mismatch should fail");
        assert!(err.to_string().contains("child level"));
    }
}
