use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::str;

use super::MutableFile;
use crate::engine::writer::{validate_link_value, DatasetSpec, FillValueSpec};
use crate::error::{Error, Result};
use crate::format::btree_v2::BTreeV2Header;
use crate::format::checksum::checksum_metadata;
use crate::format::fractal_heap::FractalHeapHeader;
use crate::format::messages::link::{LinkMessage, LinkType};
use crate::format::messages::link_info::LinkInfoMessage;
use crate::format::object_header::{
    self, ObjectHeader, ObjectHeaderMessageLocation, ObjectHeaderMessageRef,
    ObjectRefcountLocation, V2ObjectHeaderProperties, HDR_ATTR_CRT_ORDER_TRACKED,
    HDR_ATTR_STORE_PHASE_CHANGE, HDR_CHUNK0_SIZE_MASK, HDR_STORE_TIMES,
};
use crate::format::superblock::Superblock;

const OBJECT_HEADER_CHUNK_DATA_LIMIT: usize = 128 * 1024;
const MAX_DATASPACE_RANK: usize = 32;

#[derive(Debug)]
struct CompactLinkMessageLocation {
    message: ObjectHeaderMessageLocation,
    raw_data: Vec<u8>,
    name_size: usize,
    link_type: LinkType,
    hard_link_addr: Option<u64>,
}

pub(super) struct ObjectRefcountDecrement {
    value_pos: u64,
    new_refcount: u32,
    checksum: Option<(u64, usize)>,
}

#[derive(Debug)]
struct DenseLinkLocation {
    btree_header_addr: u64,
    heap: FractalHeapHeader,
    btree: BTreeV2Header,
    creation_order_indexed: bool,
    leaf_records: Vec<u8>,
    record_names: Vec<String>,
    record_index: usize,
    direct_block_addr: u64,
    direct_block_size: u64,
    object_offset: u64,
    raw_data: Vec<u8>,
}

#[derive(Debug)]
enum ParentChainLinkStorage {
    Compact,
    Dense,
}

#[derive(Debug)]
struct ParentChainLink {
    ancestor_addr: u64,
    link_name: String,
    child_addr: u64,
    storage: ParentChainLinkStorage,
}

impl MutableFile {
    /// Create a child group by updating compact v2/v3 metadata.
    pub fn create_root_group_link(&mut self, name: &str) -> Result<()> {
        self.create_compact_group_link("/", name)
    }

    pub fn create_compact_group_link(&mut self, parent_path: &str, name: &str) -> Result<()> {
        validate_direct_child_link_name(name)?;
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "group creation in existing files requires a v2/v3 superblock".into(),
            ));
        }

        let mut link_info = vec![0, 0];
        link_info.resize(2 + 2 * usize::from(self.superblock.sizeof_addr), 0xff);
        let child_messages = [
            OwnedObjectHeaderMessage {
                msg_type: object_header::MSG_LINK_INFO,
                flags: 0,
                creation_index: None,
                data: link_info,
            },
            OwnedObjectHeaderMessage {
                msg_type: object_header::MSG_GROUP_INFO,
                flags: 0,
                creation_index: None,
                data: vec![0, 0],
            },
        ];
        let mut eof = self.write_handle.metadata()?.len();
        let mut writes = Vec::new();
        let child_addr = self.plan_v2_appended_object_header(
            &child_messages,
            V2ObjectHeaderProperties::default(),
            &mut eof,
            &mut writes,
        )?;
        let link = encode_hard_link_message(name, child_addr, self.superblock.sizeof_addr)?;
        self.append_or_rebuild_parent_link(parent_path, name, "group creation", link, eof, writes)
    }

    /// Create a soft link in the root group of an existing compact v2/v3 file.
    pub fn create_root_soft_link(&mut self, name: &str, target_path: &str) -> Result<()> {
        self.create_compact_soft_link("/", name, target_path)
    }

    pub fn create_compact_soft_link(
        &mut self,
        parent_path: &str,
        name: &str,
        target_path: &str,
    ) -> Result<()> {
        validate_direct_child_link_name(name)?;
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "soft-link creation in existing files requires a v2/v3 superblock".into(),
            ));
        }

        let link = encode_soft_link_message(name, target_path)?;
        self.append_compact_parent_link(parent_path, name, "soft-link creation", link)
    }

    /// Create an external link in the root group of an existing compact v2/v3 file.
    pub fn create_root_external_link(
        &mut self,
        name: &str,
        filename: &str,
        object_path: &str,
    ) -> Result<()> {
        self.create_compact_external_link("/", name, filename, object_path)
    }

    pub fn create_compact_external_link(
        &mut self,
        parent_path: &str,
        name: &str,
        filename: &str,
        object_path: &str,
    ) -> Result<()> {
        validate_direct_child_link_name(name)?;
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "external-link creation in existing files requires a v2/v3 superblock".into(),
            ));
        }

        let link = encode_external_link_message(name, filename, object_path)?;
        self.append_compact_parent_link(parent_path, name, "external-link creation", link)
    }

    /// Create a hard link in the root group of an existing compact v2/v3 file.
    pub fn create_root_hard_link(&mut self, name: &str, target_addr: u64) -> Result<()> {
        self.create_compact_hard_link("/", name, target_addr)
    }

    pub fn create_compact_hard_link(
        &mut self,
        parent_path: &str,
        name: &str,
        target_addr: u64,
    ) -> Result<()> {
        self.create_hard_link_staged(parent_path, name, target_addr, None)
    }

    pub fn create_compact_hard_link_to_target_path(
        &mut self,
        parent_path: &str,
        name: &str,
        target_path: &str,
        target_addr: u64,
    ) -> Result<()> {
        split_normalized_absolute_child_path(target_path, "hard-link creation")?;
        self.create_compact_hard_link_from_path(parent_path, name, target_path, target_addr)
    }

    pub fn create_compact_same_group_hard_link(
        &mut self,
        parent_path: &str,
        name: &str,
        target_name: &str,
        target_addr: u64,
    ) -> Result<()> {
        validate_direct_child_link_name(target_name)?;
        let target_path = format!("{}/{}", parent_path.trim_end_matches('/'), target_name);
        self.create_compact_hard_link_from_path(parent_path, name, &target_path, target_addr)
    }

    pub(crate) fn create_compact_hard_link_from_path(
        &mut self,
        parent_path: &str,
        name: &str,
        target_path: &str,
        target_addr: u64,
    ) -> Result<()> {
        let file = crate::hl::file::File::from_inner(self.inner.clone());
        let (resolved_path, resolved) = file.resolve_hard_link_target(target_path)?;
        if resolved != target_addr {
            return Err(Error::InvalidFormat(format!(
                "hard-link target path '{target_path}' does not match object address {target_addr}"
            )));
        }
        self.create_hard_link_staged(parent_path, name, resolved, Some(&resolved_path))
    }

    fn create_hard_link_staged(
        &mut self,
        parent_path: &str,
        name: &str,
        source_addr: u64,
        source_path: Option<&str>,
    ) -> Result<()> {
        validate_direct_child_link_name(name)?;
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "hard-link creation in existing files requires a v2/v3 superblock".into(),
            ));
        }

        let operation = "hard-link creation";
        let dest_addr = self.compact_link_parent_addr(parent_path, operation)?;
        let (dest_properties, mut dest_messages) =
            self.messages_for_append(dest_addr, name, operation)?;
        let (source, dest) = {
            let mut guard = self.inner.lock();
            let source = ObjectHeader::read_at(&mut guard.reader, source_addr)?;
            let dest = ObjectHeader::read_at(&mut guard.reader, dest_addr)?;
            (source, dest)
        };
        let count = source
            .refcount
            .checked_add(1)
            .ok_or_else(|| Error::InvalidFormat("object refcount overflow".into()))?;
        let mut eof = self.write_handle.metadata()?.len();
        let mut writes = Vec::new();
        let mut replacements = BTreeMap::<u64, Vec<(String, u64)>>::new();
        let mut target_addr = source_addr;
        if source_addr == dest_addr {
            set_v2_refcount(&mut dest_messages, &source, count);
        } else if source.version == 1 {
            let value_addr = source_addr.checked_add(4).ok_or_else(|| {
                Error::InvalidFormat("object-header refcount offset overflow".into())
            })?;
            writes.push((
                self.physical_addr(value_addr, "object refcount")?,
                count.to_le_bytes().to_vec(),
            ));
        } else {
            let mut messages: Vec<_> = source
                .messages
                .iter()
                .map(OwnedObjectHeaderMessage::from_raw)
                .collect();
            set_v2_refcount(&mut messages, &source, count);
            match self.plan_v2_object_header_replacement(
                source_addr,
                &messages,
                &mut eof,
                &mut writes,
            ) {
                Err(Error::Unsupported(message))
                    if message == object_header::REPLACEMENT_CAPACITY_ERROR =>
                {
                    let Some(source_path) = source_path else {
                        return Err(Error::Unsupported(message));
                    };
                    // Older Rust writers can leave too little room for a
                    // continuation pointer. Relocate only a known single link.
                    if source.refcount != 1 {
                        return Err(Error::Unsupported(
                            "hard-link creation cannot relocate a shared target".into(),
                        ));
                    }
                    let (owner, link) =
                        self.compact_link_for_relocation(source_path, source_addr)?;
                    target_addr = self.plan_v2_appended_object_header(
                        &messages,
                        (&source).into(),
                        &mut eof,
                        &mut writes,
                    )?;
                    replacements
                        .entry(owner)
                        .or_default()
                        .push((link, target_addr));
                }
                result => result?,
            }
        }

        if let Some(changes) = replacements.remove(&dest_addr) {
            let (_, messages) = replace_hard_links_in_messages(
                dest_messages,
                dest_properties,
                &changes,
                self.superblock.sizeof_addr,
                operation,
            )?;
            dest_messages = messages;
        }
        dest_messages.push(OwnedObjectHeaderMessage {
            msg_type: object_header::MSG_LINK,
            flags: 0,
            creation_index: None,
            data: encode_hard_link_message(name, target_addr, self.superblock.sizeof_addr)?,
        });
        match self.plan_v2_object_header_replacement(
            dest_addr,
            &dest_messages,
            &mut eof,
            &mut writes,
        ) {
            Err(Error::Unsupported(message))
                if message == object_header::REPLACEMENT_CAPACITY_ERROR =>
            {
                if source_path.is_none() || source_addr == dest_addr {
                    return Err(Error::Unsupported(message));
                }
                if dest.refcount != 1 {
                    return Err(Error::Unsupported(
                        "hard-link creation cannot relocate a shared destination group".into(),
                    ));
                }
                let (owner, link) = self.compact_link_for_relocation(parent_path, dest_addr)?;
                let replacement = self.plan_v2_appended_object_header(
                    &dest_messages,
                    dest_properties,
                    &mut eof,
                    &mut writes,
                )?;
                replacements
                    .entry(owner)
                    .or_default()
                    .push((link, replacement));
            }
            result => result?,
        }
        for (addr, changes) in replacements {
            if addr == source_addr {
                return Err(Error::Unsupported(
                    "hard-link creation cannot relocate a child of its target".into(),
                ));
            }
            let (_, messages) =
                self.compact_messages_replacing_hard_links(addr, &changes, operation)?;
            self.plan_v2_object_header_replacement(addr, &messages, &mut eof, &mut writes)?;
        }
        self.apply_object_header_replacements(writes, eof)
    }

    fn compact_link_for_relocation(&self, path: &str, addr: u64) -> Result<(u64, String)> {
        let operation = "hard-link creation";
        let (parent, name) = split_normalized_absolute_child_path(path, operation)?;
        let parent = self.compact_link_parent_addr(parent, operation)?;
        if self.compact_hard_link_addr(parent, name, operation)? != addr {
            return Err(Error::InvalidFormat(format!(
                "hard-link path '{path}' no longer matches object address {addr}"
            )));
        }
        Ok((parent, name.to_string()))
    }

    /// Create a contiguous simple dataset in the root group of an existing compact v2/v3 file.
    pub fn create_root_contiguous_dataset(
        &mut self,
        spec: &DatasetSpec<'_>,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        self.create_compact_contiguous_dataset("/", spec, fill)
    }

    pub fn create_compact_contiguous_dataset(
        &mut self,
        parent_path: &str,
        spec: &DatasetSpec<'_>,
        fill: Option<FillValueSpec<'_>>,
    ) -> Result<u64> {
        validate_direct_child_link_name(spec.name)?;
        validate_dataset_data_len(spec)?;
        if spec.max_shape.is_some() {
            return Err(Error::Unsupported(
                "existing-file dataset creation does not support max dimensions yet".into(),
            ));
        }
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "dataset creation in existing files requires a v2/v3 superblock".into(),
            ));
        }
        // Check the parent and the name before appending anything, so a
        // refused creation leaves the file as it was.
        let parent_addr = self.compact_link_parent_addr(parent_path, "dataset creation")?;
        self.messages_for_append(parent_addr, spec.name, "dataset creation")?;

        let data_addr = if spec.data.is_empty() {
            crate::io::reader::UNDEF_ADDR
        } else {
            let physical = self.append_aligned_zeros(spec.data.len(), 8)?;
            let logical = self.logical_addr_from_physical(physical, "contiguous dataset data")?;
            self.write_handle.seek(SeekFrom::Start(physical))?;
            self.write_handle.write_all(spec.data)?;
            logical
        };
        let data_size = Self::usize_to_u64(spec.data.len(), "dataset data size")?;

        let mut dtype_bytes = Vec::new();
        spec.dtype.encode_into(&mut dtype_bytes)?;
        let mut ds_bytes = Vec::new();
        encode_dataspace_for_spec_into(&mut ds_bytes, spec)?;
        let mut fill_value_bytes = Vec::new();
        encode_fill_value_message_into(&mut fill_value_bytes, fill, spec.dtype.contains_vlen())?;
        let mut layout_bytes = Vec::new();
        encode_contiguous_layout_into(
            &mut layout_bytes,
            data_addr,
            data_size,
            self.superblock.sizeof_addr,
            self.superblock.sizeof_size,
        )?;

        let messages = [
            ObjectHeaderMessageRef {
                msg_type: object_header::MSG_DATASPACE,
                flags: 0,
                creation_index: None,
                data: &ds_bytes,
            },
            ObjectHeaderMessageRef {
                msg_type: object_header::MSG_DATATYPE,
                flags: 0,
                creation_index: None,
                data: &dtype_bytes,
            },
            ObjectHeaderMessageRef {
                msg_type: object_header::MSG_FILL_VALUE,
                flags: 0,
                creation_index: None,
                data: &fill_value_bytes,
            },
            ObjectHeaderMessageRef {
                msg_type: object_header::MSG_LAYOUT,
                flags: 0,
                creation_index: None,
                data: &layout_bytes,
            },
        ];
        let dataset_addr =
            self.append_v2_object_header(&messages, V2ObjectHeaderProperties::default())?;
        let link = encode_hard_link_message(spec.name, dataset_addr, self.superblock.sizeof_addr)?;
        self.append_compact_parent_link(parent_path, spec.name, "dataset creation", link)?;
        Ok(dataset_addr)
    }

    fn append_compact_parent_link(
        &mut self,
        parent_path: &str,
        name: &str,
        operation: &str,
        link: Vec<u8>,
    ) -> Result<()> {
        let eof = self.write_handle.metadata()?.len();
        self.append_or_rebuild_parent_link(parent_path, name, operation, link, eof, Vec::new())
    }

    fn append_or_rebuild_parent_link(
        &mut self,
        parent_path: &str,
        name: &str,
        operation: &str,
        link: Vec<u8>,
        mut eof: u64,
        mut writes: Vec<(u64, Vec<u8>)>,
    ) -> Result<()> {
        let parent_addr = self.compact_link_parent_addr(parent_path, operation)?;
        let (_, mut messages) = self.messages_for_append(parent_addr, name, operation)?;
        push_new_link_message(&mut messages, link.clone())?;
        match self.plan_v2_object_header_replacement(parent_addr, &messages, &mut eof, &mut writes)
        {
            Ok(()) => self.apply_object_header_replacements(writes, eof),
            Err(Error::Unsupported(message))
                if message == object_header::REPLACEMENT_CAPACITY_ERROR =>
            {
                let chain = self.compact_or_dense_hard_link_parent_chain(parent_path, operation)?;
                self.check_group_rebuild_refcounts(
                    chain
                        .iter()
                        .map(|link| link.ancestor_addr)
                        .chain(std::iter::once(parent_addr)),
                )?;
                if !writes.is_empty() {
                    self.apply_object_header_replacements(writes, eof)?;
                }
                self.rebuild_compact_parent_with_link(parent_path, name, operation, link)
            }
            Err(err) => Err(err),
        }
    }

    fn rebuild_compact_parent_with_link(
        &mut self,
        parent_path: &str,
        name: &str,
        operation: &str,
        link: Vec<u8>,
    ) -> Result<()> {
        let root_addr = self.superblock.root_addr;
        if parent_path == "/" {
            let (root_flags, root_messages) =
                self.messages_for_append(root_addr, name, operation)?;
            return self.append_rebuilt_root_link_message(root_messages, root_flags, link);
        }

        let parent_chain = self.compact_or_dense_hard_link_parent_chain(parent_path, operation)?;
        let old_parent_addr = parent_chain
            .last()
            .map(|link| link.child_addr)
            .ok_or_else(|| {
                Error::InvalidFormat(format!("parent group '{parent_path}' not found"))
            })?;
        let (parent_flags, mut parent_messages) =
            self.messages_for_append(old_parent_addr, name, operation)?;
        push_new_link_message(&mut parent_messages, link)?;

        let mut new_child_addr =
            self.append_owned_v2_object_header(&parent_messages, parent_flags)?;
        let mut root_update = None;
        let mut dense_update = false;
        for link in parent_chain.iter().rev() {
            match link.storage {
                ParentChainLinkStorage::Compact => {
                    let (ancestor_flags, ancestor_messages) = self
                        .compact_messages_replacing_hard_link(
                            link.ancestor_addr,
                            &link.link_name,
                            new_child_addr,
                            operation,
                        )?;
                    if link.ancestor_addr == root_addr {
                        root_update = Some((ancestor_flags, ancestor_messages));
                        break;
                    }
                    new_child_addr =
                        self.append_owned_v2_object_header(&ancestor_messages, ancestor_flags)?;
                }
                ParentChainLinkStorage::Dense => {
                    self.rewrite_dense_hard_link_addr(
                        link.ancestor_addr,
                        &link.link_name,
                        new_child_addr,
                        operation,
                    )?;
                    dense_update = true;
                    break;
                }
            }
        }
        if dense_update {
            let eof_addr = self.write_handle.seek(SeekFrom::End(0))?;
            self.rewrite_v2_v3_superblock(self.superblock.root_addr, eof_addr)?;
            self.write_handle.flush()?;
            self.reopen_reader()?;
            return Ok(());
        }
        let (root_flags, root_messages) = root_update.ok_or_else(|| {
            Error::InvalidFormat(format!(
                "parent group '{parent_path}' is not linked from the root group"
            ))
        })?;
        self.append_rebuilt_root_link_message(root_messages, root_flags, Vec::new())
    }

    fn append_rebuilt_root_link_message(
        &mut self,
        mut root_messages: Vec<OwnedObjectHeaderMessage>,
        root_flags: V2ObjectHeaderProperties,
        link: Vec<u8>,
    ) -> Result<()> {
        if !link.is_empty() {
            push_new_link_message(&mut root_messages, link)?;
        }

        let new_root_addr = self.append_owned_v2_object_header(&root_messages, root_flags)?;
        let eof_addr = self.write_handle.seek(SeekFrom::End(0))?;
        self.rewrite_v2_v3_superblock(new_root_addr, eof_addr)?;
        self.write_handle.flush()?;
        self.reopen_reader()?;
        Ok(())
    }

    /// Delete a compact link from a group.
    ///
    /// This is an in-place hdf5-metno compatibility mutation. It currently
    /// supports only v2 object headers with compact link messages.
    pub fn unlink_group_link(&mut self, group_path: &str, name: &str) -> Result<()> {
        let group = self.local_group(group_path)?;
        let location = match self.find_compact_link_in_oh(group.addr(), name, None) {
            Ok(location) => location,
            Err(Error::Unsupported(msg))
                if msg.contains("dense or creation-order indexed links") =>
            {
                return self.unlink_dense_link(group.addr(), name);
            }
            Err(err) => return Err(err),
        };
        let null_len =
            Self::encoded_object_header_nil_size(&location.message, location.raw_data.len())?;
        if location.link_type == LinkType::Hard {
            let target_addr = location.hard_link_addr.ok_or_else(|| {
                Error::InvalidFormat("hard link message is missing target address".into())
            })?;
            self.release_hard_link_target(target_addr)?;
        }
        self.remove_object_header_message(&location.message, null_len)?;
        self.write_handle.flush()?;
        self.reopen_reader()?;
        Ok(())
    }

    fn unlink_dense_link(&mut self, group_addr: u64, name: &str) -> Result<()> {
        let mut location = self.find_dense_link_location(group_addr, name, None, false)?;
        let link = compact_link_view(&location.raw_data, self.superblock.sizeof_addr)?;
        if link.link_type == LinkType::Hard {
            let target_addr = link.hard_link_addr.ok_or_else(|| {
                Error::InvalidFormat("hard link message is missing target address".into())
            })?;
            self.release_hard_link_target(target_addr)?;
        }

        let record_size = usize::from(location.btree.record_size);
        if record_size == 0 || !location.leaf_records.len().is_multiple_of(record_size) {
            return Err(Error::InvalidFormat(
                "dense link records have inconsistent sizes".into(),
            ));
        }
        let record_count = location.leaf_records.len() / record_size;
        if location.record_index >= record_count {
            return Err(Error::InvalidFormat(
                "dense link record index is invalid".into(),
            ));
        }

        let object_addr = location
            .direct_block_addr
            .checked_add(location.object_offset)
            .ok_or_else(|| Error::InvalidFormat("dense link object address overflow".into()))?;
        let tombstone = vec![0u8; location.raw_data.len()];
        let object_pos = self.physical_addr(object_addr, "dense link object")?;
        self.write_handle.seek(SeekFrom::Start(object_pos))?;
        self.write_handle.write_all(&tombstone)?;

        let record_start = location
            .record_index
            .checked_mul(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        let record_end = record_start
            .checked_add(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        location.leaf_records.drain(record_start..record_end);

        self.rewrite_dense_link_direct_block_checksum(
            &location.heap,
            location.direct_block_addr,
            location.direct_block_size,
            object_addr,
            &tombstone,
        )?;
        self.rewrite_dense_link_name_index(&location)?;
        self.write_handle.flush()?;
        self.reopen_reader()?;
        Ok(())
    }

    /// Rename a link in a compact or supported dense group.
    pub fn rename_group_link(
        &mut self,
        group_path: &str,
        old_name: &str,
        new_name: &str,
    ) -> Result<()> {
        // Validate up front: the same-length in-place path below used to
        // skip the check and accept "/" or NUL in the new name.
        validate_direct_child_link_name(new_name)?;
        if old_name == new_name {
            // Nothing to change, but H5Lmove still fails for a missing link.
            if !self.local_group(group_path)?.link_exists(old_name)? {
                return Err(Error::InvalidFormat(format!("link '{old_name}' not found")));
            }
            return Ok(());
        }

        let group = self.local_group(group_path)?;
        let location = match self.find_compact_link_in_oh(group.addr(), old_name, Some(new_name)) {
            Ok(location) => location,
            Err(Error::Unsupported(msg))
                if msg.contains("dense or creation-order indexed links") =>
            {
                return self.rename_dense_link(group_path, group.addr(), old_name, new_name);
            }
            Err(err) => return Err(err),
        };
        let encoded =
            encode_renamed_compact_link(&location.raw_data, new_name, self.superblock.sizeof_addr)?;
        if new_name.len() != location.name_size || encoded.len() != location.raw_data.len() {
            if self.superblock.version < 2 {
                return Err(Error::Unsupported(
                    "compact relink with changed message size requires a v2/v3 superblock".into(),
                ));
            }
            let operation = "compact relink";
            let group_addr = self.compact_link_parent_addr(group_path, operation)?;
            let messages = self.compact_messages_renaming_link(
                group_addr, old_name, new_name, &encoded, operation,
            )?;
            let mut eof = self.write_handle.metadata()?.len();
            let mut writes = Vec::new();
            self.plan_v2_object_header_replacement(group_addr, &messages, &mut eof, &mut writes)?;
            return self.apply_object_header_replacements(writes, eof);
        }

        let pos = self.physical_addr(location.message.data_offset, "link message")?;
        self.write_handle.seek(SeekFrom::Start(pos))?;
        self.write_handle.write_all(&encoded)?;
        if let Some((chunk_start, check_len)) = location.message.checksum {
            self.rewrite_oh_checksum(chunk_start, check_len)?;
        }
        self.write_handle.flush()?;
        self.reopen_reader()?;
        Ok(())
    }

    pub fn move_group_link(
        &mut self,
        source_group_path: &str,
        old_name: &str,
        dest_group_path: &str,
        new_name: &str,
    ) -> Result<()> {
        validate_direct_child_link_name(old_name)?;
        validate_direct_child_link_name(new_name)?;
        let file = crate::hl::file::File::from_inner(self.inner.clone());
        let (source_group_path, source_addr) = file.resolve_relink_parent(source_group_path)?;
        let (dest_group_path, dest_addr) = file.resolve_relink_parent(dest_group_path)?;
        if source_addr == dest_addr {
            return self.rename_group_link(&source_group_path, old_name, new_name);
        }
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "cross-group compact relink requires a v2/v3 superblock".into(),
            ));
        }

        let operation = "cross-group compact relink";
        let mut path_addrs = BTreeMap::new();
        path_addrs.insert(Vec::<String>::new(), self.superblock.root_addr);
        self.record_compact_path_addrs(&source_group_path, operation, &mut path_addrs)?;
        self.record_compact_path_addrs(&dest_group_path, operation, &mut path_addrs)?;

        let source_components =
            owned_compact_absolute_path_components(&source_group_path, operation)?;
        let dest_components = owned_compact_absolute_path_components(&dest_group_path, operation)?;
        for (components, addr) in [
            (&source_components, source_addr),
            (&dest_components, dest_addr),
        ] {
            if path_addrs.get(components) != Some(&addr) {
                return Err(Error::InvalidFormat(
                    "relink parent path does not match its resolved group address".into(),
                ));
            }
        }

        let (source_flags, source_messages, moved_link) =
            self.messages_removing_link(source_addr, old_name, new_name, operation)?;
        let (dest_flags, mut dest_messages) =
            self.messages_for_append(dest_addr, new_name, operation)?;
        dest_messages.push(OwnedObjectHeaderMessage {
            msg_type: object_header::MSG_LINK,
            flags: 0,
            creation_index: None,
            data: moved_link,
        });

        let mut eof = self.write_handle.metadata()?.len();
        let mut writes = Vec::new();
        let replacement = self
            .plan_v2_object_header_replacement(source_addr, &source_messages, &mut eof, &mut writes)
            .and_then(|()| {
                self.plan_v2_object_header_replacement(
                    dest_addr,
                    &dest_messages,
                    &mut eof,
                    &mut writes,
                )
            });
        match replacement {
            Ok(()) => return self.apply_object_header_replacements(writes, eof),
            Err(Error::Unsupported(message))
                if message == object_header::REPLACEMENT_CAPACITY_ERROR => {}
            Err(err) => return Err(err),
        }

        let mut modified = BTreeMap::new();
        self.check_group_rebuild_refcounts(path_addrs.values().copied())?;
        modified.insert(source_components, (source_flags, source_messages));
        modified.insert(dest_components, (dest_flags, dest_messages));
        self.append_rebuilt_compact_paths(modified, path_addrs, operation)
    }

    fn compact_messages_renaming_link(
        &self,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        encoded: &[u8],
        operation: &str,
    ) -> Result<Vec<OwnedObjectHeaderMessage>> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 && old_name.len() != new_name.len() {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut renamed = false;
        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == new_name {
                        return Err(Error::InvalidFormat(format!(
                            "link '{new_name}' already exists"
                        )));
                    }
                    if link.name == old_name {
                        if renamed {
                            return Err(Error::InvalidFormat(format!(
                                "link '{old_name}' appears more than once"
                            )));
                        }
                        messages.push(OwnedObjectHeaderMessage {
                            msg_type: object_header::MSG_LINK,
                            flags: msg.flags,
                            creation_index: msg.creation_index,
                            data: encoded.to_vec(),
                        });
                        renamed = true;
                    } else {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} for dense or creation-order indexed links is not implemented"
                        )));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }
        if !renamed {
            return Err(Error::InvalidFormat(format!("link '{old_name}' not found")));
        }
        Ok(messages)
    }

    fn compact_messages_from_dense_links_renaming_link(
        &self,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        encoded: &[u8],
        operation: &str,
    ) -> Result<Vec<OwnedObjectHeaderMessage>> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut renamed = false;
        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == new_name {
                        return Err(Error::InvalidFormat(format!(
                            "link '{new_name}' already exists"
                        )));
                    }
                    if link.name == old_name {
                        if renamed {
                            return Err(Error::InvalidFormat(format!(
                                "link '{old_name}' appears more than once"
                            )));
                        }
                        messages.push(OwnedObjectHeaderMessage {
                            msg_type: object_header::MSG_LINK,
                            flags: msg.flags,
                            creation_index: msg.creation_index,
                            data: encoded.to_vec(),
                        });
                        renamed = true;
                    } else {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} for creation-order indexed links is not implemented"
                        )));
                    }
                    if !link_info.has_dense_storage() {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                        continue;
                    }

                    messages.push(link_info_for_compact_storage(msg, &link_info, sizeof_addr));

                    let heap =
                        FractalHeapHeader::read_at(&mut guard.reader, link_info.fractal_heap_addr)?;
                    if heap.io_filter_len != 0 {
                        return Err(Error::Unsupported(
                            "mutating filtered dense link heaps is not implemented".into(),
                        ));
                    }
                    let btree =
                        BTreeV2Header::read_at(&mut guard.reader, link_info.name_btree_addr)?;
                    if btree.depth != 0 {
                        return Err(Error::Unsupported(
                            "mutating non-leaf dense link name indexes is not implemented".into(),
                        ));
                    }
                    let mut leaf_records = Vec::new();
                    Self::read_dense_link_leaf_records_into(
                        &mut guard.reader,
                        &btree,
                        &mut leaf_records,
                    )?;
                    let heap_id_len = usize::from(heap.heap_id_len);
                    let record_size = usize::from(btree.record_size);
                    let mut heap_cache =
                        crate::format::fractal_heap::FractalHeapManagedObjectCache::new();
                    for record in leaf_records.chunks_exact(record_size) {
                        let heap_id = checked_window(record, 4, heap_id_len, "dense link heap ID")?;
                        let raw_data = heap.read_managed_object_cached(
                            &mut guard.reader,
                            heap_id,
                            &mut heap_cache,
                        )?;
                        let link = LinkMessage::decode(&raw_data, sizeof_addr)?;
                        if link.name == new_name {
                            return Err(Error::InvalidFormat(format!(
                                "link '{new_name}' already exists"
                            )));
                        }
                        if link.name == old_name {
                            if renamed {
                                return Err(Error::InvalidFormat(format!(
                                    "link '{old_name}' appears more than once"
                                )));
                            }
                            messages.push(OwnedObjectHeaderMessage {
                                msg_type: object_header::MSG_LINK,
                                flags: 0,
                                creation_index: None,
                                data: encoded.to_vec(),
                            });
                            renamed = true;
                        } else {
                            messages.push(OwnedObjectHeaderMessage {
                                msg_type: object_header::MSG_LINK,
                                flags: 0,
                                creation_index: None,
                                data: raw_data,
                            });
                        }
                    }
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }
        if !renamed {
            return Err(Error::InvalidFormat(format!("link '{old_name}' not found")));
        }
        Ok(messages)
    }

    fn compact_messages_removing_link(
        &self,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        operation: &str,
    ) -> Result<(
        V2ObjectHeaderProperties,
        Vec<OwnedObjectHeaderMessage>,
        Vec<u8>,
    )> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut removed_link = None;
        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == old_name {
                        if removed_link.is_some() {
                            return Err(Error::InvalidFormat(format!(
                                "link '{old_name}' appears more than once"
                            )));
                        }
                        removed_link =
                            Some(encode_renamed_link_message(&link, new_name, sizeof_addr)?);
                    } else {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} for dense or creation-order indexed links is not implemented"
                        )));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }

        let removed_link = removed_link
            .ok_or_else(|| Error::InvalidFormat(format!("link '{old_name}' not found")))?;
        Ok(((&oh).into(), messages, removed_link))
    }

    fn messages_removing_link(
        &self,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        operation: &str,
    ) -> Result<(
        V2ObjectHeaderProperties,
        Vec<OwnedObjectHeaderMessage>,
        Vec<u8>,
    )> {
        match self.compact_messages_removing_link(group_addr, old_name, new_name, operation) {
            Err(Error::Unsupported(msg))
                if msg.contains("dense or creation-order indexed links") =>
            {
                self.compact_messages_from_dense_links_removing_link(
                    group_addr, old_name, new_name, operation,
                )
            }
            other => other,
        }
    }

    fn compact_messages_from_dense_links_removing_link(
        &self,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        operation: &str,
    ) -> Result<(
        V2ObjectHeaderProperties,
        Vec<OwnedObjectHeaderMessage>,
        Vec<u8>,
    )> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut removed_link = None;
        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == old_name {
                        if removed_link.is_some() {
                            return Err(Error::InvalidFormat(format!(
                                "link '{old_name}' appears more than once"
                            )));
                        }
                        removed_link =
                            Some(encode_renamed_link_message(&link, new_name, sizeof_addr)?);
                    } else {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} for creation-order indexed links is not implemented"
                        )));
                    }
                    if !link_info.has_dense_storage() {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                        continue;
                    }

                    messages.push(link_info_for_compact_storage(msg, &link_info, sizeof_addr));

                    let heap =
                        FractalHeapHeader::read_at(&mut guard.reader, link_info.fractal_heap_addr)?;
                    if heap.io_filter_len != 0 {
                        return Err(Error::Unsupported(
                            "mutating filtered dense link heaps is not implemented".into(),
                        ));
                    }
                    let btree =
                        BTreeV2Header::read_at(&mut guard.reader, link_info.name_btree_addr)?;
                    if btree.depth != 0 {
                        return Err(Error::Unsupported(
                            "mutating non-leaf dense link name indexes is not implemented".into(),
                        ));
                    }
                    let mut leaf_records = Vec::new();
                    Self::read_dense_link_leaf_records_into(
                        &mut guard.reader,
                        &btree,
                        &mut leaf_records,
                    )?;
                    let heap_id_len = usize::from(heap.heap_id_len);
                    let record_size = usize::from(btree.record_size);
                    let mut heap_cache =
                        crate::format::fractal_heap::FractalHeapManagedObjectCache::new();
                    for record in leaf_records.chunks_exact(record_size) {
                        let heap_id = checked_window(record, 4, heap_id_len, "dense link heap ID")?;
                        let raw_data = heap.read_managed_object_cached(
                            &mut guard.reader,
                            heap_id,
                            &mut heap_cache,
                        )?;
                        let link = LinkMessage::decode(&raw_data, sizeof_addr)?;
                        if link.name == old_name {
                            if removed_link.is_some() {
                                return Err(Error::InvalidFormat(format!(
                                    "link '{old_name}' appears more than once"
                                )));
                            }
                            removed_link =
                                Some(encode_renamed_link_message(&link, new_name, sizeof_addr)?);
                        } else {
                            messages.push(OwnedObjectHeaderMessage {
                                msg_type: object_header::MSG_LINK,
                                flags: 0,
                                creation_index: None,
                                data: raw_data,
                            });
                        }
                    }
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }

        let removed_link = removed_link
            .ok_or_else(|| Error::InvalidFormat(format!("link '{old_name}' not found")))?;
        Ok(((&oh).into(), messages, removed_link))
    }

    fn record_compact_path_addrs(
        &self,
        parent_path: &str,
        operation: &str,
        path_addrs: &mut BTreeMap<Vec<String>, u64>,
    ) -> Result<()> {
        let mut components = Vec::new();
        let mut ancestor_addr = self.superblock.root_addr;
        for name in owned_compact_absolute_path_components(parent_path, operation)? {
            let child_addr = self.compact_hard_link_addr(ancestor_addr, &name, operation)?;
            components.push(name);
            path_addrs.insert(components.clone(), child_addr);
            ancestor_addr = child_addr;
        }
        Ok(())
    }

    fn append_rebuilt_compact_paths(
        &mut self,
        mut modified: BTreeMap<
            Vec<String>,
            (V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>),
        >,
        path_addrs: BTreeMap<Vec<String>, u64>,
        operation: &str,
    ) -> Result<()> {
        let max_depth = modified.keys().map(Vec::len).max().unwrap_or(0);
        let mut replacements: BTreeMap<Vec<String>, Vec<(String, u64)>> = BTreeMap::new();

        for depth in (1..=max_depth).rev() {
            let paths: Vec<Vec<String>> = modified
                .keys()
                .filter(|path| path.len() == depth)
                .cloned()
                .collect();
            for path in paths {
                let (flags, messages) = modified.remove(&path).ok_or_else(|| {
                    Error::InvalidFormat("compact path rebuild state is inconsistent".into())
                })?;
                let new_addr = self.append_owned_v2_object_header(&messages, flags)?;
                let link_name = path.last().cloned().ok_or_else(|| {
                    Error::InvalidFormat("compact path rebuild missing link name".into())
                })?;
                let parent_path = path[..path.len() - 1].to_vec();
                replacements
                    .entry(parent_path.clone())
                    .or_default()
                    .push((link_name, new_addr));

                let Some(parent_replacements) = replacements.remove(&parent_path) else {
                    continue;
                };
                let parent_addr = *path_addrs.get(&parent_path).ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "{operation} parent path is not linked from the root group"
                    ))
                })?;
                let (parent_flags, parent_messages) =
                    if let Some((flags, messages)) = modified.remove(&parent_path) {
                        replace_hard_links_in_messages(
                            messages,
                            flags,
                            &parent_replacements,
                            self.superblock.sizeof_addr,
                            operation,
                        )?
                    } else {
                        self.compact_messages_replacing_hard_links(
                            parent_addr,
                            &parent_replacements,
                            operation,
                        )?
                    };
                modified.insert(parent_path, (parent_flags, parent_messages));
            }
        }

        let (root_flags, root_messages) =
            modified.remove(&Vec::<String>::new()).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "{operation} did not produce a rebuilt root object header"
                ))
            })?;
        self.append_rebuilt_root_link_message(root_messages, root_flags, Vec::new())
    }

    fn rename_dense_link(
        &mut self,
        group_path: &str,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
    ) -> Result<()> {
        let mut location =
            self.find_dense_link_location(group_addr, old_name, Some(new_name), true)?;
        let link = compact_link_view(&location.raw_data, self.superblock.sizeof_addr)?;
        let name_offset = link.name_offset;
        let name_size = link.name_size;
        let same_name_size = new_name.len() == name_size;
        if !same_name_size && location.creation_order_indexed {
            return Err(Error::Unsupported(
                "dense relink with changed message size for creation-order indexed links is not implemented"
                    .into(),
            ));
        }

        let mut patch =
            encode_renamed_compact_link(&location.raw_data, new_name, self.superblock.sizeof_addr)?;
        if patch.len() > location.raw_data.len() {
            if !location.creation_order_indexed {
                let staged = self
                    .stage_dense_link_rename(group_path, group_addr, old_name, new_name, &patch);
                match staged {
                    Ok((writes, eof)) => return self.apply_object_header_replacements(writes, eof),
                    Err(Error::Unsupported(_)) if same_name_size => {}
                    Err(err) => return Err(err),
                }
            }

            // Changing the managed object size can require updating its heap ID
            // in the creation-order index. Keep supporting the existing same-size
            // rename if the optional new character-set byte cannot fit.
            encode_link_name_in_place(&mut location.raw_data, name_offset, name_size, new_name)?;
            patch.clone_from(&location.raw_data);
        }
        patch.resize(location.raw_data.len(), 0);
        let patch_addr = location
            .direct_block_addr
            .checked_add(location.object_offset)
            .ok_or_else(|| Error::InvalidFormat("dense link object address overflow".into()))?;
        let patch_pos = self.physical_addr(patch_addr, "dense link object")?;

        let record_size = usize::from(location.btree.record_size);
        let record_start = location
            .record_index
            .checked_mul(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        let record_end = record_start
            .checked_add(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        let record = location
            .leaf_records
            .get_mut(record_start..record_end)
            .ok_or_else(|| Error::InvalidFormat("dense link record index is invalid".into()))?;
        record[..4].copy_from_slice(&dense_link_name_hash(new_name).to_le_bytes());
        Self::reposition_dense_link_record_by_hash(
            &mut location.leaf_records,
            location.record_index,
            record_size,
            &location.record_names,
            new_name,
        )?;

        self.write_handle.seek(SeekFrom::Start(patch_pos))?;
        self.write_handle.write_all(&patch)?;
        self.rewrite_dense_link_direct_block_checksum(
            &location.heap,
            location.direct_block_addr,
            location.direct_block_size,
            patch_addr,
            &patch,
        )?;
        self.rewrite_dense_link_name_index(&location)?;
        self.write_handle.flush()?;
        self.reopen_reader()?;
        Ok(())
    }

    fn stage_dense_link_rename(
        &self,
        group_path: &str,
        group_addr: u64,
        old_name: &str,
        new_name: &str,
        encoded: &[u8],
    ) -> Result<(Vec<(u64, Vec<u8>)>, u64)> {
        validate_direct_child_link_name(old_name)?;
        validate_direct_child_link_name(new_name)?;
        if self.superblock.version < 2 {
            return Err(Error::Unsupported(
                "dense relink with changed message size requires a v2/v3 superblock".into(),
            ));
        }
        let operation = "dense relink";
        if self.compact_link_parent_addr(group_path, operation)? != group_addr {
            return Err(Error::InvalidFormat(format!(
                "group '{group_path}' no longer matches object address {group_addr}"
            )));
        }
        let messages = self.compact_messages_from_dense_links_renaming_link(
            group_addr, old_name, new_name, encoded, operation,
        )?;
        let mut eof = self.write_handle.metadata()?.len();
        let mut writes = Vec::new();
        self.plan_v2_object_header_replacement(group_addr, &messages, &mut eof, &mut writes)?;
        Ok((writes, eof))
    }

    fn rewrite_dense_hard_link_addr(
        &mut self,
        group_addr: u64,
        name: &str,
        new_addr: u64,
        operation: &str,
    ) -> Result<()> {
        let mut location = self.find_dense_link_location(group_addr, name, None, false)?;
        let link = compact_link_view(&location.raw_data, self.superblock.sizeof_addr)?;
        if link.link_type != LinkType::Hard {
            return Err(Error::Unsupported(format!(
                "{operation} address propagation requires hard-link ancestors"
            )));
        }
        let addr_offset = link.hard_link_addr_offset.ok_or_else(|| {
            Error::InvalidFormat("hard link message is missing target address".into())
        })?;
        patch_le_uint_width(
            &mut location.raw_data,
            addr_offset,
            new_addr,
            usize::from(self.superblock.sizeof_addr),
            "hard link address",
        )?;
        let object_addr = location
            .direct_block_addr
            .checked_add(location.object_offset)
            .ok_or_else(|| Error::InvalidFormat("dense link object address overflow".into()))?;
        let object_pos = self.physical_addr(object_addr, "dense link object")?;
        self.write_handle.seek(SeekFrom::Start(object_pos))?;
        self.write_handle.write_all(&location.raw_data)?;
        self.rewrite_dense_link_direct_block_checksum(
            &location.heap,
            location.direct_block_addr,
            location.direct_block_size,
            object_addr,
            &location.raw_data,
        )
    }

    fn find_compact_link_in_oh(
        &self,
        oh_addr: u64,
        target_name: &str,
        reject_duplicate_name: Option<&str>,
    ) -> Result<CompactLinkMessageLocation> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let (header, locations) = ObjectHeader::read_with_message_locations(
            &mut guard.reader,
            oh_addr,
            object_header::MSG_LINK,
        )?;
        if header.version != 2
            || header
                .messages
                .iter()
                .any(|message| message.msg_type == object_header::MSG_SYMBOL_TABLE)
        {
            return Err(Error::Unsupported(
                "link mutation currently supports only v2 object headers without symbol tables"
                    .into(),
            ));
        }
        if let Some(info) = header
            .messages
            .iter()
            .find(|message| message.msg_type == object_header::MSG_LINK_INFO)
        {
            let info = LinkInfoMessage::decode(&info.data, sizeof_addr)?;
            if info.has_dense_storage()
                || (reject_duplicate_name.is_some() && info.corder_btree_addr.is_some())
            {
                return Err(Error::Unsupported(
                    "mutating dense or creation-order indexed links is not implemented".into(),
                ));
            }
        }

        let links = header
            .messages
            .into_iter()
            .filter(|message| message.msg_type == object_header::MSG_LINK);
        let mut found = None;
        for (raw, message) in links.zip(locations) {
            let link = compact_link_view(&raw.data, sizeof_addr)?;
            if reject_duplicate_name.is_some_and(|name| link.name == name) {
                return Err(Error::InvalidFormat(format!(
                    "link '{}' already exists",
                    link.name
                )));
            }
            if link.name == target_name {
                let location = CompactLinkMessageLocation {
                    message,
                    name_size: link.name_size,
                    link_type: link.link_type,
                    hard_link_addr: link.hard_link_addr,
                    raw_data: raw.data,
                };
                if reject_duplicate_name.is_none() {
                    return Ok(location);
                }
                found = Some(location);
            }
        }
        found.ok_or_else(|| Error::InvalidFormat(format!("link '{target_name}' not found")))
    }

    fn find_dense_link_location(
        &self,
        group_addr: u64,
        target_name: &str,
        reject_duplicate_name: Option<&str>,
        allow_creation_order_indexed: bool,
    ) -> Result<DenseLinkLocation> {
        let mut guard = self.inner.lock();
        let link_info = Self::read_dense_link_info_message(&mut guard.reader, group_addr)?;
        let creation_order_indexed = link_info.corder_btree_addr.is_some();
        if !link_info.has_dense_storage() {
            if creation_order_indexed {
                // Compact links with an indexed creation order come here
                // from the compact paths, which refuse them.
                return Err(Error::Unsupported(
                    "changing links in a compact group with indexed creation order is not implemented"
                        .into(),
                ));
            }
            return Err(Error::InvalidFormat(format!(
                "link '{target_name}' not found"
            )));
        }
        if creation_order_indexed && !allow_creation_order_indexed {
            return Err(Error::Unsupported(
                "mutating creation-order indexed dense links is not implemented".into(),
            ));
        }

        let heap = FractalHeapHeader::read_at(&mut guard.reader, link_info.fractal_heap_addr)?;
        if heap.io_filter_len != 0 {
            return Err(Error::Unsupported(
                "mutating filtered dense link heaps is not implemented".into(),
            ));
        }

        let btree = BTreeV2Header::read_at(&mut guard.reader, link_info.name_btree_addr)?;
        if btree.depth != 0 {
            return Err(Error::Unsupported(
                "mutating non-leaf dense link name indexes is not implemented".into(),
            ));
        }
        let mut leaf_records = Vec::new();
        Self::read_dense_link_leaf_records_into(&mut guard.reader, &btree, &mut leaf_records)?;
        let heap_id_len = usize::from(heap.heap_id_len);
        let record_size = usize::from(btree.record_size);
        let mut found = None;
        let mut record_names = Vec::new();
        let mut heap_cache = crate::format::fractal_heap::FractalHeapManagedObjectCache::new();
        for (idx, record) in leaf_records.chunks_exact(record_size).enumerate() {
            let heap_id = checked_window(record, 4, heap_id_len, "dense link heap ID")?;
            let raw_data =
                heap.read_managed_object_cached(&mut guard.reader, heap_id, &mut heap_cache)?;
            let link = compact_link_view(&raw_data, guard.superblock.sizeof_addr)?;
            if reject_duplicate_name.is_some_and(|name| link.name == name) {
                return Err(Error::InvalidFormat(format!(
                    "link '{}' already exists",
                    link.name
                )));
            }
            if reject_duplicate_name.is_some() {
                record_names.push(link.name.to_owned());
            }
            if link.name == target_name {
                let object_location = heap.managed_object_location(&mut guard.reader, heap_id)?;
                found = Some((idx, object_location, raw_data));
            }
        }

        let (record_index, object_location, raw_data) =
            found.ok_or_else(|| Error::InvalidFormat(format!("link '{target_name}' not found")))?;
        Ok(DenseLinkLocation {
            btree_header_addr: link_info.name_btree_addr,
            heap,
            btree,
            creation_order_indexed,
            leaf_records,
            record_names,
            record_index,
            direct_block_addr: object_location.block_addr,
            direct_block_size: object_location.block_size,
            object_offset: object_location.object_offset,
            raw_data,
        })
    }

    fn read_dense_link_info_message<R: Read + Seek>(
        reader: &mut crate::io::reader::HdfReader<R>,
        oh_addr: u64,
    ) -> Result<LinkInfoMessage> {
        let header = ObjectHeader::read_at(reader, oh_addr)?;
        if header.version != 2 {
            return Err(Error::Unsupported(
                "link mutation currently supports only v2 object headers".into(),
            ));
        }
        let message = header
            .messages
            .iter()
            .find(|message| message.msg_type == object_header::MSG_LINK_INFO)
            .ok_or_else(|| Error::InvalidFormat("dense link info message not found".into()))?;
        LinkInfoMessage::decode(&message.data, reader.sizeof_addr())
    }

    fn read_dense_link_leaf_records_into<R: Read + Seek>(
        reader: &mut crate::io::reader::HdfReader<R>,
        btree: &BTreeV2Header,
        records: &mut Vec<u8>,
    ) -> Result<()> {
        if crate::io::reader::is_undef_addr(btree.root_addr) {
            // An empty index (every link removed) has no root node.
            if btree.root_nrecords != 0 || btree.total_records != 0 {
                return Err(Error::InvalidFormat(
                    "dense link name index has records but no root node".into(),
                ));
            }
            records.clear();
            return Ok(());
        }
        let record_size = usize::from(btree.record_size);
        let record_count = usize::from(btree.root_nrecords);
        let records_len = record_size
            .checked_mul(record_count)
            .ok_or_else(|| Error::InvalidFormat("dense link leaf records overflow".into()))?;
        let check_len = 6usize
            .checked_add(records_len)
            .ok_or_else(|| Error::InvalidFormat("dense link leaf size overflow".into()))?;
        let total_len = check_len
            .checked_add(4)
            .ok_or_else(|| Error::InvalidFormat("dense link leaf size overflow".into()))?;
        if total_len > usize::try_from(btree.node_size).unwrap_or(usize::MAX) {
            // The root holds at most one node's worth of records.
            return Err(Error::InvalidFormat(
                "dense B-tree leaf records exceed the node size".into(),
            ));
        }

        records.clear();
        records.resize(total_len, 0);
        reader.seek(btree.root_addr)?;
        reader.read_bytes_into(records)?;
        if records.get(..4) != Some(&b"BTLF"[..]) {
            return Err(Error::InvalidFormat(
                "invalid dense link B-tree leaf magic".into(),
            ));
        }
        if records.get(4).copied() != Some(0) || records.get(5).copied() != Some(btree.tree_type) {
            return Err(Error::InvalidFormat(
                "dense link B-tree leaf header does not match index".into(),
            ));
        }
        let stored = read_u32_le_at(records, check_len, "dense link leaf checksum")?;
        let computed = checksum_metadata(&records[..check_len]);
        if stored != computed {
            return Err(Error::InvalidFormat(format!(
                "dense link leaf checksum mismatch: stored={stored:#010x}, computed={computed:#010x}"
            )));
        }
        records.drain(..6);
        records.truncate(records_len);
        Ok(())
    }

    fn rewrite_dense_link_name_index(&mut self, location: &DenseLinkLocation) -> Result<()> {
        let record_size = usize::from(location.btree.record_size);
        if record_size == 0 || !location.leaf_records.len().is_multiple_of(record_size) {
            return Err(Error::InvalidFormat(
                "dense link records have inconsistent sizes".into(),
            ));
        }
        let record_count = location.leaf_records.len() / record_size;
        // Removing the last record empties the tree: like H5B2_remove, the
        // root node is dropped and the header's root address undefined.
        let root_addr = if record_count == 0 {
            crate::io::reader::UNDEF_ADDR
        } else {
            location.btree.root_addr
        };
        if record_count != 0 {
            self.write_dense_link_name_leaf(location)?;
        }

        let record_count_u16 = Self::usize_to_u16(record_count, "dense link record count")?;
        let record_count_u64 = Self::usize_to_u64(record_count, "dense link record count")?;
        let sa = usize::from(self.superblock.sizeof_addr);
        let ss = usize::from(self.superblock.sizeof_size);
        let header_capacity = 22usize
            .checked_add(sa)
            .and_then(|len| len.checked_add(ss))
            .ok_or_else(|| Error::InvalidFormat("dense link B-tree header size overflow".into()))?;
        let mut header = Vec::with_capacity(header_capacity);
        header.extend_from_slice(b"BTHD");
        header.push(0);
        header.push(location.btree.tree_type);
        header.extend_from_slice(&location.btree.node_size.to_le_bytes());
        header.extend_from_slice(&location.btree.record_size.to_le_bytes());
        header.extend_from_slice(&0u16.to_le_bytes());
        header.push(location.btree.split_pct);
        header.push(location.btree.merge_pct);
        let mut scratch = [0u8; 8];
        header.extend_from_slice(Self::encode_uint_le_into(
            root_addr,
            &mut scratch,
            sa,
            "dense link B-tree root address",
        )?);
        header.extend_from_slice(&record_count_u16.to_le_bytes());
        header.extend_from_slice(Self::encode_uint_le_into(
            record_count_u64,
            &mut scratch,
            ss,
            "dense link B-tree total record count",
        )?);
        let checksum = checksum_metadata(&header);
        header.extend_from_slice(&checksum.to_le_bytes());
        let header_pos =
            self.physical_addr(location.btree_header_addr, "dense link name index header")?;
        self.write_handle.seek(SeekFrom::Start(header_pos))?;
        self.write_handle.write_all(&header)?;
        Ok(())
    }

    /// Rewrite the single leaf of a dense link name index in place.
    fn write_dense_link_name_leaf(&mut self, location: &DenseLinkLocation) -> Result<()> {
        let mut leaf = Vec::with_capacity(
            6usize
                .checked_add(location.leaf_records.len())
                .and_then(|len| len.checked_add(4))
                .ok_or_else(|| Error::InvalidFormat("dense link leaf size overflow".into()))?,
        );
        leaf.extend_from_slice(b"BTLF");
        leaf.push(0);
        leaf.push(location.btree.tree_type);
        leaf.extend_from_slice(&location.leaf_records);
        let checksum = checksum_metadata(&leaf);
        leaf.extend_from_slice(&checksum.to_le_bytes());
        let leaf_pos =
            self.physical_addr(location.btree.root_addr, "dense link name index leaf")?;
        self.write_handle.seek(SeekFrom::Start(leaf_pos))?;
        self.write_handle.write_all(&leaf)?;
        Ok(())
    }

    fn reposition_dense_link_record_by_hash(
        records: &mut [u8],
        record_index: usize,
        record_size: usize,
        record_names: &[String],
        new_name: &str,
    ) -> Result<()> {
        if record_size == 0 || !records.len().is_multiple_of(record_size) {
            return Err(Error::InvalidFormat(
                "dense link records have inconsistent sizes".into(),
            ));
        }
        let record_count = records.len() / record_size;
        if record_index >= record_count || record_names.len() != record_count {
            return Err(Error::InvalidFormat(
                "dense link record index is invalid".into(),
            ));
        }
        let start = record_index
            .checked_mul(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        let end = start
            .checked_add(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        let changed_hash = read_u32_le_at(&records[start..end], 0, "dense link record hash")?;

        let mut insert_index = record_count - 1;
        let mut logical_idx = 0usize;
        for (idx, record) in records.chunks_exact(record_size).enumerate() {
            if idx == record_index {
                continue;
            }
            let hash = read_u32_le_at(record, 0, "dense link record hash")?;
            if (changed_hash, new_name) < (hash, record_names[idx].as_str()) {
                insert_index = logical_idx;
                break;
            }
            logical_idx += 1;
        }

        if insert_index == record_index {
            return Ok(());
        }
        let insert_pos = insert_index
            .checked_mul(record_size)
            .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
        if insert_index < record_index {
            records[insert_pos..end].rotate_right(record_size);
        } else {
            let rotate_end = insert_pos
                .checked_add(record_size)
                .ok_or_else(|| Error::InvalidFormat("dense link record offset overflow".into()))?;
            records[start..rotate_end].rotate_left(record_size);
        }
        Ok(())
    }

    fn rewrite_dense_link_direct_block_checksum(
        &mut self,
        heap: &FractalHeapHeader,
        block_addr: u64,
        block_size: u64,
        patched_addr: u64,
        patched_data: &[u8],
    ) -> Result<()> {
        if !heap.has_checksum {
            return Ok(());
        }
        let block_size = usize::try_from(block_size)
            .map_err(|_| Error::InvalidFormat("dense link direct block too large".into()))?;
        let checksum_pos = direct_block_checksum_pos(heap, self.superblock.sizeof_addr)?;
        let checksum_end = checksum_pos
            .checked_add(4)
            .ok_or_else(|| Error::InvalidFormat("direct block checksum offset overflow".into()))?;
        let mut guard = self.inner.lock();
        guard.reader.seek(block_addr)?;
        let mut block = vec![0u8; block_size];
        guard.reader.read_bytes_into(&mut block)?;
        drop(guard);

        let patch_start = patched_addr
            .checked_sub(block_addr)
            .ok_or_else(|| Error::InvalidFormat("direct block patch address underflow".into()))?;
        let patch_start = usize::try_from(patch_start)
            .map_err(|_| Error::InvalidFormat("direct block patch offset too large".into()))?;
        let patch_end = patch_start
            .checked_add(patched_data.len())
            .ok_or_else(|| Error::InvalidFormat("direct block patch range overflow".into()))?;
        block
            .get_mut(patch_start..patch_end)
            .ok_or_else(|| Error::InvalidFormat("direct block patch exceeds block".into()))?
            .copy_from_slice(patched_data);
        let checksum_window = block.get_mut(checksum_pos..checksum_end).ok_or_else(|| {
            Error::InvalidFormat("direct block checksum field is truncated".into())
        })?;
        checksum_window.fill(0);
        let checksum = checksum_metadata(&block);
        let checksum_pos_u64 = Self::usize_to_u64(checksum_pos, "direct block checksum position")?;
        let checksum_addr = block_addr
            .checked_add(checksum_pos_u64)
            .ok_or_else(|| Error::InvalidFormat("direct block checksum address overflow".into()))?;
        let checksum_pos = self.physical_addr(checksum_addr, "direct block checksum")?;
        self.write_handle.seek(SeekFrom::Start(checksum_pos))?;
        self.write_handle.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    /// Drop one hard link's reference to `object_addr` (H5O_link with -1).
    /// With other references left, the refcount message is decremented. The
    /// last reference leaves the object unreachable: libhdf5 then frees its
    /// header and storage, while this writer, which never reuses file
    /// space, leaves them in place as dead space. That also keeps the
    /// object intact if the file's refcount undercounts its links.
    fn release_hard_link_target(&mut self, object_addr: u64) -> Result<()> {
        match self.find_object_refcount_location(object_addr)? {
            Some(location) if location.count > 1 => {
                let update = self
                    .plan_object_refcount_decrement(object_addr)?
                    .ok_or_else(|| Error::InvalidFormat("object refcount vanished".into()))?;
                self.apply_object_refcount_decrement(update)
            }
            _ => Ok(()),
        }
    }

    pub(super) fn plan_object_refcount_decrement(
        &self,
        object_addr: u64,
    ) -> Result<Option<ObjectRefcountDecrement>> {
        let Some(location) = self.find_object_refcount_location(object_addr)? else {
            return Ok(None);
        };
        if location.count <= 1 {
            return Err(Error::Unsupported(
                "deleting the last reference would require reclaiming the object".into(),
            ));
        }
        Ok(Some(ObjectRefcountDecrement {
            value_pos: self.physical_addr(location.value_offset, "object refcount")?,
            new_refcount: location.count - 1,
            checksum: location.checksum,
        }))
    }

    pub(super) fn apply_object_refcount_decrement(
        &mut self,
        update: ObjectRefcountDecrement,
    ) -> Result<()> {
        self.write_handle.seek(SeekFrom::Start(update.value_pos))?;
        self.write_handle
            .write_all(&update.new_refcount.to_le_bytes())?;
        if let Some((oh_start, oh_check_len)) = update.checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        Ok(())
    }

    fn find_object_refcount_location(
        &self,
        object_addr: u64,
    ) -> Result<Option<ObjectRefcountLocation>> {
        let mut guard = self.inner.lock();
        ObjectHeader::read_with_refcount_location(&mut guard.reader, object_addr)
    }

    fn compact_messages_for_append(
        &self,
        group_addr: u64,
        new_name: &str,
        operation: &str,
    ) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == new_name {
                        return Err(Error::InvalidFormat(format!(
                            "link '{new_name}' already exists"
                        )));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(
                            format!("{operation} for dense or creation-order indexed links is not implemented"),
                        ));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }

        Ok(((&oh).into(), messages))
    }

    fn messages_for_append(
        &self,
        group_addr: u64,
        new_name: &str,
        operation: &str,
    ) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
        match self.compact_messages_for_append(group_addr, new_name, operation) {
            Err(Error::Unsupported(msg))
                if msg.contains("dense or creation-order indexed links") =>
            {
                self.compact_messages_from_dense_links_for_append(group_addr, new_name, operation)
            }
            other => other,
        }
    }

    fn compact_messages_from_dense_links_for_append(
        &self,
        group_addr: u64,
        new_name: &str,
        operation: &str,
    ) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} currently supports only v2 object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} with object-header creation-order tracking is not implemented"
            )));
        }

        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == new_name {
                        return Err(Error::InvalidFormat(format!(
                            "link '{new_name}' already exists"
                        )));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} for creation-order indexed links is not implemented"
                        )));
                    }
                    if !link_info.has_dense_storage() {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                        continue;
                    }

                    messages.push(link_info_for_compact_storage(msg, &link_info, sizeof_addr));

                    let heap =
                        FractalHeapHeader::read_at(&mut guard.reader, link_info.fractal_heap_addr)?;
                    if heap.io_filter_len != 0 {
                        return Err(Error::Unsupported(
                            "mutating filtered dense link heaps is not implemented".into(),
                        ));
                    }
                    let btree =
                        BTreeV2Header::read_at(&mut guard.reader, link_info.name_btree_addr)?;
                    if btree.depth != 0 {
                        return Err(Error::Unsupported(
                            "mutating non-leaf dense link name indexes is not implemented".into(),
                        ));
                    }
                    let mut leaf_records = Vec::new();
                    Self::read_dense_link_leaf_records_into(
                        &mut guard.reader,
                        &btree,
                        &mut leaf_records,
                    )?;
                    let heap_id_len = usize::from(heap.heap_id_len);
                    let record_size = usize::from(btree.record_size);
                    let mut heap_cache =
                        crate::format::fractal_heap::FractalHeapManagedObjectCache::new();
                    for record in leaf_records.chunks_exact(record_size) {
                        let heap_id = checked_window(record, 4, heap_id_len, "dense link heap ID")?;
                        let raw_data = heap.read_managed_object_cached(
                            &mut guard.reader,
                            heap_id,
                            &mut heap_cache,
                        )?;
                        let link = LinkMessage::decode(&raw_data, sizeof_addr)?;
                        if link.name == new_name {
                            return Err(Error::InvalidFormat(format!(
                                "link '{new_name}' already exists"
                            )));
                        }
                        messages.push(OwnedObjectHeaderMessage {
                            msg_type: object_header::MSG_LINK,
                            flags: 0,
                            creation_index: None,
                            data: raw_data,
                        });
                    }
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} for v1 symbol-table groups is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }

        Ok(((&oh).into(), messages))
    }

    fn compact_or_dense_hard_link_parent_chain(
        &self,
        parent_path: &str,
        operation: &str,
    ) -> Result<Vec<ParentChainLink>> {
        let names = compact_absolute_path_components(parent_path, operation)?;
        let mut ancestor_addr = self.superblock.root_addr;
        let mut chain = Vec::with_capacity(names.len());
        for name in names {
            let (child_addr, storage) =
                self.compact_or_dense_hard_link_addr(ancestor_addr, name, operation)?;
            chain.push(ParentChainLink {
                ancestor_addr,
                link_name: name.to_string(),
                child_addr,
                storage,
            });
            ancestor_addr = child_addr;
        }
        Ok(chain)
    }

    fn compact_or_dense_hard_link_addr(
        &self,
        group_addr: u64,
        name: &str,
        operation: &str,
    ) -> Result<(u64, ParentChainLinkStorage)> {
        match self.compact_hard_link_addr(group_addr, name, operation) {
            Ok(addr) => Ok((addr, ParentChainLinkStorage::Compact)),
            Err(Error::Unsupported(msg))
                if msg.contains("dense or creation-order indexed links") =>
            {
                let location = self.find_dense_link_location(group_addr, name, None, false)?;
                let link = compact_link_view(&location.raw_data, self.superblock.sizeof_addr)?;
                if link.link_type != LinkType::Hard {
                    return Err(Error::Unsupported(format!(
                        "{operation} under a nested group requires hard-link ancestors"
                    )));
                }
                let addr = link.hard_link_addr.ok_or_else(|| {
                    Error::InvalidFormat(format!("hard link '{name}' is missing object address"))
                })?;
                Ok((addr, ParentChainLinkStorage::Dense))
            }
            Err(err) => Err(err),
        }
    }

    fn compact_hard_link_addr(&self, group_addr: u64, name: &str, operation: &str) -> Result<u64> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} under a nested group currently supports only v2 compact object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} under a nested group with creation-order tracking is not implemented"
            )));
        }

        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == name {
                        if link.link_type != LinkType::Hard {
                            return Err(Error::Unsupported(format!(
                                "{operation} under a nested group requires compact hard-link ancestors"
                            )));
                        }
                        return link.hard_link_addr.ok_or_else(|| {
                            Error::InvalidFormat(format!(
                                "hard link '{name}' is missing object address"
                            ))
                        });
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} under a nested group with dense or creation-order indexed links is not implemented"
                        )));
                    }
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} under a nested group with v1 symbol-table links is not implemented"
                    )));
                }
                _ => {}
            }
        }
        Err(Error::InvalidFormat(format!("link '{name}' not found")))
    }

    fn compact_messages_replacing_hard_link(
        &self,
        group_addr: u64,
        target_name: &str,
        new_addr: u64,
        operation: &str,
    ) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} address propagation currently supports only v2 compact object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} address propagation with creation-order tracking is not implemented"
            )));
        }

        let mut replaced = false;
        let mut messages = Vec::new();
        for msg in &oh.messages {
            match msg.msg_type {
                object_header::MSG_LINK => {
                    let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                    if link.name == target_name {
                        if replaced {
                            return Err(Error::InvalidFormat(format!(
                                "duplicate root link '{target_name}'"
                            )));
                        }
                        if link.link_type != LinkType::Hard {
                            return Err(Error::Unsupported(format!(
                                "{operation} address propagation requires compact hard-link ancestors"
                            )));
                        }
                        messages.push(OwnedObjectHeaderMessage {
                            msg_type: object_header::MSG_LINK,
                            flags: msg.flags,
                            creation_index: msg.creation_index,
                            data: encode_hard_link_message(
                                target_name,
                                new_addr,
                                self.superblock.sizeof_addr,
                            )?,
                        });
                        replaced = true;
                    } else {
                        messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                    }
                }
                object_header::MSG_LINK_INFO => {
                    let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                    if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{operation} address propagation for dense or creation-order indexed links is not implemented"
                        )));
                    }
                    messages.push(OwnedObjectHeaderMessage::from_raw(msg));
                }
                object_header::MSG_SYMBOL_TABLE => {
                    return Err(Error::Unsupported(format!(
                        "{operation} address propagation for v1 symbol-table links is not implemented"
                    )));
                }
                object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
                _ => messages.push(OwnedObjectHeaderMessage::from_raw(msg)),
            }
        }
        if !replaced {
            return Err(Error::InvalidFormat(format!(
                "link '{target_name}' not found"
            )));
        }
        Ok(((&oh).into(), messages))
    }

    fn compact_messages_replacing_hard_links(
        &self,
        group_addr: u64,
        replacements: &[(String, u64)],
        operation: &str,
    ) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
        let mut guard = self.inner.lock();
        let sizeof_addr = guard.superblock.sizeof_addr;
        let oh = ObjectHeader::read_at(&mut guard.reader, group_addr)?;
        if oh.version != 2 {
            return Err(Error::Unsupported(format!(
                "{operation} address propagation currently supports only v2 compact object headers"
            )));
        }
        if oh.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0 {
            return Err(Error::Unsupported(format!(
                "{operation} address propagation with creation-order tracking is not implemented"
            )));
        }

        let messages: Vec<_> = oh
            .messages
            .iter()
            .map(OwnedObjectHeaderMessage::from_raw)
            .collect();
        replace_hard_links_in_messages(messages, (&oh).into(), replacements, sizeof_addr, operation)
    }

    fn append_v2_object_header(
        &mut self,
        messages: &[ObjectHeaderMessageRef<'_>],
        properties: V2ObjectHeaderProperties,
    ) -> Result<u64> {
        let encoded = object_header::encode_v2_with_properties(
            messages,
            properties,
            &[],
            OBJECT_HEADER_CHUNK_DATA_LIMIT,
            OBJECT_HEADER_CHUNK_DATA_LIMIT,
            self.superblock.sizeof_addr,
            self.superblock.sizeof_size,
        )?;
        if !encoded.continuation_chunks.is_empty() {
            return Err(Error::Unsupported(
                "root group creation cannot append continuation object-header chunks yet".into(),
            ));
        }
        let physical = self.append_aligned_zeros(encoded.prefix.len(), 8)?;
        let logical = self.logical_addr_from_physical(physical, "appended object header")?;
        self.write_handle.seek(SeekFrom::Start(physical))?;
        self.write_handle.write_all(&encoded.prefix)?;
        Ok(logical)
    }

    fn append_owned_v2_object_header(
        &mut self,
        messages: &[OwnedObjectHeaderMessage],
        properties: V2ObjectHeaderProperties,
    ) -> Result<u64> {
        let refs: Vec<_> = messages
            .iter()
            .map(OwnedObjectHeaderMessage::as_ref)
            .collect();
        self.append_v2_object_header(&refs, properties)
    }

    fn compact_link_parent_addr(&self, parent_path: &str, operation: &str) -> Result<u64> {
        if parent_path == "/" {
            return Ok(self.superblock.root_addr);
        }
        self.compact_or_dense_hard_link_parent_chain(parent_path, operation)?
            .last()
            .map(|link| link.child_addr)
            .ok_or_else(|| Error::InvalidFormat(format!("parent group '{parent_path}' not found")))
    }

    fn check_group_rebuild_refcounts(
        &self,
        addresses: impl IntoIterator<Item = u64>,
    ) -> Result<()> {
        let mut guard = self.inner.lock();
        for addr in addresses {
            if ObjectHeader::read_at(&mut guard.reader, addr)?.refcount != 1 {
                return Err(Error::Unsupported(
                    "rebuilding the group would change the address of a shared group".into(),
                ));
            }
        }
        Ok(())
    }

    fn plan_v2_object_header_replacement(
        &self,
        addr: u64,
        messages: &[OwnedObjectHeaderMessage],
        eof: &mut u64,
        writes: &mut Vec<(u64, Vec<u8>)>,
    ) -> Result<()> {
        let (prefix, chunk0_len) = {
            let mut guard = self.inner.lock();
            let reader = &mut guard.reader;
            reader.seek(addr)?;
            let mut magic = [0; 4];
            reader.read_bytes_into(&mut magic)?;
            if &magic != b"OHDR" || reader.read_u8()? != 2 {
                return Err(Error::Unsupported(
                    "rewriting a compact object header in place requires version 2".into(),
                ));
            }
            let flags = reader.read_u8()?;
            if flags & HDR_STORE_TIMES != 0 {
                reader.skip(16)?;
            }
            if flags & HDR_ATTR_STORE_PHASE_CHANGE != 0 {
                reader.skip(4)?;
            }
            let size_width = 1u8 << (flags & HDR_CHUNK0_SIZE_MASK);
            let chunk0_len = Self::u64_to_usize(
                reader.read_uint(size_width)?,
                "object-header chunk zero size",
            )?;
            let prefix_len =
                Self::u64_to_usize(reader.position()? - addr, "object-header prefix size")?;
            let mut prefix = vec![0; prefix_len];
            reader.seek(addr)?;
            reader.read_bytes_into(&mut prefix)?;
            (prefix, chunk0_len)
        };
        let continuation_pos = eof.checked_add(7).map(|pos| pos & !7).ok_or_else(|| {
            Error::InvalidFormat("object-header continuation offset overflow".into())
        })?;
        let continuation_addr =
            self.logical_addr_from_physical(continuation_pos, "object-header continuation")?;
        let refs: Vec<_> = messages
            .iter()
            .map(OwnedObjectHeaderMessage::as_ref)
            .collect();
        let (prefix, continuation) = object_header::encode_v2_replacement(
            prefix,
            chunk0_len,
            &refs,
            continuation_addr,
            self.superblock.sizeof_addr,
            self.superblock.sizeof_size,
        )?;
        if let Some(continuation) = continuation {
            let len = Self::usize_to_u64(continuation.len(), "object-header continuation size")?;
            *eof = continuation_pos.checked_add(len).ok_or_else(|| {
                Error::InvalidFormat("object-header continuation end overflow".into())
            })?;
            writes.push((continuation_pos, continuation));
        }
        writes.push((self.physical_addr(addr, "object header")?, prefix));
        Ok(())
    }

    fn apply_object_header_replacements(
        &mut self,
        mut writes: Vec<(u64, Vec<u8>)>,
        eof: u64,
    ) -> Result<()> {
        if eof != self.superblock.eof_addr {
            let updated = Superblock {
                eof_addr: eof,
                ..self.superblock.clone()
            };
            let mut bytes = Vec::new();
            updated.write_v2(&mut bytes)?;
            writes.push((updated.base_addr, bytes));
        }
        for (pos, image) in writes {
            self.write_handle.seek(SeekFrom::Start(pos))?;
            self.write_handle.write_all(&image)?;
        }
        self.write_handle.flush()?;
        self.reopen_reader()
    }

    fn plan_v2_appended_object_header(
        &self,
        messages: &[OwnedObjectHeaderMessage],
        properties: V2ObjectHeaderProperties,
        eof: &mut u64,
        writes: &mut Vec<(u64, Vec<u8>)>,
    ) -> Result<u64> {
        let refs: Vec<_> = messages
            .iter()
            .map(OwnedObjectHeaderMessage::as_ref)
            .collect();
        let encoded = object_header::encode_v2_with_properties(
            &refs,
            properties,
            &[],
            OBJECT_HEADER_CHUNK_DATA_LIMIT,
            OBJECT_HEADER_CHUNK_DATA_LIMIT,
            self.superblock.sizeof_addr,
            self.superblock.sizeof_size,
        )?;
        let pos = eof
            .checked_add(7)
            .map(|pos| pos & !7)
            .ok_or_else(|| Error::InvalidFormat("object-header offset overflow".into()))?;
        let len = Self::usize_to_u64(encoded.prefix.len(), "object-header size")?;
        *eof = pos
            .checked_add(len)
            .ok_or_else(|| Error::InvalidFormat("object-header end overflow".into()))?;
        let addr = self.logical_addr_from_physical(pos, "appended object header")?;
        writes.push((pos, encoded.prefix));
        Ok(addr)
    }

    fn rewrite_v2_v3_superblock(&mut self, root_addr: u64, eof_addr: u64) -> Result<()> {
        let sb = Superblock {
            root_addr,
            root_entry_obj_header_addr: root_addr,
            eof_addr,
            ..self.superblock.clone()
        };
        let mut sb_bytes = Vec::new();
        sb.write_v2(&mut sb_bytes)?;
        self.write_handle.seek(SeekFrom::Start(sb.base_addr))?;
        self.write_handle.write_all(&sb_bytes)?;
        self.superblock = sb;
        Ok(())
    }
}

#[derive(Debug)]
struct CompactLinkView<'a> {
    name: &'a str,
    name_offset: usize,
    name_size: usize,
    link_type: LinkType,
    hard_link_addr: Option<u64>,
    hard_link_addr_offset: Option<usize>,
}

#[derive(Debug)]
struct OwnedObjectHeaderMessage {
    msg_type: u16,
    flags: u8,
    creation_index: Option<u16>,
    data: Vec<u8>,
}

/// Add a new link to a group's messages. A group that tracks creation
/// order gives the link the next creation-order value and bumps the link
/// info message's maximum, as H5G__obj_insert does (H5Gobj.c).
fn push_new_link_message(
    messages: &mut Vec<OwnedObjectHeaderMessage>,
    link: Vec<u8>,
) -> Result<()> {
    let mut link = link;
    if let Some(info) = messages
        .iter_mut()
        .find(|message| message.msg_type == object_header::MSG_LINK_INFO)
    {
        if info.data.get(1).is_some_and(|flags| flags & 0x01 != 0) {
            let max = info
                .data
                .get(2..10)
                .ok_or_else(|| Error::InvalidFormat("link info message is truncated".into()))?;
            let order = u64::from_le_bytes(max.try_into().expect("eight bytes"));
            let next = order
                .checked_add(1)
                .filter(|next| i64::try_from(*next).is_ok())
                .ok_or_else(|| {
                    Error::Unsupported("group link creation order is exhausted".into())
                })?;
            link = link_message_with_creation_order(&link, order)?;
            info.data[2..10].copy_from_slice(&next.to_le_bytes());
        }
    }
    messages.push(OwnedObjectHeaderMessage {
        msg_type: object_header::MSG_LINK,
        flags: 0,
        creation_index: None,
        data: link,
    });
    Ok(())
}

/// Give an encoded link message a creation-order field (flag 0x04, eight
/// bytes after the optional link type), replacing any it has.
fn link_message_with_creation_order(link: &[u8], order: u64) -> Result<Vec<u8>> {
    let [version, flags, ..] = *link else {
        return Err(Error::InvalidFormat("link message is truncated".into()));
    };
    let at = 2 + usize::from(flags & 0x08 != 0);
    let skip = if flags & 0x04 != 0 { 8 } else { 0 };
    if link.len() < at + skip {
        return Err(Error::InvalidFormat("link message is truncated".into()));
    }
    let mut out = Vec::with_capacity(link.len() + 8 - skip);
    out.push(version);
    out.push(flags | 0x04);
    out.extend_from_slice(&link[2..at]);
    out.extend_from_slice(&order.to_le_bytes());
    out.extend_from_slice(&link[at + skip..]);
    Ok(out)
}

fn link_info_for_compact_storage(
    message: &object_header::RawMessage,
    info: &LinkInfoMessage,
    sizeof_addr: u8,
) -> OwnedObjectHeaderMessage {
    // Keep creation-order tracking properties and clear the dense addresses.
    let mut compact = OwnedObjectHeaderMessage::from_raw(message);
    let addr_start = if info.max_creation_index.is_some() {
        10
    } else {
        2
    };
    let addr_end = addr_start + 2 * usize::from(sizeof_addr);
    compact.data[addr_start..addr_end].fill(0xff);
    compact
}

fn set_v2_refcount(
    messages: &mut Vec<OwnedObjectHeaderMessage>,
    header: &ObjectHeader,
    count: u32,
) {
    let mut data = vec![0];
    data.extend_from_slice(&count.to_le_bytes());
    if let Some(message) = messages
        .iter_mut()
        .find(|message| message.msg_type == object_header::MSG_OBJ_REF_COUNT)
    {
        message.data = data;
    } else {
        messages.push(OwnedObjectHeaderMessage {
            msg_type: object_header::MSG_OBJ_REF_COUNT,
            flags: 0,
            creation_index: (header.flags & HDR_ATTR_CRT_ORDER_TRACKED != 0).then_some(0),
            data,
        });
    }
}

impl OwnedObjectHeaderMessage {
    fn from_raw(message: &object_header::RawMessage) -> Self {
        Self {
            msg_type: message.msg_type,
            flags: message.flags,
            creation_index: message.creation_index,
            data: message.data.clone(),
        }
    }

    fn as_ref(&self) -> ObjectHeaderMessageRef<'_> {
        ObjectHeaderMessageRef {
            msg_type: self.msg_type,
            flags: self.flags,
            creation_index: self.creation_index,
            data: &self.data,
        }
    }
}

fn validate_direct_child_link_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidFormat("link name cannot be empty".into()));
    }
    if name.contains('\0') {
        return Err(Error::InvalidFormat(
            "link name must not contain NUL".into(),
        ));
    }
    if name == "." || name == ".." || name.contains('/') {
        return Err(Error::Unsupported(
            "existing-file link creation currently supports only a direct child name".into(),
        ));
    }
    Ok(())
}

fn compact_absolute_path_components<'a>(path: &'a str, operation: &str) -> Result<Vec<&'a str>> {
    let rest = path.strip_prefix('/').ok_or_else(|| {
        Error::Unsupported(format!(
            "{operation} currently supports only absolute compact parent paths"
        ))
    })?;
    if rest.is_empty() {
        return Err(Error::Unsupported(format!(
            "{operation} currently supports only non-root paths here"
        )));
    }
    let names: Vec<_> = rest.split('/').collect();
    if names
        .iter()
        .any(|name| name.is_empty() || *name == "." || *name == "..")
    {
        return Err(Error::Unsupported(format!(
            "{operation} currently supports only normalized compact parent paths"
        )));
    }
    Ok(names)
}

fn split_normalized_absolute_child_path<'a>(
    path: &'a str,
    operation: &str,
) -> Result<(&'a str, &'a str)> {
    if path == "/" || !path.starts_with('/') {
        return Err(Error::Unsupported(format!(
            "{operation} currently supports only absolute compact target paths"
        )));
    }
    if path.contains("/.") || path.contains("//") {
        return Err(Error::Unsupported(format!(
            "{operation} currently supports only normalized compact target paths"
        )));
    }
    let (parent, name) = path.rsplit_once('/').ok_or_else(|| {
        Error::InvalidFormat(format!(
            "{operation} target path '{path}' is not a child path"
        ))
    })?;
    if name.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "{operation} target path cannot end with '/'"
        )));
    }
    Ok((if parent.is_empty() { "/" } else { parent }, name))
}

fn owned_compact_absolute_path_components(path: &str, operation: &str) -> Result<Vec<String>> {
    let rest = path.strip_prefix('/').ok_or_else(|| {
        Error::Unsupported(format!(
            "{operation} currently supports only absolute compact parent paths"
        ))
    })?;
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let names: Vec<_> = rest.split('/').collect();
    if names
        .iter()
        .any(|name| name.is_empty() || *name == "." || *name == "..")
    {
        return Err(Error::Unsupported(format!(
            "{operation} currently supports only normalized compact parent paths"
        )));
    }
    Ok(names.into_iter().map(str::to_string).collect())
}

fn replace_hard_links_in_messages(
    messages: Vec<OwnedObjectHeaderMessage>,
    properties: V2ObjectHeaderProperties,
    replacements: &[(String, u64)],
    sizeof_addr: u8,
    operation: &str,
) -> Result<(V2ObjectHeaderProperties, Vec<OwnedObjectHeaderMessage>)> {
    let mut replaced = vec![false; replacements.len()];
    let mut out = Vec::with_capacity(messages.len());

    for msg in messages {
        match msg.msg_type {
            object_header::MSG_LINK => {
                let link = LinkMessage::decode(&msg.data, sizeof_addr)?;
                if let Some((idx, (_, new_addr))) = replacements
                    .iter()
                    .enumerate()
                    .find(|(_, (name, _))| link.name == *name)
                {
                    if replaced[idx] {
                        return Err(Error::InvalidFormat(format!(
                            "duplicate root link '{}'",
                            link.name
                        )));
                    }
                    if link.link_type != LinkType::Hard {
                        return Err(Error::Unsupported(format!(
                            "{operation} address propagation requires compact hard-link ancestors"
                        )));
                    }
                    out.push(OwnedObjectHeaderMessage {
                        msg_type: object_header::MSG_LINK,
                        flags: msg.flags,
                        creation_index: msg.creation_index,
                        data: encode_hard_link_message(&link.name, *new_addr, sizeof_addr)?,
                    });
                    replaced[idx] = true;
                } else {
                    out.push(msg);
                }
            }
            object_header::MSG_LINK_INFO => {
                let link_info = LinkInfoMessage::decode(&msg.data, sizeof_addr)?;
                if link_info.has_dense_storage() || link_info.corder_btree_addr.is_some() {
                    return Err(Error::Unsupported(format!(
                        "{operation} address propagation for dense or creation-order indexed links is not implemented"
                    )));
                }
                out.push(msg);
            }
            object_header::MSG_SYMBOL_TABLE => {
                return Err(Error::Unsupported(format!(
                    "{operation} address propagation for v1 symbol-table links is not implemented"
                )));
            }
            object_header::MSG_HEADER_CONTINUATION | object_header::MSG_NIL => {}
            _ => out.push(msg),
        }
    }

    if let Some((idx, (name, _))) = replacements
        .iter()
        .enumerate()
        .find(|(idx, _)| !replaced[*idx])
    {
        return Err(Error::InvalidFormat(format!(
            "link '{name}' not found for replacement {idx}"
        )));
    }
    Ok((properties, out))
}

fn encode_hard_link_message(name: &str, target_addr: u64, sizeof_addr: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    let size_flag = link_name_size_flag(name_bytes.len())?;
    buf.push(1);
    buf.push(size_flag | 0x10);
    buf.push(link_name_character_set(name));
    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);
    append_le_uint_width(
        &mut buf,
        target_addr,
        usize::from(sizeof_addr),
        "hard link address",
    )?;
    Ok(buf)
}

fn encode_soft_link_message(name: &str, target_path: &str) -> Result<Vec<u8>> {
    validate_link_value("soft link target", target_path)?;
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    let target_bytes = target_path.as_bytes();
    let target_len = u16::try_from(target_bytes.len()).map_err(|_| {
        Error::InvalidFormat(format!(
            "soft link target is {} bytes, maximum is {}",
            target_bytes.len(),
            u16::MAX
        ))
    })?;
    let size_flag = link_name_size_flag(name_bytes.len())?;

    buf.push(1);
    buf.push(size_flag | 0x08 | 0x10);
    buf.push(1);
    buf.push(link_name_character_set(name));
    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);
    buf.extend_from_slice(&target_len.to_le_bytes());
    buf.extend_from_slice(target_bytes);
    Ok(buf)
}

fn encode_external_link_message(name: &str, filename: &str, object_path: &str) -> Result<Vec<u8>> {
    validate_link_value("external link file name", filename)?;
    validate_link_value("external link object path", object_path)?;
    let mut buf = Vec::new();
    let name_bytes = name.as_bytes();
    let size_flag = link_name_size_flag(name_bytes.len())?;

    let info_len = 1usize
        .checked_add(filename.len())
        .and_then(|len| len.checked_add(1))
        .and_then(|len| len.checked_add(object_path.len()))
        .and_then(|len| len.checked_add(1))
        .ok_or_else(|| Error::InvalidFormat("external link info length overflow".into()))?;
    let info_len = u16::try_from(info_len).map_err(|_| {
        Error::InvalidFormat(format!(
            "external link info is {info_len} bytes, maximum is {}",
            u16::MAX
        ))
    })?;

    buf.push(1);
    buf.push(size_flag | 0x08 | 0x10);
    buf.push(64);
    buf.push(link_name_character_set(name));
    encode_link_name_len(&mut buf, name_bytes.len(), size_flag)?;
    buf.extend_from_slice(name_bytes);
    buf.extend_from_slice(&info_len.to_le_bytes());
    buf.push(0);
    buf.extend_from_slice(filename.as_bytes());
    buf.push(0);
    buf.extend_from_slice(object_path.as_bytes());
    buf.push(0);
    Ok(buf)
}

fn link_name_character_set(name: &str) -> u8 {
    u8::from(!name.is_ascii())
}

fn encode_renamed_compact_link(raw: &[u8], name: &str, sizeof_addr: u8) -> Result<Vec<u8>> {
    let link = compact_link_view(raw, sizeof_addr)?;
    let old_size_flag = raw[1] & 0x03;
    let size_flag = if name.len() == link.name_size {
        old_size_flag
    } else {
        if let LinkType::UserDefined(kind) = link.link_type {
            return Err(Error::Unsupported(format!(
                "root compact relink for user-defined link type {kind} is not implemented"
            )));
        }
        link_name_size_flag(name.len())?
    };
    let prefix_end = link.name_offset - (1usize << old_size_flag);
    let mut encoded = raw[..prefix_end].to_vec();
    encoded[1] = (encoded[1] & !0x03) | size_flag;
    let char_encoding = link_name_character_set(name);
    if encoded[1] & 0x10 != 0 {
        encoded[prefix_end - 1] = char_encoding;
    } else if char_encoding != 0 {
        encoded[1] |= 0x10;
        encoded.push(char_encoding);
    }
    encode_link_name_len(&mut encoded, name.len(), size_flag)?;
    encoded.extend_from_slice(name.as_bytes());
    encoded.extend_from_slice(&raw[link.name_offset + link.name_size..]);
    Ok(encoded)
}

fn encode_renamed_link_message(
    link: &LinkMessage,
    new_name: &str,
    sizeof_addr: u8,
) -> Result<Vec<u8>> {
    match link.link_type {
        LinkType::Hard => {
            let target_addr = link.hard_link_addr.ok_or_else(|| {
                Error::InvalidFormat("hard link message is missing target address".into())
            })?;
            encode_hard_link_message(new_name, target_addr, sizeof_addr)
        }
        LinkType::Soft => {
            let target = link.soft_link_target.as_deref().ok_or_else(|| {
                Error::InvalidFormat("soft link message is missing target path".into())
            })?;
            encode_soft_link_message(new_name, target)
        }
        LinkType::External => {
            let (filename, object_path) = link.external_link.as_ref().ok_or_else(|| {
                Error::InvalidFormat("external link message is missing target".into())
            })?;
            encode_external_link_message(new_name, filename, object_path)
        }
        LinkType::UserDefined(kind) => Err(Error::Unsupported(format!(
            "root compact relink for user-defined link type {kind} is not implemented"
        ))),
    }
}

fn link_name_size_flag(len: usize) -> Result<u8> {
    match len {
        0 => Err(Error::InvalidFormat("link name cannot be empty".into())),
        1..=0xff => Ok(0),
        0x100..=0xffff => Ok(1),
        0x1_0000..=0xffff_ffff => Ok(2),
        _ => Ok(3),
    }
}

fn encode_link_name_len(out: &mut Vec<u8>, len: usize, size_flag: u8) -> Result<()> {
    let width = 1usize << (size_flag & 0x03);
    let len = u64::try_from(len)
        .map_err(|_| Error::InvalidFormat("link name length exceeds u64".into()))?;
    append_le_uint_width(out, len, width, "link name length")
}

fn append_le_uint_width(out: &mut Vec<u8>, value: u64, width: usize, context: &str) -> Result<()> {
    if !(1..=8).contains(&width) {
        return Err(Error::InvalidFormat(format!("{context} width is invalid")));
    }
    if width < 8 {
        let bits = width
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} width overflow")))?;
        if value >= (1u64 << bits) {
            return Err(Error::InvalidFormat(format!(
                "{context} does not fit in {width} bytes"
            )));
        }
    }
    out.extend_from_slice(&value.to_le_bytes()[..width]);
    Ok(())
}

fn patch_le_uint_width(
    raw: &mut [u8],
    pos: usize,
    value: u64,
    width: usize,
    context: &str,
) -> Result<()> {
    if !(1..=8).contains(&width) {
        return Err(Error::InvalidFormat(format!("{context} width is invalid")));
    }
    if width < 8 {
        let bits = width
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat(format!("{context} width overflow")))?;
        if value >= (1u64 << bits) {
            return Err(Error::InvalidFormat(format!(
                "{context} does not fit in {width} bytes"
            )));
        }
    }
    let end = pos
        .checked_add(width)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} offset overflow")))?;
    let window = raw
        .get_mut(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} field is truncated")))?;
    window.copy_from_slice(&value.to_le_bytes()[..width]);
    Ok(())
}

fn encode_dataspace_for_spec_into(out: &mut Vec<u8>, spec: &DatasetSpec<'_>) -> Result<()> {
    if spec.shape.len() > MAX_DATASPACE_RANK {
        return Err(Error::InvalidFormat(format!(
            "dataspace rank {} exceeds supported maximum {MAX_DATASPACE_RANK}",
            spec.shape.len(),
        )));
    }
    if let Some(max_shape) = spec.max_shape {
        if max_shape.len() != spec.shape.len() {
            return Err(Error::InvalidFormat(format!(
                "max shape rank {} does not match dataset rank {}",
                max_shape.len(),
                spec.shape.len()
            )));
        }
        for (idx, (&dim, &max_dim)) in spec.shape.iter().zip(max_shape.iter()).enumerate() {
            if max_dim != u64::MAX && dim > max_dim {
                return Err(Error::InvalidFormat(format!(
                    "dataset dimension {idx} size {dim} exceeds max dimension {max_dim}"
                )));
            }
        }
    }

    if spec.shape.is_empty() {
        out.extend_from_slice(&[2, 0, 0, 0]);
    } else {
        let ndims = u8::try_from(spec.shape.len())
            .map_err(|_| Error::InvalidFormat("dataspace rank exceeds u8".into()))?;
        out.push(2);
        out.push(ndims);
        out.push(if spec.max_shape.is_some() { 0x01 } else { 0 });
        out.push(1);
        for &dim in spec.shape {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        if let Some(max_shape) = spec.max_shape {
            for &dim in max_shape {
                out.extend_from_slice(&dim.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn encode_contiguous_layout_into(
    out: &mut Vec<u8>,
    data_addr: u64,
    data_size: u64,
    sizeof_addr: u8,
    sizeof_size: u8,
) -> Result<()> {
    out.push(3);
    out.push(1);
    append_encoded_addr(out, data_addr, sizeof_addr)?;
    append_le_uint_width(
        out,
        data_size,
        usize::from(sizeof_size),
        "dataset data size",
    )
}

fn encode_fill_value_message_into(
    out: &mut Vec<u8>,
    fill: Option<FillValueSpec<'_>>,
    contains_vlen: bool,
) -> Result<()> {
    if contains_vlen && fill.is_some_and(|fill| fill.fill_time == 1) {
        // H5D_FILL_TIME_NEVER with variable-length data (H5D__create).
        return Err(Error::InvalidFormat(
            "fill time NEVER is not allowed for datatypes with variable-length data".into(),
        ));
    }
    let Some(fill) = fill else {
        out.extend_from_slice(&[3, 0x09]);
        return Ok(());
    };
    if fill.alloc_time > 3 {
        return Err(Error::InvalidFormat(format!(
            "fill allocation time {} exceeds 2-bit field",
            fill.alloc_time
        )));
    }
    if fill.fill_time > 3 {
        return Err(Error::InvalidFormat(format!(
            "fill write time {} exceeds 2-bit field",
            fill.fill_time
        )));
    }

    let mut flags = fill.alloc_time | (fill.fill_time << 2);
    out.push(3);
    if let Some(value) = fill.value {
        flags |= 0x20;
        out.push(flags);
        out.extend_from_slice(
            &u32::try_from(value.len())
                .map_err(|_| Error::InvalidFormat("fill-value payload length exceeds u32".into()))?
                .to_le_bytes(),
        );
        out.extend_from_slice(value);
    } else {
        // No value: libhdf5's default (zeros), as in the file writer.
        out.push(flags);
    }
    Ok(())
}

fn append_encoded_addr(out: &mut Vec<u8>, value: u64, sizeof_addr: u8) -> Result<()> {
    let width = usize::from(sizeof_addr);
    if !(1..=8).contains(&width) {
        return Err(Error::InvalidFormat(format!(
            "address field width {sizeof_addr} is invalid"
        )));
    }
    if value == crate::io::reader::UNDEF_ADDR {
        out.extend(std::iter::repeat_n(0xff, width));
        return Ok(());
    }
    append_le_uint_width(out, value, width, "address value")
}

fn validate_dataset_data_len(spec: &DatasetSpec<'_>) -> Result<()> {
    let dtype_size = usize::try_from(spec.dtype.size())
        .map_err(|_| Error::InvalidFormat("dataset datatype size exceeds usize".into()))?;
    if dtype_size == 0 {
        return Err(Error::InvalidFormat(
            "dataset datatype size must be nonzero".into(),
        ));
    }
    let expected_count = shape_element_count(spec.shape)?;
    let expected_bytes = usize::try_from(expected_count)
        .map_err(|_| Error::InvalidFormat("dataset element count exceeds usize".into()))?
        .checked_mul(dtype_size)
        .ok_or_else(|| Error::InvalidFormat("dataset byte size overflow".into()))?;
    if expected_bytes != spec.data.len() {
        return Err(Error::InvalidFormat(format!(
            "dataset byte length {} does not match shape element count {expected_count} * datatype size {dtype_size}",
            spec.data.len()
        )));
    }
    Ok(())
}

fn shape_element_count(shape: &[u64]) -> Result<u64> {
    if shape.is_empty() {
        return Ok(1);
    }
    shape.iter().try_fold(1u64, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::InvalidFormat("dataset shape element count overflow".into()))
    })
}

fn compact_link_view(raw: &[u8], sizeof_addr: u8) -> Result<CompactLinkView<'_>> {
    let mut pos = 0usize;
    let version = read_u8(raw, &mut pos, "link message version")?;
    if version != 1 {
        return Err(Error::InvalidFormat(format!(
            "link message version {version}"
        )));
    }
    let flags = read_u8(raw, &mut pos, "link message flags")?;
    if flags & !0x1f != 0 {
        return Err(Error::InvalidFormat(format!(
            "link message flags {flags:#x} are invalid"
        )));
    }
    let name_len_size = 1usize << (flags & 0x03);
    let link_type = if flags & 0x08 != 0 {
        match read_u8(raw, &mut pos, "link message link type")? {
            0 => LinkType::Hard,
            1 => LinkType::Soft,
            64 => LinkType::External,
            65..=u8::MAX => LinkType::UserDefined(raw[pos - 1]),
            other => return Err(Error::InvalidFormat(format!("invalid link type {other}"))),
        }
    } else {
        LinkType::Hard
    };
    if flags & 0x04 != 0 {
        advance_pos(raw, &mut pos, 8, "link creation order")?;
    }
    let char_encoding = if flags & 0x10 != 0 {
        read_u8(raw, &mut pos, "link message character encoding")?
    } else {
        0
    };
    if char_encoding > 1 {
        return Err(Error::InvalidFormat(format!(
            "invalid link character encoding {char_encoding}"
        )));
    }
    let name_size = usize::try_from(read_le_u64(
        raw,
        &mut pos,
        name_len_size,
        "link name length",
    )?)
    .map_err(|_| Error::InvalidFormat("link name length overflows usize".into()))?;
    if name_size == 0 {
        return Err(Error::InvalidFormat("invalid link name length".into()));
    }
    ensure_available(raw, pos, name_size, "link name")?;
    let name_offset = pos;
    let name = str::from_utf8(&raw[name_offset..name_offset + name_size])
        .map_err(|_| Error::InvalidFormat("link name is not valid UTF-8".into()))?;
    advance_pos(raw, &mut pos, name_size, "link name")?;

    let mut hard_link_addr_offset = None;
    let hard_link_addr = match link_type {
        LinkType::Hard => {
            hard_link_addr_offset = Some(pos);
            Some(read_le_u64(
                raw,
                &mut pos,
                usize::from(sizeof_addr),
                "hard link address",
            )?)
        }
        LinkType::Soft => {
            let target_len =
                usize::try_from(read_le_u64(raw, &mut pos, 2, "soft link target length")?)
                    .map_err(|_| Error::InvalidFormat("soft link target length overflow".into()))?;
            if target_len == 0 {
                return Err(Error::InvalidFormat("invalid soft link length".into()));
            }
            ensure_available(raw, pos, target_len, "soft link target")?;
            str::from_utf8(&raw[pos..pos + target_len])
                .map_err(|_| Error::InvalidFormat("soft link target is not valid UTF-8".into()))?;
            advance_pos(raw, &mut pos, target_len, "soft link target")?;
            None
        }
        LinkType::External => {
            let info_len =
                usize::try_from(read_le_u64(raw, &mut pos, 2, "external link info length")?)
                    .map_err(|_| {
                        Error::InvalidFormat("external link info length overflow".into())
                    })?;
            if info_len < 3 {
                return Err(Error::InvalidFormat(
                    "external link info is too short".into(),
                ));
            }
            validate_external_link_info(&raw[pos..], info_len)?;
            advance_pos(raw, &mut pos, info_len, "external link info")?;
            None
        }
        LinkType::UserDefined(_) => None,
    };

    Ok(CompactLinkView {
        name,
        name_offset,
        name_size,
        link_type,
        hard_link_addr,
        hard_link_addr_offset,
    })
}

fn encode_link_name_in_place<'a>(
    raw: &'a mut [u8],
    name_offset: usize,
    name_size: usize,
    name: &str,
) -> Result<&'a [u8]> {
    let name_field = raw
        .get_mut(
            name_offset
                ..name_offset.checked_add(name_size).ok_or_else(|| {
                    Error::InvalidFormat("link name field offset overflow".into())
                })?,
        )
        .ok_or_else(|| Error::InvalidFormat("link name field exceeds message".into()))?;
    if name.len() != name_size {
        return Err(Error::Unsupported(
            "in-place link rename cannot grow or shrink the encoded name field".into(),
        ));
    }
    name_field.copy_from_slice(name.as_bytes());
    Ok(name_field)
}

fn validate_external_link_info(raw: &[u8], info_len: usize) -> Result<()> {
    ensure_available(raw, 0, info_len, "external link info")?;
    let info = &raw[..info_len];
    if info[0] != 0 {
        return Err(Error::InvalidFormat(format!(
            "external link version {}",
            info[0]
        )));
    }
    let rest = &info[1..];
    let first_nul = rest.iter().position(|&byte| byte == 0).ok_or_else(|| {
        Error::InvalidFormat("external link filename is missing terminator".into())
    })?;
    let filename = &rest[..first_nul];
    let obj_path = &rest[first_nul + 1..];
    if obj_path.last() != Some(&0) {
        return Err(Error::InvalidFormat(
            "external link object path is missing terminator".into(),
        ));
    }
    str::from_utf8(filename)
        .map_err(|_| Error::InvalidFormat("external link filename is not valid UTF-8".into()))?;
    str::from_utf8(&obj_path[..obj_path.len() - 1])
        .map_err(|_| Error::InvalidFormat("external link object path is not valid UTF-8".into()))?;
    Ok(())
}

fn checked_window<'a>(data: &'a [u8], pos: usize, len: usize, context: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    data.get(pos..end)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} is truncated")))
}

fn read_u32_le_at(raw: &[u8], pos: usize, context: &str) -> Result<u32> {
    let bytes = checked_window(raw, pos, 4, context)?;
    let bytes: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidFormat(format!("{context} is truncated")))?;
    Ok(u32::from_le_bytes(bytes))
}

fn direct_block_checksum_pos(heap: &FractalHeapHeader, sizeof_addr: u8) -> Result<usize> {
    let offset_bytes = fractal_heap_offset_width(heap)?;
    5usize
        .checked_add(usize::from(sizeof_addr))
        .and_then(|pos| pos.checked_add(offset_bytes))
        .ok_or_else(|| Error::InvalidFormat("direct block checksum position overflow".into()))
}

fn fractal_heap_offset_width(heap: &FractalHeapHeader) -> Result<usize> {
    let max_heap_size = usize::from(heap.max_heap_size);
    let offset_bytes = max_heap_size
        .checked_add(7)
        .ok_or_else(|| Error::InvalidFormat("dense link heap offset width overflow".into()))?
        / 8;
    if offset_bytes == 0 || offset_bytes > 8 {
        return Err(Error::Unsupported(format!(
            "dense link heap offset width {offset_bytes} is unsupported"
        )));
    }
    Ok(offset_bytes)
}

fn dense_link_name_hash(name: &str) -> u32 {
    crate::format::checksum::checksum_lookup3(name.as_bytes(), 0)
}

fn ensure_available(data: &[u8], pos: usize, len: usize, context: &str) -> Result<()> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} length overflow")))?;
    if end > data.len() {
        return Err(Error::InvalidFormat(format!("{context} is truncated")));
    }
    Ok(())
}

fn advance_pos(data: &[u8], pos: &mut usize, len: usize, context: &str) -> Result<()> {
    ensure_available(data, *pos, len, context)?;
    *pos = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat(format!("{context} position overflow")))?;
    Ok(())
}

fn read_u8(data: &[u8], pos: &mut usize, context: &str) -> Result<u8> {
    ensure_available(data, *pos, 1, context)?;
    let value = data[*pos];
    advance_pos(data, pos, 1, context)?;
    Ok(value)
}

fn read_le_u64(data: &[u8], pos: &mut usize, size: usize, context: &str) -> Result<u64> {
    if !(1..=8).contains(&size) {
        return Err(Error::InvalidFormat(format!(
            "{context} has invalid byte width {size}"
        )));
    }
    ensure_available(data, *pos, size, context)?;
    let mut val = 0u64;
    for (idx, byte) in data[*pos..*pos + size].iter().enumerate() {
        val |= u64::from(*byte) << (idx * 8);
    }
    advance_pos(data, pos, size, context)?;
    Ok(val)
}
