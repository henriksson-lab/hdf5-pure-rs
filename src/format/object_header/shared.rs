use std::io::{Cursor, Read, Seek};

use crate::engine::object_api::{SharedMessageReference, H5O_SHARED_DECODE_WITH_CONTEXT};
use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::format::fractal_heap::FractalHeapHeader;
use crate::io::reader::{is_undef_addr, HdfReader};

use super::msg::decode_shared_message_table_reference;
use super::{
    ObjectHeader, MSG_ATTRIBUTE, MSG_DATASPACE, MSG_DATATYPE, MSG_FILL_VALUE, MSG_FILL_VALUE_OLD,
    MSG_FILTER_PIPELINE, MSG_FLAG_SHARED, MSG_SHARED_MSG_TABLE,
};

/// Largest list cutoff of a shared-message index (`H5O_SHMESG_MAX_LIST_SIZE`).
const H5O_SHMESG_MAX_LIST_SIZE: u32 = 5000;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SharedMessageIndex {
    pub(crate) type_flags: u16,
    pub(crate) minimum_message_size: u32,
    pub(crate) max_list: u16,
    pub(crate) min_btree: u16,
    /// `H5SM_index_type_t`: 0 = list, 1 = v2 B-tree.
    pub(crate) index_kind: u8,
    heap_addr: u64,
}

pub(crate) fn resolve_shared_payload<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    msg_type: u16,
    raw_reference: &[u8],
) -> Result<Vec<u8>> {
    with_saved_position(reader, |reader| {
        let decode = |bytes: &[u8], reader: &HdfReader<R>| {
            H5O_SHARED_DECODE_WITH_CONTEXT(bytes, reader.sizeof_addr(), reader.sizeof_size())
        };
        let mut reference = decode(raw_reference, reader)?;
        let mut visited = [0; 32];
        for next in 0..visited.len() {
            let addr = match reference {
                SharedMessageReference::V1 { addr, .. }
                | SharedMessageReference::V2 { addr, .. }
                | SharedMessageReference::V3Committed { addr } => addr,
                SharedMessageReference::V3Sohm { heap_id } => {
                    return read_sohm_payload(reader, msg_type, &heap_id);
                }
            };
            if visited[..next].contains(&addr) {
                return Err(Error::InvalidFormat(
                    "committed message references contain a cycle".into(),
                ));
            }
            visited[next] = addr;

            let header = ObjectHeader::read_at(reader, addr)?;
            let message = header
                .messages
                .into_iter()
                .find(|message| message.msg_type == msg_type)
                .ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "committed object header has no message of type {msg_type:#06x}"
                    ))
                })?;
            if message.flags & MSG_FLAG_SHARED == 0 {
                return Ok(message.data);
            }
            reference = decode(&message.data, reader)?;
        }
        Err(Error::InvalidFormat(
            "committed message reference limit exceeded".into(),
        ))
    })
}

pub(crate) fn resolve_sohm_payload<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    msg_type: u16,
    heap_id: &[u8; 8],
) -> Result<Vec<u8>> {
    with_saved_position(reader, |reader| {
        read_sohm_payload(reader, msg_type, heap_id)
    })
}

fn read_sohm_payload<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    msg_type: u16,
    heap_id: &[u8; 8],
) -> Result<Vec<u8>> {
    let type_flag = match msg_type {
        MSG_FILL_VALUE_OLD => 1 << MSG_FILL_VALUE,
        MSG_DATASPACE | MSG_DATATYPE | MSG_FILL_VALUE | MSG_FILTER_PIPELINE | MSG_ATTRIBUTE => {
            1 << msg_type
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "shared object-header message type {msg_type:#06x}"
            )));
        }
    };
    let heap_addr = read_shared_message_indexes(reader)?
        .iter()
        .find(|index| index.type_flags & type_flag != 0)
        .map(|index| index.heap_addr)
        .filter(|&addr| !is_undef_addr(addr))
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "shared object-header message type {msg_type:#06x} has no heap"
            ))
        })?;
    let heap = FractalHeapHeader::read_at(reader, heap_addr)?;
    if usize::from(heap.heap_id_len) != heap_id.len() {
        return Err(Error::InvalidFormat(
            "shared object-header heap ID has the wrong width".into(),
        ));
    }
    heap.read_managed_object(reader, heap_id)
}

pub(crate) fn read_shared_message_indexes<R: Read + Seek>(
    reader: &mut HdfReader<R>,
) -> Result<&[SharedMessageIndex]> {
    if reader.shared_message_indexes.is_none() {
        let indexes = with_saved_position(reader, read_shared_message_table)?;
        reader.shared_message_indexes = Some(indexes);
    }
    Ok(reader.shared_message_indexes.as_deref().unwrap_or_default())
}

fn read_shared_message_table<R: Read + Seek>(
    reader: &mut HdfReader<R>,
) -> Result<Vec<SharedMessageIndex>> {
    let Some(ext_addr) = reader.superblock_extension() else {
        return Ok(Vec::new());
    };
    let ext_header = ObjectHeader::read_at(reader, ext_addr)?;
    let Some(table) = ext_header
        .messages
        .iter()
        .find(|message| message.msg_type == MSG_SHARED_MSG_TABLE)
    else {
        return Ok(Vec::new());
    };
    let addr_width = reader.sizeof_addr();
    let (table_addr, index_count) = decode_shared_message_table_reference(&table.data, addr_width)?;
    let count = usize::from(index_count);
    let address_bytes = 2 * usize::from(addr_width);
    let native_len = 8 + count * (14 + address_bytes);
    let legacy_len = 8 + count * (16 + address_bytes);

    reader.seek(table_addr)?;
    let mut image = vec![0; native_len];
    reader.read_bytes_into(&mut image)?;
    if !image.starts_with(b"SMTB") {
        return Err(Error::InvalidFormat(
            "shared-message master table has an invalid signature".into(),
        ));
    }
    let legacy = !valid_table_checksum(&image);
    if legacy {
        // Earlier Rust writers emitted an empty table with four-byte message
        // counts. Its checksum covers two more bytes per index than native.
        let file_len = reader.len()?;
        if table_addr
            .checked_add(legacy_len as u64)
            .is_none_or(|end| end > file_len)
        {
            return Err(Error::InvalidFormat(
                "shared-message master table checksum mismatch".into(),
            ));
        }
        image.resize(legacy_len, 0);
        reader.read_bytes_into(&mut image[native_len..])?;
        if !valid_table_checksum(&image) {
            return Err(Error::InvalidFormat(
                "shared-message master table checksum mismatch".into(),
            ));
        }
    }

    let mut index_reader = HdfReader::new(Cursor::new(&image[4..image.len() - 4]));
    index_reader.set_sizeof_addr(addr_width);
    let mut indexes = Vec::with_capacity(count);
    for _ in 0..count {
        let version = index_reader.read_u8()?;
        if version != 0 {
            return Err(Error::Unsupported(format!(
                "shared-message index version {version}"
            )));
        }
        let kind = index_reader.read_u8()?;
        if kind > 1 {
            return Err(Error::InvalidFormat(format!(
                "shared-message index type {kind} is invalid"
            )));
        }
        let type_flags = index_reader.read_u16()?;
        let minimum_message_size = index_reader.read_u32()?;
        let max_list = index_reader.read_u16()?;
        if u32::from(max_list) > H5O_SHMESG_MAX_LIST_SIZE {
            return Err(Error::InvalidFormat(
                "SOHM list max value greater than H5O_SHMESG_MAX_LIST_SIZE".into(),
            ));
        }
        let min_btree = index_reader.read_u16()?;
        let entries = if legacy {
            index_reader.read_u32()?
        } else {
            u32::from(index_reader.read_u16()?)
        };
        let index_addr = index_reader.read_addr()?;
        let heap_addr = index_reader.read_addr()?;
        if legacy && (entries != 0 || !is_undef_addr(index_addr) || !is_undef_addr(heap_addr)) {
            return Err(Error::InvalidFormat(
                "shared-message master table checksum mismatch".into(),
            ));
        }
        indexes.push(SharedMessageIndex {
            type_flags,
            minimum_message_size,
            max_list,
            min_btree,
            index_kind: kind,
            heap_addr,
        });
    }
    Ok(indexes)
}

fn valid_table_checksum(image: &[u8]) -> bool {
    let (payload, checksum) = image.split_at(image.len() - 4);
    checksum == checksum_metadata(payload).to_le_bytes()
}

fn with_saved_position<R: Read + Seek, T>(
    reader: &mut HdfReader<R>,
    operation: impl FnOnce(&mut HdfReader<R>) -> Result<T>,
) -> Result<T> {
    let position = reader.position()?;
    let result = operation(reader);
    let restored = reader.seek(position);
    let value = result?;
    restored?;
    Ok(value)
}
