use std::io::{Cursor, Seek, SeekFrom};

use crate::engine::writer::encode_global_heap_collection;
use crate::error::{Error, Result};
use crate::format::global_heap::{
    global_heap_collection_repeat_limit, read_global_heap_object, GlobalHeapRef,
};
use crate::format::messages::datatype::{DatatypeClass, DatatypeMessage};
use crate::format::messages::fill_value::FILL_TIME_NEVER;
use crate::hl::dataset::DatasetInfo;
use crate::io::reader::{is_undef_addr, HdfReader};

use super::MutableFile;

pub(super) const ALLOC_TIME_EARLY: u8 = 1;

pub(super) enum ResizeChunkFill {
    Fixed(Vec<u8>),
    Heap {
        descriptor: Vec<u8>,
        payload: Vec<u8>,
        max_batch: usize,
    },
}

impl MutableFile {
    pub(super) fn prepare_early_storage_fill(
        &self,
        info: &DatasetInfo,
        element_size: usize,
    ) -> Result<Option<ResizeChunkFill>> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        // HDF5 initializes early filtered chunks even when fill time is NEVER.
        if filtered
            || info
                .fill_value
                .as_ref()
                .is_some_and(|fill| fill.fill_time != FILL_TIME_NEVER && fill.defined)
        {
            self.prepare_resize_chunk_fill(info, element_size).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn prepare_resize_chunk_fill(
        &self,
        info: &DatasetInfo,
        element_size: usize,
    ) -> Result<ResizeChunkFill> {
        let value = match info
            .fill_value
            .as_ref()
            .and_then(|fill| fill.value.as_deref())
        {
            Some(value) if value.len() == element_size => value.to_vec(),
            Some(value) => {
                return Err(Error::Unsupported(format!(
                    "fill value size {} does not match element size {element_size}",
                    value.len(),
                )));
            }
            None => {
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(element_size).map_err(|err| {
                    Error::InvalidFormat(format!("default fill value allocation failed: {err}"))
                })?;
                bytes.resize(element_size, 0);
                return Ok(ResizeChunkFill::Fixed(bytes));
            }
        };
        if value.iter().all(|&byte| byte == 0) {
            return Ok(ResizeChunkFill::Fixed(value));
        }
        let dtype = &info.datatype;
        if !dtype.is_variable_length() {
            if contains_live_vlen(dtype, &value)? {
                return Err(Error::Unsupported(
                    "resizing chunks with a nested variable-length fill value is unsupported"
                        .into(),
                ));
            }
            return Ok(ResizeChunkFill::Fixed(value));
        }

        let stored_item_size = if dtype.is_variable_string() {
            1
        } else {
            let base = dtype.vlen_base()?.ok_or_else(|| {
                Error::InvalidFormat("variable-length fill is missing its base datatype".into())
            })?;
            if matches!(
                base.class,
                DatatypeClass::VarLen
                    | DatatypeClass::Compound
                    | DatatypeClass::Array
                    | DatatypeClass::Reference
            ) {
                return Err(Error::Unsupported(
                    "resizing chunks with a variable-length fill over a composite or reference type is unsupported".into(),
                ));
            }
            Self::u64_to_usize(u64::from(base.size), "variable-length fill base size")?
        };

        let addr_width = usize::from(self.superblock.sizeof_addr);
        if value.len() != addr_width + 8 {
            return Err(Error::InvalidFormat(
                "variable-length fill descriptor size does not match file address width".into(),
            ));
        }
        let mut reader = HdfReader::new(Cursor::new(&value));
        reader.set_sizeof_addr(self.superblock.sizeof_addr);
        let count =
            Self::u64_to_usize(u64::from(reader.read_u32()?), "variable-length fill count")?;
        let collection_addr = reader.read_addr()?;
        let object_index = reader.read_u32()?;
        if collection_addr == 0 || is_undef_addr(collection_addr) || object_index == 0 {
            return Err(Error::InvalidFormat(
                "variable-length fill descriptor has no heap object".into(),
            ));
        }
        let payload = {
            let mut guard = self.inner.lock();
            read_global_heap_object(
                &mut guard.reader,
                &GlobalHeapRef {
                    collection_addr,
                    object_index,
                },
            )?
        };
        let needed = count.checked_mul(stored_item_size).ok_or_else(|| {
            Error::InvalidFormat("variable-length fill payload size overflow".into())
        })?;
        if payload.len() < needed {
            return Err(Error::InvalidFormat(
                "variable-length fill payload is shorter than its descriptor".into(),
            ));
        }
        let max_batch =
            global_heap_collection_repeat_limit(payload.len(), self.superblock.sizeof_size)?;
        Ok(ResizeChunkFill::Heap {
            descriptor: value,
            payload,
            max_batch,
        })
    }

    /// Fill discarded slots and return any heap images to append before the
    /// chunk is published. Each variable-length value owns a separate object.
    pub(super) fn stage_resize_chunk_fill(
        &mut self,
        chunk: &mut [u8],
        chunk_dims: &[usize],
        retained: &[usize],
        fill: &ResizeChunkFill,
    ) -> Result<Vec<u8>> {
        let (descriptor, payload, max_batch) = match fill {
            ResizeChunkFill::Fixed(value) => {
                visit_chunk_outside_prefix(chunk, chunk_dims, retained, &mut |span| {
                    for element in span.chunks_exact_mut(value.len()) {
                        element.copy_from_slice(value);
                    }
                });
                return Ok(Vec::new());
            }
            ResizeChunkFill::Heap {
                descriptor,
                payload,
                max_batch,
            } => (descriptor, payload, *max_batch),
        };
        let mut count = chunk.len() / descriptor.len() - retained.iter().product::<usize>();
        if count == 0 {
            return Ok(Vec::new());
        }
        let eof = self.write_handle.seek(SeekFrom::End(0))?;
        let mut heap_images = vec![0; ((8 - eof % 8) % 8) as usize];
        let mut descriptors = Vec::new();
        let addr_width = usize::from(self.superblock.sizeof_addr);
        while count > 0 {
            let batch = count.min(max_batch);
            let objects = vec![payload.as_slice(); batch];
            let image = encode_global_heap_collection(&objects, self.superblock.sizeof_size)?;
            let physical = eof
                .checked_add(Self::usize_to_u64(
                    heap_images.len(),
                    "variable-length fill heap offset",
                )?)
                .ok_or_else(|| {
                    Error::InvalidFormat("variable-length fill heap address overflow".into())
                })?;
            let address = self.logical_addr_from_physical(physical, "variable-length fill heap")?;
            let mut encoded = [0; 8];
            let encoded_addr = Self::encode_uint_le_into(
                address,
                &mut encoded,
                addr_width,
                "variable-length fill heap",
            )?;
            if encoded_addr.iter().all(|&byte| byte == u8::MAX) {
                return Err(Error::InvalidFormat(
                    "variable-length fill heap address is undefined".into(),
                ));
            }
            let image_end = physical
                .checked_add(Self::usize_to_u64(
                    image.len(),
                    "variable-length fill heap size",
                )?)
                .ok_or_else(|| {
                    Error::InvalidFormat("variable-length fill heap end overflow".into())
                })?;
            let mut end_bytes = [0; 8];
            let encoded_end = Self::encode_uint_le_into(
                image_end,
                &mut end_bytes,
                addr_width,
                "variable-length fill heap end",
            )?;
            if encoded_end.iter().all(|&byte| byte == u8::MAX) {
                return Err(Error::InvalidFormat(
                    "variable-length fill heap end exceeds file address range".into(),
                ));
            }
            for index in 1..=batch as u32 {
                descriptors.extend_from_slice(&descriptor[..4]);
                descriptors.extend_from_slice(encoded_addr);
                descriptors.extend_from_slice(&index.to_le_bytes());
            }
            heap_images.extend_from_slice(&image);
            count -= batch;
        }

        let mut values = descriptors.as_slice();
        visit_chunk_outside_prefix(chunk, chunk_dims, retained, &mut |span| {
            let (fill, rest) = values.split_at(span.len());
            span.copy_from_slice(fill);
            values = rest;
        });
        Ok(heap_images)
    }
}

fn contains_live_vlen(dtype: &DatatypeMessage, value: &[u8]) -> Result<bool> {
    match dtype.class {
        DatatypeClass::VarLen => Ok(value.iter().any(|&byte| byte != 0)),
        DatatypeClass::Array => {
            let base = dtype.array_base()?;
            let size = MutableFile::u64_to_usize(u64::from(base.size), "fill array item size")?;
            for entry in value.chunks_exact(size) {
                if contains_live_vlen(&base, entry)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        DatatypeClass::Compound => {
            for member in dtype.compound_fields_iter()? {
                let member = member?;
                let start = member.byte_offset;
                let bytes = value.get(start..start + member.size).ok_or_else(|| {
                    Error::InvalidFormat("compound fill member exceeds its record size".into())
                })?;
                if contains_live_vlen(&member.datatype, bytes)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

fn visit_chunk_outside_prefix(
    chunk: &mut [u8],
    chunk_dims: &[usize],
    retained: &[usize],
    visit: &mut impl FnMut(&mut [u8]),
) {
    if chunk_dims == retained {
        return;
    }
    let stride = chunk.len() / chunk_dims[0];
    let (prefix, discarded) = chunk.split_at_mut(retained[0] * stride);
    visit(discarded);
    if chunk_dims[1..] != retained[1..] {
        for block in prefix.chunks_exact_mut(stride) {
            visit_chunk_outside_prefix(block, &chunk_dims[1..], &retained[1..], visit);
        }
    }
}
