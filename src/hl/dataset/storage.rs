use std::fs;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::format::local_heap::LocalHeap;
use crate::io::reader::HdfReader;

use super::{
    u64_from_usize, usize_from_u64, Dataset, DatasetAccess, DatasetInfo, ExternalFileList,
};

type SelectionPointVisitor<'a> = dyn FnMut(&[u64]) -> Result<()> + 'a;

impl Dataset {
    pub(super) fn read_external_raw_data_into<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        origin: Option<&Path>,
        access: &DatasetAccess,
        info: &DatasetInfo,
        output: &mut [u8],
    ) -> Result<()> {
        Self::read_external_raw_range_into(reader, origin, access, info, 0, output)
    }

    pub(super) fn read_external_raw_range_into<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        origin: Option<&Path>,
        access: &DatasetAccess,
        info: &DatasetInfo,
        byte_offset: u64,
        output: &mut [u8],
    ) -> Result<()> {
        let external = info.external_file_list.as_ref().ok_or_else(|| {
            Error::InvalidFormat("contiguous dataset has no external file list".into())
        })?;
        if output.is_empty() {
            return Ok(());
        }
        let heap = LocalHeap::read_at(reader, external.heap_addr)?;
        let mut staged = Vec::new();
        staged.try_reserve_exact(output.len()).map_err(|err| {
            Error::InvalidFormat(format!("external raw data allocation failed: {err}"))
        })?;
        staged.resize(output.len(), 0);
        Self::read_external_raw_range(external, &heap, origin, access, byte_offset, &mut staged)?;
        output.copy_from_slice(&staged);
        Ok(())
    }

    /// Before a whole-dataset buffer is allocated: the external file list
    /// must cover `total_bytes`, and each file it reads from must open.
    pub(super) fn check_external_raw_storage<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        origin: Option<&Path>,
        access: &DatasetAccess,
        info: &DatasetInfo,
        total_bytes: u64,
    ) -> Result<()> {
        let Some(external) = info.external_file_list.as_ref() else {
            return Ok(());
        };
        let heap = LocalHeap::read_at(reader, external.heap_addr)?;
        let mut remaining = total_bytes;
        for entry in &external.entries {
            if remaining == 0 {
                break;
            }
            let name_offset = usize_from_u64(entry.name_offset, "external file name offset")?;
            let path =
                Self::resolve_external_raw_file_path(origin, access, heap.get_str(name_offset)?)?;
            fs::File::open(&path).map_err(|err| {
                Error::InvalidFormat(format!(
                    "cannot open external raw data file {}: {err}",
                    path.display()
                ))
            })?;
            remaining = remaining.saturating_sub(entry.size);
        }
        if remaining != 0 {
            return Err(Error::InvalidFormat(format!(
                "external raw data storage covers {} of {total_bytes} bytes",
                total_bytes - remaining
            )));
        }
        Ok(())
    }

    pub(super) fn read_external_raw_selection(
        &self,
        info: &DatasetInfo,
        access: &DatasetAccess,
        element_size: usize,
        visit_points: impl FnOnce(&mut SelectionPointVisitor<'_>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let external = info.external_file_list.as_ref().ok_or_else(|| {
            Error::InvalidFormat("contiguous dataset has no external file list".into())
        })?;
        let mut guard = self.inner.lock();
        let origin = guard.origins.open_dir.clone();
        let mut heap = None;
        let mut raw = Vec::new();
        visit_contiguous_selection_runs(
            &info.dataspace.dims,
            element_size,
            visit_points,
            |offset, len| {
                let heap = match heap {
                    Some(ref heap) => heap,
                    None => heap.insert(LocalHeap::read_at(&mut guard.reader, external.heap_addr)?),
                };
                let start = raw.len();
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidFormat("external selection output size overflow".into())
                })?;
                raw.try_reserve(len).map_err(|err| {
                    Error::InvalidFormat(format!("external selection allocation failed: {err}"))
                })?;
                raw.resize(end, 0);
                Self::read_external_raw_range(
                    external,
                    heap,
                    origin.as_deref(),
                    access,
                    offset,
                    &mut raw[start..end],
                )
            },
        )?;
        Ok(raw)
    }

    /// Read into staging storage whose untouched bytes already contain zeroes.
    fn read_external_raw_range(
        external: &ExternalFileList,
        heap: &LocalHeap,
        origin: Option<&Path>,
        access: &DatasetAccess,
        byte_offset: u64,
        output: &mut [u8],
    ) -> Result<()> {
        let total_bytes = output.len();
        let mut remaining = u64_from_usize(total_bytes, "external raw data read length")?;
        byte_offset
            .checked_add(remaining)
            .ok_or_else(|| Error::InvalidFormat("external raw data read range overflow".into()))?;

        let mut output_offset = 0usize;
        let mut skip = byte_offset;
        for entry in &external.entries {
            if remaining == 0 {
                break;
            }
            let span = if entry.size == u64::MAX {
                remaining
            } else {
                if skip >= entry.size {
                    skip -= entry.size;
                    continue;
                }
                remaining.min(entry.size - skip)
            };
            let physical_offset = entry.file_offset.checked_add(skip).ok_or_else(|| {
                Error::InvalidFormat("external raw data file offset overflow".into())
            })?;
            let read_len = usize_from_u64(span, "external raw data member read length")?;
            let name_offset = usize_from_u64(entry.name_offset, "external file name offset")?;
            let file_name = heap.get_str(name_offset)?;
            let path = Self::resolve_external_raw_file_path(origin, access, file_name)?;
            let mut file = fs::File::open(&path)?;
            file.seek(std::io::SeekFrom::Start(physical_offset))?;
            let mut dst = external_output_window(output, output_offset, read_len)?;
            while !dst.is_empty() {
                match file.read(dst) {
                    // This member still owns the remainder of its logical
                    // span, even though its physical file ends here.
                    Ok(0) => break,
                    Ok(count) => dst = &mut dst[count..],
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.into()),
                }
            }
            remaining -= span;
            output_offset += read_len;
            skip = 0;
        }
        if remaining != 0 {
            return Err(Error::InvalidFormat(format!(
                "external raw data storage covers {output_offset} of {total_bytes} bytes"
            )));
        }
        Ok(())
    }

    fn resolve_external_raw_file_path(
        origin: Option<&Path>,
        access: &DatasetAccess,
        file_name: &str,
    ) -> Result<PathBuf> {
        let path = Path::new(file_name);
        if path.is_absolute() {
            return Ok(path.to_path_buf());
        }
        let env_prefix = std::env::var_os("HDF5_EXTFILE_PREFIX").filter(|value| !value.is_empty());
        if let Some(prefix) = env_prefix
            .as_deref()
            .map(Path::new)
            .or_else(|| access.efile_prefix())
        {
            const ORIGIN: &str = "${ORIGIN}";
            let origin_suffix = prefix.strip_prefix(ORIGIN).ok().or_else(|| {
                let suffix = prefix.to_str()?.strip_prefix(ORIGIN)?;
                Some(Path::new(
                    suffix.trim_start_matches(std::path::is_separator),
                ))
            });
            if let Some(suffix) = origin_suffix {
                let base = origin.ok_or_else(|| {
                    Error::Unsupported(
                        "external raw-storage ${ORIGIN} prefix has no base file path".into(),
                    )
                })?;
                return Ok(base.join(suffix).join(path));
            }
            return Ok(prefix.join(path));
        }
        let base = origin.ok_or_else(|| {
            Error::Unsupported("relative external raw data file has no base file path".into())
        })?;
        Ok(base.join(path))
    }
}

pub(super) fn visit_contiguous_selection_runs(
    shape: &[u64],
    element_size: usize,
    visit_points: impl FnOnce(&mut SelectionPointVisitor<'_>) -> Result<()>,
    mut emit_run: impl FnMut(u64, usize) -> Result<()>,
) -> Result<()> {
    let element_bytes = u64_from_usize(element_size, "selection datatype size")?;
    let mut run_addr = 0u64;
    let mut run_len = 0usize;
    visit_points(&mut |coords| {
        let addr = coords
            .iter()
            .zip(shape)
            .try_fold(0u64, |index, (&coord, &extent)| {
                index.checked_mul(extent)?.checked_add(coord)
            })
            .and_then(|index| index.checked_mul(element_bytes))
            .ok_or_else(|| Error::InvalidFormat("selection byte offset overflow".into()))?;
        let size = u64_from_usize(run_len, "selection run length")?;
        if run_len != 0 && run_addr.checked_add(size) != Some(addr) {
            emit_run(run_addr, run_len)?;
            run_len = 0;
        }
        if run_len == 0 {
            run_addr = addr;
        }
        run_len = run_len
            .checked_add(element_size)
            .ok_or_else(|| Error::InvalidFormat("selection run length overflow".into()))?;
        Ok(())
    })?;
    if run_len != 0 {
        emit_run(run_addr, run_len)?;
    }
    Ok(())
}

fn external_output_window(output: &mut [u8], offset: usize, len: usize) -> Result<&mut [u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat("external raw data output range overflow".into()))?;
    output
        .get_mut(offset..end)
        .ok_or_else(|| Error::InvalidFormat("external raw data output range exceeds buffer".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_output_window_rejects_offset_overflow() {
        let mut output = [];
        let err = external_output_window(&mut output, usize::MAX, 1).unwrap_err();
        assert!(
            err.to_string()
                .contains("external raw data output range overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn external_output_window_rejects_out_of_range_window() {
        let mut output = [0u8; 1];
        let err = external_output_window(&mut output, 1, 1).unwrap_err();
        assert!(
            err.to_string()
                .contains("external raw data output range exceeds buffer"),
            "unexpected error: {err}"
        );
    }
}
