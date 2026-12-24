//! Chunked datasets written one chunk at a time.
//!
//! [`crate::DatasetBuilder::write_chunks`] needs every chunk at once. A
//! [`ChunkedDatasetStream`] instead writes each chunk's payload to the file as
//! it arrives and keeps only its address, so a dataset larger than memory can
//! be written. Chunk encoding ([`ChunkedDatasetStream::encode_chunk`]) takes
//! `&self` and touches no file, so callers can compress on several threads and
//! write the payloads from one; several streams can be open on one file at
//! once (for example one per level of an image pyramid). The chunk index, the
//! dataset's object header and its link are written by
//! [`ChunkedDatasetStream::finish`]; a stream that is never finished leaves
//! only unreferenced bytes behind.

use std::collections::HashSet;

use crate::engine::writer::{
    encode_chunk_filters, AttrSpec, ChunkIndexChoice, DatasetSpec, DtypeSpec, WrittenChunk,
};
use crate::error::{Error, Result};
use crate::hl::dataset_builder::dtype_for_type;
use crate::hl::types::{values_as_bytes_checked, H5Type};
use crate::hl::writable_file::WritableFile;

/// A fixed-size chunked dataset under construction, written chunk by chunk.
///
/// ```no_run
/// use hdf5_pure_rust::{ChunkedDatasetStream, WritableFile};
/// let mut file = WritableFile::create("big.h5")?;
/// file.create_group("g")?;
/// let mut stream = ChunkedDatasetStream::new::<u16>("/g", "data", &[64, 64], &[32, 32])?
///     .deflate(3);
/// for y in [0u64, 32] {
///     for x in [0u64, 32] {
///         let chunk = vec![7u16; 32 * 32];
///         stream.write_chunk(&mut file, &[y, x], &chunk)?;
///     }
/// }
/// stream.finish(&mut file)?;
/// file.close()?;
/// # Ok::<(), hdf5_pure_rust::Error>(())
/// ```
pub struct ChunkedDatasetStream {
    parent: String,
    name: String,
    shape: Vec<u64>,
    chunk_dims: Vec<u64>,
    dtype: DtypeSpec,
    element_size: usize,
    chunk_bytes: usize,
    deflate: Option<u32>,
    shuffle: bool,
    fletcher32: bool,
    index: ChunkIndexChoice,
    chunks: Vec<WrittenChunk>,
    seen: HashSet<Vec<u64>>,
    attrs: Vec<(String, Vec<u64>, DtypeSpec, Vec<u8>)>,
}

impl ChunkedDatasetStream {
    /// A dataset `name` in the group at absolute path `parent` (`"/"` for the
    /// root), with element type `T`, a fixed `shape` and chunks of
    /// `chunk_dims`. No filters until [`Self::deflate`] / [`Self::shuffle`] /
    /// [`Self::fletcher32`] are set.
    pub fn new<T: H5Type>(
        parent: &str,
        name: &str,
        shape: &[u64],
        chunk_dims: &[u64],
    ) -> Result<Self> {
        let dtype = dtype_for_type::<T>()?;
        let element_size = usize::try_from(dtype.size())
            .map_err(|_| Error::InvalidFormat("element size exceeds usize".into()))?;
        if shape.is_empty() || shape.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "chunk rank must match a non-zero dataset rank".into(),
            ));
        }
        if chunk_dims.contains(&0) {
            return Err(Error::InvalidFormat(
                "chunk dimensions must be positive".into(),
            ));
        }
        let chunk_elements = chunk_dims.iter().try_fold(1usize, |acc, &dim| {
            usize::try_from(dim)
                .ok()
                .and_then(|dim| acc.checked_mul(dim))
                .ok_or_else(|| Error::InvalidFormat("chunk element count overflow".into()))
        })?;
        let chunk_bytes = chunk_elements
            .checked_mul(element_size)
            .filter(|&bytes| u32::try_from(bytes).is_ok())
            .ok_or_else(|| Error::InvalidFormat("chunk size must fit in 4 GiB".into()))?;
        let parent = if parent.trim_matches('/').is_empty() {
            String::from("/")
        } else {
            format!("/{}", parent.trim_matches('/'))
        };
        Ok(Self {
            parent,
            name: name.to_string(),
            shape: shape.to_vec(),
            chunk_dims: chunk_dims.to_vec(),
            dtype,
            element_size,
            chunk_bytes,
            deflate: None,
            shuffle: false,
            fletcher32: false,
            index: ChunkIndexChoice::Auto,
            chunks: Vec::new(),
            seen: HashSet::new(),
            attrs: Vec::new(),
        })
    }

    /// Compress chunks with deflate (gzip) at `level` (0-9).
    pub fn deflate(mut self, level: u32) -> Self {
        self.deflate = Some(level);
        self
    }

    /// Byte-shuffle chunks before compression.
    pub fn shuffle(mut self) -> Self {
        self.shuffle = true;
        self
    }

    /// Append a Fletcher32 checksum to every chunk.
    pub fn fletcher32(mut self) -> Self {
        self.fletcher32 = true;
        self
    }

    /// Choose the chunk index; see [`ChunkIndexChoice`].
    /// [`ChunkIndexChoice::BTreeV1`] makes the dataset readable by HDF5 1.8.
    pub fn chunk_index(mut self, index: ChunkIndexChoice) -> Self {
        self.index = index;
        self
    }

    /// Attach a numeric array attribute to the dataset.
    pub fn attr_array<T: H5Type>(mut self, name: &str, values: &[T]) -> Result<Self> {
        let dtype = dtype_for_type::<T>()?;
        let data = values_as_bytes_checked(values)?.into_owned();
        self.attrs
            .push((name.to_string(), vec![values.len() as u64], dtype, data));
        Ok(self)
    }

    /// Bytes of one raw (unfiltered) chunk: every chunk passed in must be
    /// this long, including chunks at the dataset's far edge, whose elements
    /// beyond the dataset are padding.
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Chunk dimensions.
    pub fn chunk_dims(&self) -> &[u64] {
        &self.chunk_dims
    }

    /// Dataset shape.
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Number of chunks written so far.
    pub fn chunks_written(&self) -> usize {
        self.chunks.len()
    }

    /// Run the filter pipeline over one full chunk of raw element bytes.
    /// Touches no file, so it can run on any thread.
    pub fn encode_chunk_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        if raw.len() != self.chunk_bytes {
            return Err(Error::InvalidFormat(format!(
                "chunk has {} bytes, expected {}",
                raw.len(),
                self.chunk_bytes
            )));
        }
        encode_chunk_filters(
            raw,
            self.element_size,
            self.deflate,
            self.shuffle,
            self.fletcher32,
        )
    }

    /// [`Self::encode_chunk_bytes`] over typed elements. The element type
    /// must be the one the stream was created with.
    pub fn encode_chunk<T: H5Type>(&self, data: &[T]) -> Result<Vec<u8>> {
        if format!("{:?}", dtype_for_type::<T>()?) != format!("{:?}", self.dtype) {
            return Err(Error::InvalidFormat(
                "chunk element type differs from the dataset's".into(),
            ));
        }
        self.encode_chunk_bytes(values_as_bytes_checked(data)?.as_ref())
    }

    /// Write one encoded chunk payload (from [`Self::encode_chunk`]) at the
    /// chunk whose first element is at `coords` (element offsets, aligned to
    /// the chunk dimensions). Each chunk may be written once.
    pub fn write_encoded_chunk(
        &mut self,
        file: &mut WritableFile,
        coords: &[u64],
        payload: &[u8],
    ) -> Result<()> {
        self.check_coords(coords)?;
        // H5Dwrite_chunk refuses an empty buffer.
        if payload.is_empty() {
            return Err(Error::InvalidFormat(
                "encoded chunk payload is empty".into(),
            ));
        }
        if !self.seen.insert(coords.to_vec()) {
            return Err(Error::InvalidFormat(format!(
                "chunk at {coords:?} was already written"
            )));
        }
        let size = u32::try_from(payload.len())
            .map_err(|_| Error::InvalidFormat("encoded chunk exceeds 4 GiB".into()))?;
        let addr = file.engine().append_raw_chunk(payload)?;
        self.chunks.push(WrittenChunk {
            coords: coords.to_vec(),
            addr,
            size,
            filter_mask: 0,
        });
        Ok(())
    }

    /// Encode and write one full chunk of typed elements.
    pub fn write_chunk<T: H5Type>(
        &mut self,
        file: &mut WritableFile,
        coords: &[u64],
        data: &[T],
    ) -> Result<()> {
        let payload = self.encode_chunk(data)?;
        self.write_encoded_chunk(file, coords, &payload)
    }

    /// Write the chunk index, the object header and the link. Chunks never
    /// written read as zero.
    pub fn finish(self, file: &mut WritableFile) -> Result<()> {
        let spec = DatasetSpec {
            name: &self.name,
            shape: &self.shape,
            max_shape: None,
            dtype: self.dtype.clone(),
            data: &[],
        };
        let attrs: Vec<AttrSpec<'_>> = self
            .attrs
            .iter()
            .map(|(name, shape, dtype, data)| AttrSpec {
                name,
                shape,
                dtype: dtype.clone(),
                data,
            })
            .collect();
        file.engine().finish_streamed_chunked_dataset(
            &self.parent,
            &spec,
            &self.chunk_dims,
            self.chunks,
            self.deflate,
            self.shuffle,
            self.fletcher32,
            None,
            &attrs,
            self.index,
        )?;
        Ok(())
    }

    fn check_coords(&self, coords: &[u64]) -> Result<()> {
        if coords.len() != self.shape.len() {
            return Err(Error::InvalidFormat(
                "chunk coordinate rank does not match the dataset".into(),
            ));
        }
        for ((&coord, &dim), &chunk) in coords.iter().zip(&self.shape).zip(&self.chunk_dims) {
            if coord >= dim || coord % chunk != 0 {
                return Err(Error::InvalidFormat(format!(
                    "chunk coordinates {coords:?} are outside the dataset or not chunk-aligned"
                )));
            }
        }
        Ok(())
    }
}
