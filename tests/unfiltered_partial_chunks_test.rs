use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::File;

#[test]
fn reads_unfiltered_partial_chunks_with_zero_stored_filter_mask() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unfiltered_partial_chunks.h5");
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes, sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t
from itertools import product

set_opts = ctypes.CDLL(h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
unlimited = h5s.UNLIMITED
cases = [
    ("fixed", (20495,), (20495,), (1024,)),
    ("extensible", (10, 15), (unlimited, 15), (4, 8)),
    ("btree", (10, 15), (unlimited, unlimited), (4, 8)),
    ("single", (32,), (32,), (32,)),
]
def expected(dims):
    return (np.arange(np.prod(dims), dtype="<i4") % 17).reshape(dims)

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    for name, dims, max_dims, chunks in cases:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk(chunks)
        if name in ("extensible", "btree"):
            dcpl.set_shuffle()
        dcpl.set_deflate(6)
        assert set_opts(dcpl.id, 2) == 0
        data = h5py.Dataset(h5d.create(f.id, name.encode(), h5t.STD_I32LE,
                                      h5s.create_simple(dims, max_dims), dcpl=dcpl))
        data[:] = expected(dims)
        if name == "single":
            f.flush()
            data.resize((28,))

with h5py.File(sys.argv[1], "r") as f:
    for name, _, _, chunks in cases:
        data = f[name]
        np.testing.assert_array_equal(data[:], expected(data.shape))
        edges = 0
        interior = 0
        raw_size = np.prod(chunks) * data.dtype.itemsize
        grid = [range(0, extent, width) for extent, width in zip(data.shape, chunks)]
        for offset in product(*grid):
            chunk = data.id.get_chunk_info_by_coord(offset)
            assert chunk.filter_mask == 0
            if any(start + width > extent for start, width, extent in
                   zip(offset, chunks, data.shape)):
                assert chunk.size == raw_size
                edges += 1
            else:
                assert chunk.size < raw_size
                interior += 1
        assert edges > 0
        if name != "single":
            assert interior > 0
"#,
        ])
        .arg(&path)
        .output()
        .expect("run h5py reference");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let file = File::open(&path).unwrap();
    for (name, index_type, elements, raw_chunk_size) in [
        ("fixed", ChunkIndexType::FixedArray, 20495, 4096),
        ("extensible", ChunkIndexType::ExtensibleArray, 150, 128),
        ("btree", ChunkIndexType::BTreeV2, 150, 128),
        ("single", ChunkIndexType::SingleChunk, 28, 128),
    ] {
        let dataset = file.dataset(name).unwrap();
        let info = dataset.info().unwrap();
        assert_eq!(info.layout.chunk_index_type, Some(index_type));
        assert_eq!(info.layout.chunk_flags.unwrap() & 1, 1);
        let expected = (0..elements).map(|i| i % 17).collect::<Vec<i32>>();
        assert_eq!(dataset.read::<i32>().unwrap(), expected, "{name}");
        let mut output = vec![-1; elements as usize];
        dataset.read_into(&mut output).unwrap();
        assert_eq!(output, expected, "{name}");
        let mut edges = 0;
        let mut interior = 0;
        dataset
            .visit_chunk_infos(|offset, stored_mask, _, size| {
                assert_eq!(stored_mask, 0);
                let edge = offset
                    .iter()
                    .zip(info.layout.chunk_dims.as_ref().unwrap())
                    .zip(&info.dataspace.dims)
                    .any(|((&start, &width), &extent)| start + width > extent);
                if edge {
                    assert_eq!(size, raw_chunk_size);
                    edges += 1;
                } else {
                    assert!(size < raw_chunk_size);
                    interior += 1;
                }
                Ok(())
            })
            .unwrap();
        assert!(edges > 0, "{name}");
        assert_eq!(interior > 0, name != "single");
    }
}
