use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};

fn check_h5py_resize(
    path: &Path,
    rows: u64,
    cols: u64,
    retained_rows: u64,
    retained_cols: u64,
    filtered: bool,
) {
    let response = Command::new("python3")
        .args([
            "-c",
            r#"
import sys
import h5py
import numpy as np

rows, cols, retained_rows, retained_cols, filtered = map(int, sys.argv[2:])
expected = np.full((rows, cols), -7, dtype='<i4')
original = np.arange(128, dtype='<i4').reshape((4, 32))
expected[:retained_rows, :retained_cols] = original[:retained_rows, :retained_cols]
with h5py.File(sys.argv[1]) as f:
    dataset = f['data']
    np.testing.assert_array_equal(dataset[:], expected)
    if retained_rows == 0:
        assert dataset.id.get_num_chunks() == 0
    else:
        mask, raw = dataset.id.read_direct_chunk((0, 0))
        assert mask == 0
        assert (len(raw) < 512) if filtered else (len(raw) == 512)
"#,
        ])
        .arg(path)
        .args([
            rows.to_string(),
            cols.to_string(),
            retained_rows.to_string(),
            retained_cols.to_string(),
            u8::from(filtered).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        response.status.success(),
        "{}",
        String::from_utf8_lossy(&response.stderr)
    );
}

#[test]
fn resize_single_chunk_across_partial_filter_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial_filter_single_chunk.h5");
    let Ok(result) = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes
import sys

try:
    import h5py
    import numpy as np
    set_chunk_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
except (ImportError, OSError, AttributeError):
    sys.exit(77)

set_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_chunk_opts.restype = ctypes.c_int
shape = (4, 32)
with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110')) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(shape)
    dcpl.set_fill_value(np.array(-7, dtype='<i4'))
    dcpl.set_deflate(6)
    assert set_chunk_opts(dcpl.id, 2) == 0
    dataset = h5py.Dataset(h5py.h5d.create(
        f.id, b'data', h5py.h5t.STD_I32LE, h5py.h5s.create_simple(shape, shape), dcpl=dcpl))
    dataset[:] = np.arange(128, dtype='<i4').reshape(shape)
"#,
        ])
        .arg(&path)
        .output()
    else {
        return;
    };
    if result.status.code() == Some(77) {
        return;
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let dataset = File::open(&path).unwrap().dataset("data").unwrap();
    let layout = dataset.info().unwrap().layout;
    assert_eq!(layout.chunk_index_type, Some(ChunkIndexType::SingleChunk));
    assert_eq!(layout.chunk_flags, Some(3));
    assert!(layout.single_chunk_filtered_size.unwrap() < 512);
    // Open datasets keep the file open (read-only); libhdf5 refuses a
    // read-write open of a file that is open read-only.
    drop(dataset);

    for (shape, retained, filtered) in [
        ([4, 21], [4, 21], false),
        ([3, 32], [3, 21], false),
        ([4, 32], [3, 21], true),
        ([0, 32], [0, 0], false),
        ([4, 32], [0, 0], false),
    ] {
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.resize_dataset("data", &shape).unwrap();
        }
        let dataset = File::open(&path).unwrap().dataset("data").unwrap();
        let values = dataset.read::<i32>().unwrap();
        let expected: Vec<_> = (0..shape[0])
            .flat_map(|row| {
                (0..shape[1]).map(move |col| {
                    if row < retained[0] && col < retained[1] {
                        (row * 32 + col) as i32
                    } else {
                        -7
                    }
                })
            })
            .collect();
        assert_eq!(values, expected);
        check_h5py_resize(
            &path,
            shape[0],
            shape[1],
            retained[0],
            retained[1],
            filtered,
        );
    }
}
