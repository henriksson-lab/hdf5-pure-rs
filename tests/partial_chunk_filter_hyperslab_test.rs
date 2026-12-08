use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, HyperslabDim, Selection};

#[test]
fn direct_hyperslab_reads_filtered_and_raw_partial_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial_chunk_filter_hyperslab.h5");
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
shape = (5, 7)
values = np.arange(35, dtype='<i4').reshape(shape)
unlimited = h5py.h5s.UNLIMITED
with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110')) as f:
    for name, maxshape in [('fixed', shape), ('ea', (unlimited, 7)),
                           ('v2', (unlimited, unlimited))]:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((3, 4))
        dcpl.set_deflate(6)
        assert set_chunk_opts(dcpl.id, 2) == 0
        space = h5py.h5s.create_simple(shape, maxshape)
        dataset = h5py.Dataset(h5py.h5d.create(
            f.id, name.encode(), h5py.h5t.STD_I32LE, space, dcpl=dcpl))
        dataset[:] = values
        np.testing.assert_array_equal(dataset[:], values)
        for offset in [(0, 0), (0, 4), (3, 0), (3, 4)]:
            mask, data = dataset.id.read_direct_chunk(offset)
            assert mask == 0
            assert (len(data) == 48) == (offset != (0, 0))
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

    let file = File::open(&path).unwrap();
    for (name, index_type) in [
        ("fixed", ChunkIndexType::FixedArray),
        ("ea", ChunkIndexType::ExtensibleArray),
        ("v2", ChunkIndexType::BTreeV2),
    ] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.create_plist().unwrap().chunk_opts(), Some(0x02));
        let info = dataset.info().unwrap();
        assert_eq!(info.layout.chunk_index_type, Some(index_type));
        assert_eq!(info.layout.chunk_flags, Some(1));
        for (start, count, expected) in [
            ([1, 1], [1, 2], vec![8, 9]),
            ([4, 5], [1, 2], vec![33, 34]),
            (
                [1, 2],
                [4, 4],
                vec![
                    9, 10, 11, 12, 16, 17, 18, 19, 23, 24, 25, 26, 30, 31, 32, 33,
                ],
            ),
        ] {
            let selection = Selection::Hyperslab(vec![
                HyperslabDim::new(start[0], 1, count[0], 1),
                HyperslabDim::new(start[1], 1, count[1], 1),
            ]);
            assert_eq!(
                dataset.read_slice::<i32, _>(selection.clone()).unwrap(),
                expected
            );
            let mut caller_owned = vec![-1; expected.len() + 2];
            dataset
                .read_selection_into(&[5, 7], &selection, &mut caller_owned[1..=expected.len()])
                .unwrap();
            assert_eq!(&caller_owned[1..=expected.len()], expected);
            assert_eq!(caller_owned[0], -1);
            assert_eq!(caller_owned[expected.len() + 1], -1);
        }
    }
}
