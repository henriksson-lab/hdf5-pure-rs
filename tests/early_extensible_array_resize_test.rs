use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::MutableFile;

fn h5py(directory: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(directory)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "HDF5 extensible-array comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn early_growth_allocates_sparse_inline_and_data_block_slots() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import shutil
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
for name, rows, maximum_columns in [('inline', 2, 6), ('block', 4, 64), ('super', 4, 512)]:
    shape = (2, rows, 2)
    maximum = (4, h5py.h5s.UNLIMITED, maximum_columns)
    path = directory / (name + '.h5')
    with h5py.File(path, 'w', libver=('v110', 'v110'), userblock_size=512) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_deflate(4)
        dcpl.set_fill_value(np.array(-47, dtype='>i4'))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_ALLOC)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        space = h5py.h5s.create_simple(shape, maximum)
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        d[:] = np.arange(np.prod(shape)).reshape(shape)
        assert d.id.get_num_chunks() == rows // 2
    native = directory / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        d.resize((3, rows, 2))
        assert d.id.get_num_chunks() == rows
        assert d[2, 0, 0] == -47
"#,
    );

    for (name, rows) in [("inline", 2), ("block", 4), ("super", 4)] {
        let path = dir.path().join(format!("{name}.h5"));
        let mut file = MutableFile::open_rw(path).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(
            dataset.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray)
        );
        file.resize_dataset("data", &[3, rows, 2]).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.read_cell::<i32>(&[2, 0, 0]).unwrap(), -47);
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
for name in ('inline', 'block', 'super'):
    actual = directory / (name + '.h5')
    expected = directory / (name + '.native.h5')
    with h5py.File(actual, 'r+') as a, h5py.File(expected, 'r+') as b:
        d, native = a['data'], b['data']
        np.testing.assert_array_equal(d[:], native[:])
        assert d.id.get_num_chunks() == native.id.get_num_chunks(), name
        for i in range(native.id.get_num_chunks()):
            coord = native.id.get_chunk_info(i).chunk_offset
            native_info = native.id.get_chunk_info_by_coord(coord)
            actual_info = d.id.get_chunk_info_by_coord(coord)
            assert actual_info.size > 0 and actual_info.filter_mask == native_info.filter_mask
        for dataset in (d, native):
            rows = dataset.shape[1] + 2
            dataset.resize((3, rows, 2))
            dataset[2, rows - 1, 0] = 777
    with h5py.File(actual) as a, h5py.File(expected) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:])
        assert a['data'].id.get_num_chunks() == b['data'].id.get_num_chunks()
"#,
    );
}

#[test]
fn early_growth_initializes_a_previously_unallocated_extensible_array_page() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

path = pathlib.Path(sys.argv[1]) / 'paged.h5'
with h5py.File(path, 'w', libver=('v110', 'v110')) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((2, 2, 2))
    dcpl.set_deflate(4)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    space = h5py.h5s.create_simple((2, 2, 2), (4, h5py.h5s.UNLIMITED, 262144))
    d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32LE, space, dcpl=dcpl))
    d[:] = np.arange(8).reshape((2, 2, 2))
    assert d.id.get_num_chunks() == 1
"#,
    );
    let path = dir.path().join("paged.h5");
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.resize_dataset("data", &[3, 2, 2]).unwrap();
    let data = file.dataset("data").unwrap();
    assert_eq!(data.num_chunks().unwrap(), 2);
    assert_eq!(
        data.read::<i32>().unwrap(),
        [0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0]
    );
}
