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
        "HDF5 early allocation comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn growing_early_allocated_chunks_materializes_native_fill_and_storage() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import ctypes
import pathlib
import shutil
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
set_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int
unlimited = h5py.h5s.UNLIMITED
for name, libver, maximum, flagged, early, timing in (
    ('fixed', ('v110', 'v110'), (4, 4, 4), False, True, h5py.h5d.FILL_TIME_ALLOC),
    ('empty', ('v110', 'v110'), (4, 4, 4), False, True, h5py.h5d.FILL_TIME_ALLOC),
    ('mixed', ('v110', 'v110'), (4, 4, 4), True, True, h5py.h5d.FILL_TIME_ALLOC),
    ('partial', ('v110', 'v110'), (4, 4, 4), True, True, h5py.h5d.FILL_TIME_NEVER),
    ('tree', ('v110', 'v110'), (unlimited, unlimited, 4), False, True, h5py.h5d.FILL_TIME_ALLOC),
    ('legacy', 'earliest', (4, 4, 4), False, True, h5py.h5d.FILL_TIME_ALLOC),
    ('incremental', ('v110', 'v110'), (4, 4, 4), False, False, h5py.h5d.FILL_TIME_ALLOC),
):
    path = directory / (name + '.h5')
    with h5py.File(path, 'w', libver=libver, userblock_size=512) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_deflate(4)
        dcpl.set_fill_value(np.array(-47, dtype='>i4'))
        dcpl.set_fill_time(timing)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY if early else h5py.h5d.ALLOC_TIME_INCR)
        if flagged:
            assert set_opts(dcpl.id, 2) == 0
        shape = {'empty': (0, 2, 2), 'mixed': (3, 4, 2)}.get(name, (2, 2, 2))
        space = h5py.h5s.create_simple(shape, maximum)
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        if np.prod(shape):
            d[:] = np.arange(np.prod(shape)).reshape(shape)
        assert d.id.get_num_chunks() == {'empty': 0, 'mixed': 4}.get(name, 1)
    native = directory / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        d.resize((3, 3, 3))
        assert d.id.get_num_chunks() == (8 if early else 1)
        assert d[2, 2, 2] == -47
"#,
    );

    for (name, index_type) in [
        ("fixed", Some(ChunkIndexType::FixedArray)),
        ("empty", Some(ChunkIndexType::FixedArray)),
        ("mixed", Some(ChunkIndexType::FixedArray)),
        ("partial", Some(ChunkIndexType::FixedArray)),
        ("tree", Some(ChunkIndexType::BTreeV2)),
        ("legacy", None),
        ("incremental", Some(ChunkIndexType::FixedArray)),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        let mut file = MutableFile::open_rw(path).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.info().unwrap().layout.chunk_index_type, index_type);
        file.resize_dataset("data", &[3, 3, 3]).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.read_cell::<i32>(&[2, 2, 2]).unwrap(), -47, "{name}");
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
for name in ('fixed', 'empty', 'mixed', 'partial', 'tree', 'legacy', 'incremental'):
    with h5py.File(directory / (name + '.h5')) as actual, \
         h5py.File(directory / (name + '.native.h5')) as expected:
        d, native = actual['data'], expected['data']
        np.testing.assert_array_equal(d[:], native[:])
        assert d.id.get_num_chunks() == native.id.get_num_chunks(), name
        for i in range(native.id.get_num_chunks()):
            coord = native.id.get_chunk_info(i).chunk_offset
            native_info = native.id.get_chunk_info_by_coord(coord)
            actual_info = d.id.get_chunk_info_by_coord(coord)
            assert actual_info.filter_mask == native_info.filter_mask, (name, coord)
            assert (actual_info.size == 32) == (native_info.size == 32), (name, coord)
"#,
    );
}

#[test]
fn early_fixed_array_growth_initializes_a_previously_unused_page() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

with h5py.File(pathlib.Path(sys.argv[1]) / 'paged.h5', 'w', libver=('v110', 'v110')) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((2,))
    dcpl.set_deflate(4)
    dcpl.set_fill_value(np.array(-47, dtype='<i4'))
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    space = h5py.h5s.create_simple((2048,), (4096,))
    d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32LE, space, dcpl=dcpl))
    d[:] = np.arange(2048)
    assert d.id.get_num_chunks() == 1024
"#,
    );
    let path = dir.path().join("paged.h5");
    MutableFile::open_rw(path)
        .unwrap()
        .resize_dataset("data", &[2050])
        .unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

with h5py.File(pathlib.Path(sys.argv[1]) / 'paged.h5') as f:
    d = f['data']
    assert d.id.get_num_chunks() == 1025
    assert d.id.get_chunk_info_by_coord((2048,)).filter_mask == 0
    np.testing.assert_array_equal(d[:2048], np.arange(2048))
    np.testing.assert_array_equal(d[2048:], [-47, -47])
"#,
    );
}

#[test]
fn early_mixed_resize_preflights_filter_before_touching_storage() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

directory = pathlib.Path(sys.argv[1])
if h5py.h5z.filter_avail(32000):
    with h5py.File(directory / 'lzf.h5', 'w', libver=('v110', 'v110')) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_filter(32000, h5py.h5z.FLAG_OPTIONAL)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        space = h5py.h5s.create_simple((4, 4, 2), (4, 4, 4))
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32LE, space, dcpl=dcpl))
        d[:] = np.arange(32).reshape((4, 4, 2))
"#,
    );
    let path = dir.path().join("lzf.h5");
    if !path.exists() {
        return;
    }
    let original = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    let error = file.resize_dataset("data", &[3, 4, 4]).unwrap_err();
    assert!(error.to_string().contains("cannot encode filter 32000"));
    assert_eq!(std::fs::read(&path).unwrap(), original);
}
