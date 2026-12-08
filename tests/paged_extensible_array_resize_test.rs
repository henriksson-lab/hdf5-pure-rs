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
        "HDF5 paged extensible-array comparison failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn paged_extensible_array_growth_and_writes_preserve_neighbor_pages() {
    let dir = tempfile::tempdir().unwrap();
    h5py(
        dir.path(),
        r#"
import pathlib
import shutil
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name, shape in [('existing', (3, 3, 2)), ('fresh', (0, 3, 2)), ('direct', (3, 3, 3))]:
    path = root / (name + '.h5')
    with h5py.File(path, 'w', libver=('v110', 'v110'), userblock_size=512) as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2, 2))
        dcpl.set_deflate(4)
        dcpl.set_fill_value(np.array(-58, dtype='>i4'))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_ALLOC)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_INCR if name == 'direct' else h5py.h5d.ALLOC_TIME_EARLY)
        # With the unlimited axis first in storage order, (2,0,0) maps to
        # slot 134131, the last element of page zero in EASB data block 1.
        # Slot 134132 lies in the same data block's previously unused page 1.
        space = h5py.h5s.create_simple(shape, (4, h5py.h5s.UNLIMITED, 268262))
        d = h5py.Dataset(h5py.h5d.create(f.id, b'data', h5py.h5t.STD_I32BE, space, dcpl=dcpl))
        if name != 'fresh':
            d[0, 0, 0] = 11
            d[2, 0, 0] = 77
            d[2, 2, 0] = 101
    native = root / (name + '.native.h5')
    shutil.copyfile(path, native)
    with h5py.File(native, 'r+') as f:
        d = f['data']
        if name == 'direct':
            d[2, :2, 2] = 333
        else:
            d.resize((3, 3, 3))
"#,
    );

    for name in ["existing", "fresh", "direct"] {
        let mut file = MutableFile::open_rw(dir.path().join(format!("{name}.h5"))).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(
            dataset.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray)
        );
        if name != "fresh" {
            assert_eq!(dataset.read_cell::<i32>(&[2, 0, 0]).unwrap(), 77);
        }
        if name == "direct" {
            let chunk: Vec<_> = [333_i32, -58]
                .repeat(4)
                .into_iter()
                .flat_map(i32::to_be_bytes)
                .collect();
            file.write_chunk("data", &[2, 0, 2], &chunk).unwrap();
        } else {
            file.resize_dataset("data", &[3, 3, 3]).unwrap();
        }
        let dataset = file.dataset("data").unwrap();
        assert_eq!(
            dataset.read_cell::<i32>(&[2, 0, 0]).unwrap(),
            if name == "fresh" { -58 } else { 77 }
        );
        assert_eq!(
            dataset.read_cell::<i32>(&[2, 0, 2]).unwrap(),
            if name == "direct" { 333 } else { -58 }
        );
    }

    h5py(
        dir.path(),
        r#"
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
for name in ('existing', 'fresh', 'direct'):
    actual = root / (name + '.h5')
    reference = root / (name + '.native.h5')
    with h5py.File(actual, 'r+') as a, h5py.File(reference, 'r+') as b:
        d, native = a['data'], b['data']
        np.testing.assert_array_equal(d[:], native[:], err_msg=name)
        assert d.id.get_num_chunks() == native.id.get_num_chunks(), name
        for dataset in (d, native):
            dataset.resize((3, 3, 4))
            dataset[2, 0, 3] = 555
    with h5py.File(actual) as a, h5py.File(reference) as b:
        np.testing.assert_array_equal(a['data'][:], b['data'][:], err_msg=name)
        assert a['data'].id.get_num_chunks() == b['data'].id.get_num_chunks(), name
"#,
    );
}
