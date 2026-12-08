use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};

fn h5py_ok(path: &Path, script: &str) -> bool {
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .output();
    let Ok(output) = output else {
        return false;
    };
    assert!(
        output.status.success(),
        "libhdf5 rejected extensible-array mutation: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[test]
fn mutate_reference_extensible_array_at_nonzero_base() {
    const USERBLOCK: usize = 512;
    const PAGED_CHUNK: usize = 262_122;
    const SHAPE: usize = PAGED_CHUNK + 4;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extensible_array_userblock.h5");
    if !h5py_ok(
        &path,
        r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110'), userblock_size=512) as f:
    for name, compression in [('raw', None), ('filtered', 'gzip')]:
        f.create_dataset(name, data=np.array([1, 2], dtype='<i4'),
                         maxshape=(None,), chunks=(2,), fillvalue=-5, compression=compression)
"#,
    ) {
        return;
    }

    let mut image = fs::read(&path).unwrap();
    let prefix = [0x5a; USERBLOCK];
    image[..USERBLOCK].copy_from_slice(&prefix);
    fs::write(&path, image).unwrap();

    let writes = [
        (0, 10), // replace an inline index-block entry
        (2, 20), // append a previously unused inline entry
        (8, 50), // create an index-block data block
        (8, 55),
        (490, 60), // create a secondary block and its data block
        (490, 65),
        (PAGED_CHUNK, 70), // create a paged data block
        (PAGED_CHUNK, 75),
    ];
    let mut expected = vec![-5; SHAPE];
    for (offset, start) in writes {
        expected[offset..offset + 2].copy_from_slice(&[start, start + 1]);
    }
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in ["raw", "filtered"] {
            let dataset = file.dataset(name).unwrap();
            assert_eq!(
                dataset.info().unwrap().layout.chunk_index_type,
                Some(ChunkIndexType::ExtensibleArray)
            );
            file.resize_dataset(name, &[SHAPE as u64]).unwrap();
            for (offset, start) in writes {
                let bytes: Vec<u8> = [start, start + 1]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect();
                file.write_chunk(name, &[offset as u64], &bytes).unwrap();
            }
        }
    }

    let file = File::open(&path).unwrap();
    assert_eq!(file.userblock(), USERBLOCK as u64);
    assert_eq!(file.eoa(), fs::metadata(&path).unwrap().len());
    assert_eq!(&fs::read(&path).unwrap()[..USERBLOCK], &prefix);
    for name in ["raw", "filtered"] {
        assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), expected);
    }

    h5py_ok(
        &path,
        r#"
import sys
import h5py
import numpy as np

expected = np.full((262126,), -5, dtype='<i4')
for offset, start in [(0, 10), (2, 20), (8, 55), (490, 65), (262122, 75)]:
    expected[offset:offset+2] = [start, start+1]
with h5py.File(sys.argv[1], 'r') as f:
    assert f.userblock_size == 512
    for name in ('raw', 'filtered'):
        np.testing.assert_array_equal(f[name][:], expected)
"#,
    );
}
