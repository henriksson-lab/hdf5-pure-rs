use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{Error, MutableFile};

fn run_h5py(path: &Path, script: &str) {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn rejected_extensible_array_chunk_writes_preserve_stock_file() {
    if !Command::new("python3")
        .args(["-c", "import h5py"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extensible_array_write_preflight.h5");
    run_h5py(
        &path,
        r#"
import sys
import h5py

with h5py.File(sys.argv[1], 'w', libver=('v110', 'v110')) as f:
    for name in ('fill_only', 'inline', 'spillover'):
        f.create_dataset(name, shape=(640,), maxshape=(None,), chunks=(2,),
                         dtype='<i4', fillvalue=-5)
    f['inline'][0:2] = [1, 2]
    f['spillover'][488:490] = [3, 4]
"#,
    );

    let original = fs::read(&path).unwrap();
    let bytes: Vec<_> = [31, 32].into_iter().flat_map(i32::to_le_bytes).collect();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for (name, offset, expected) in [
            ("inline", 4, "sparse extensible-array direct elements"),
            ("spillover", 40, "unallocated extensible-array data block"),
            ("spillover", 618, "sparse extensible-array super-block"),
        ] {
            assert_eq!(
                file.dataset(name)
                    .unwrap()
                    .info()
                    .unwrap()
                    .layout
                    .chunk_index_type,
                Some(ChunkIndexType::ExtensibleArray)
            );
            let result = file.write_chunk(name, &[offset], &bytes);
            assert!(
                matches!(&result, Err(Error::Unsupported(message)) if message.contains(expected)),
                "{name} at coordinate {offset}: {result:?}"
            );
            assert_eq!(fs::read(&path).unwrap(), original);
        }

        // A never-written array gets its index created by the first chunk.
        file.write_chunk("fill_only", &[488], &bytes).unwrap();
        file.write_chunk("inline", &[2], &bytes).unwrap();
        file.write_chunk("spillover", &[616], &bytes).unwrap();
    }

    run_h5py(
        &path,
        r#"
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], 'r') as f:
    expected = np.full((640,), -5, dtype='<i4')
    expected[488:490] = [31, 32]
    np.testing.assert_array_equal(f['fill_only'][:], expected)
    expected[488:490] = -5
    expected[0:4] = [1, 2, 31, 32]
    np.testing.assert_array_equal(f['inline'][:], expected)
    expected[0:4] = -5
    expected[488:490] = [3, 4]
    expected[616:618] = [31, 32]
    np.testing.assert_array_equal(f['spillover'][:], expected)
"#,
    );
}
