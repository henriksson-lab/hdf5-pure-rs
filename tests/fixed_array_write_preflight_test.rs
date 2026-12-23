use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{Error, File, MutableFile};
use std::process::Command;

#[test]
fn fixed_array_chunk_writes_create_or_update_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_array_write_preflight.h5");
    let created = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    f.create_dataset("empty", shape=(8, 8), chunks=(1, 1), dtype="<i4", fillvalue=-3)
    sparse = f.create_dataset("sparse", shape=(4096,), chunks=(1,), dtype="<i4", fillvalue=-3)
    sparse[0] = 11
    sparse[2048] = 22
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !created.status.success() {
        let stderr = String::from_utf8_lossy(&created.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py fixed-array fixture creation failed: {stderr}");
    }

    let original = std::fs::read(&path).unwrap();
    let replacement = 83i32.to_le_bytes();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in ["empty", "sparse"] {
            assert_eq!(
                file.dataset(name)
                    .unwrap()
                    .info()
                    .unwrap()
                    .layout
                    .chunk_index_type,
                Some(ChunkIndexType::FixedArray)
            );
        }
        // A write into a dataset with no chunks yet creates its index, and
        // a rejected write leaves the file byte for byte unchanged.
        file.write_chunk("empty", &[0, 0], &replacement).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert_ne!(before, original);
        let err = file
            .write_chunk("empty", &[8, 0], &replacement)
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
        file.write_chunk("sparse", &[1], &replacement).unwrap();
    }
    let file = File::open(&path).unwrap();
    let mut expected = vec![-3; 4096];
    expected[0] = 11;
    expected[1] = 83;
    expected[2048] = 22;
    assert_eq!(
        file.dataset("sparse").unwrap().read::<i32>().unwrap(),
        expected
    );

    let verified = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as f:
    expected_empty = np.full((8, 8), -3)
    expected_empty[0, 0] = 83
    np.testing.assert_array_equal(f["empty"][:], expected_empty)
    expected = np.full(4096, -3)
    expected[[0, 1, 2048]] = [11, 83, 22]
    np.testing.assert_array_equal(f["sparse"][:], expected)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        verified.status.success(),
        "h5py fixed-array verification failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
}
