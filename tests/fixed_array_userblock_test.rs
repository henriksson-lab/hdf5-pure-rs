use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};
use std::io::Write;
use std::path::Path;
use std::process::Command;

const USERBLOCK_SIZE: usize = 512;

fn run_h5py(path: &Path, script: &str) -> Option<()> {
    let output = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return None;
        }
        panic!("h5py fixed-array userblock fixture failed: {stderr}");
    }
    Some(())
}

#[test]
fn replaces_unpaged_and_paged_fixed_array_chunks_after_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_array_userblock.h5");
    if run_h5py(
        &path,
        r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", userblock_size=512, libver=("v110", "v110")) as f:
    for name, width, compression in [("plain", 6, None), ("paged", 1030, "gzip")]:
        data = np.arange(4 * width, dtype="<i4").reshape((4, width))
        f.create_dataset(name, data=data, chunks=(2, 2), compression=compression)
"#,
    )
    .is_none()
    {
        return;
    }

    let application_data = [0x6d; USERBLOCK_SIZE];
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .write_all(&application_data)
        .unwrap();

    let replacement = [101_i32, 102, 103, 104];
    let replacement_bytes: Vec<u8> = replacement.into_iter().flat_map(i32::to_le_bytes).collect();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for (name, column) in [("plain", 2), ("paged", 1028)] {
            let dataset = file.dataset(name).unwrap();
            assert_eq!(
                dataset.info().unwrap().layout.chunk_index_type,
                Some(ChunkIndexType::FixedArray)
            );
            file.write_chunk(name, &[2, column], &replacement_bytes)
                .unwrap();
        }
    }

    let file = File::open(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(file.userblock(), USERBLOCK_SIZE as u64);
    assert_eq!(file.eoa(), bytes.len() as u64);
    assert_eq!(&bytes[..USERBLOCK_SIZE], &application_data);
    for (name, width, column) in [("plain", 6, 2), ("paged", 1030, 1028)] {
        let mut expected: Vec<i32> = (0..(4 * width) as i32).collect();
        let first = 2 * width + column;
        let second = first + width;
        expected[first..first + 2].copy_from_slice(&replacement[..2]);
        expected[second..second + 2].copy_from_slice(&replacement[2..]);
        assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), expected);
    }
    run_h5py(
        &path,
        r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as f:
    for name, width, column in [("plain", 6, 2), ("paged", 1030, 1028)]:
        expected = np.arange(4 * width, dtype="<i4").reshape((4, width))
        expected[2:4, column:column + 2] = [[101, 102], [103, 104]]
        np.testing.assert_array_equal(f[name][:], expected)
"#,
    )
    .unwrap();
}
