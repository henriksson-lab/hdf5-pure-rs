#![cfg(target_pointer_width = "32")]

use hdf5_pure_rust::File;
use std::process::Command;

#[test]
fn large_fill_only_dataset_supports_small_selections_on_32_bit_targets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large_fill_only.h5");
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py

with h5py.File(sys.argv[1], "w") as f:
    dataset = f.create_dataset("large", shape=(2**31,), dtype="u1", fillvalue=37)
    assert dataset.id.get_storage_size() == 0
    assert dataset[-4:].tolist() == [37] * 4
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") {
            return;
        }
        panic!("h5py large dataset fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    let dataset = file.dataset("large").unwrap();
    assert_eq!(dataset.shape().unwrap(), [1_u64 << 31]);
    assert!(dataset.read_raw().is_err());
    assert!(dataset.read::<u8>().is_err());
    assert!(dataset.read::<u16>().is_err());

    let end = 1_usize << 31;
    assert_eq!(dataset.read_slice::<u8, _>(end - 4..end).unwrap(), [37; 4]);
}
