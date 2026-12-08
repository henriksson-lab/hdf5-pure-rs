use hdf5_pure_rust::{File, MutableFile};
use std::io::Write;
use std::process::Command;

#[test]
fn mutates_compact_and_dense_attributes_after_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attribute_userblock.h5");
    let created = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", userblock_size=512, libver=("v110", "v110")) as f:
    f.attrs["before"] = np.int32(31)
    f.attrs["keep"] = np.int32(32)
    values = f.create_dataset("values", data=np.array([10, 20], dtype="<i4"))
    values.attrs["drop"] = np.int32(41)
    values.attrs["keep"] = np.int32(42)
    metadata = f.create_group("metadata", track_order=False)
    for i in range(12):
        metadata.attrs[f"attr_{i:02}"] = np.int32(i)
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
        panic!("h5py attribute fixture creation failed: {stderr}");
    }

    let application_data = [0x95; 512];
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .write_all(&application_data)
        .unwrap();

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.rename_root_attr("before", "after_").unwrap();
        file.delete_dataset_attr("values", "drop").unwrap();
        file.rename_group_attr("metadata", "attr_03", "name_03")
            .unwrap();
        file.delete_group_attr("metadata", "attr_07").unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..application_data.len()], &application_data);

    let file = File::open(&path).unwrap();
    assert!(!file.attr_exists("before").unwrap());
    assert_eq!(
        file.attr("after_").unwrap().read_scalar::<i32>().unwrap(),
        31
    );
    let values = file.dataset("values").unwrap();
    assert!(!values.attr_exists("drop").unwrap());
    assert_eq!(
        values.attr("keep").unwrap().read_scalar::<i32>().unwrap(),
        42
    );
    assert_eq!(values.read::<i32>().unwrap(), [10, 20]);
    let metadata = file.group("metadata").unwrap();
    assert!(!metadata.attr_exists("attr_03").unwrap());
    assert!(!metadata.attr_exists("attr_07").unwrap());
    assert_eq!(
        metadata
            .attr("name_03")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        3
    );

    let verified = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as f:
    assert dict(f.attrs) == {"after_": 31, "keep": 32}
    assert dict(f["values"].attrs) == {"keep": 42}
    np.testing.assert_array_equal(f["values"][:], [10, 20])
    expected = {f"attr_{i:02}": i for i in range(12) if i not in (3, 7)}
    expected["name_03"] = 3
    assert dict(f["metadata"].attrs) == expected
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        verified.status.success(),
        "h5py attribute verification failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
}
