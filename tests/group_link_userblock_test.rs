use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::File;

const USERBLOCK_SIZE: usize = 512;

fn h5py(path: &Path, script: &str) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .expect("run h5py reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn mutates_compact_and_dense_links_in_place_after_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group_links_userblock.h5");
    h5py(
        &path,
        r#"
import sys, h5py

with h5py.File(sys.argv[1], "w", userblock_size=512, libver=("v110", "v110")) as f:
    compact = f.create_group("compact")
    dense = f.create_group("dense")
    for group in (compact, dense):
        data = group.create_dataset("value", data=[4, 5], dtype="<i4")
        group["drop"] = data
        group["keep"] = data
    for index in range(12):
        dense.create_dataset(f"member{index:02}", data=[index], dtype="<i4")
with open(sys.argv[1], "rb+") as f:
    f.write(b"group link mutation userblock")
"#,
    );
    let original = std::fs::read(&path).unwrap();
    {
        let file = File::open_rw(&path).unwrap();
        let compact = file.group("compact").unwrap();
        let dense = file.group("dense").unwrap();
        for group in [&compact, &dense] {
            assert_eq!(group.objinfo("value").unwrap().refcount, 3);
            group.relink("value", "items").unwrap();
            group.unlink("drop").unwrap();
            assert_eq!(group.objinfo("items").unwrap().refcount, 2);
            assert_eq!(
                group.objinfo("items").unwrap().addr,
                group.objinfo("keep").unwrap().addr
            );
            assert!(!group.link_exists("value").unwrap());
            assert!(!group.link_exists("drop").unwrap());
            assert_eq!(
                group.dataset("items").unwrap().read::<i32>().unwrap(),
                [4, 5]
            );
        }
        dense.relink("member00", "renamed0").unwrap();
        dense.relink("member01", "short").unwrap();
        assert_eq!(
            dense.dataset("renamed0").unwrap().read::<i32>().unwrap(),
            [0]
        );
        assert_eq!(dense.dataset("short").unwrap().read::<i32>().unwrap(), [1]);
        assert_eq!(dense.info().unwrap().nlinks, 14);
    }

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.len(), original.len());
    assert_eq!(&bytes[..USERBLOCK_SIZE], &original[..USERBLOCK_SIZE]);
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np

with h5py.File(sys.argv[1], "r") as f:
    for name in ("compact", "dense"):
        group = f[name]
        assert "value" not in group and "drop" not in group
        assert group["keep"].id == group["items"].id
        assert h5py.h5o.get_info(group["items"].id).rc == 2
        np.testing.assert_array_equal(group["items"][:], [4, 5])
    dense = f["dense"]
    assert len(dense) == 14
    assert "member00" not in dense and "member01" not in dense
    np.testing.assert_array_equal(dense["renamed0"][:], [0])
    np.testing.assert_array_equal(dense["short"][:], [1])
"#,
    );
}

#[test]
fn writes_standard_object_refcounts_for_new_hard_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hard_link_refcount_userblock.h5");
    h5py(
        &path,
        r#"
import sys, h5py

with h5py.File(sys.argv[1], "w", userblock_size=512, libver=("v110", "v110")) as f:
    f.create_dataset("target", data=[10], dtype="<i4")
"#,
    );
    {
        let file = File::open_rw(&path).unwrap();
        let root = file.root_group().unwrap();
        root.link_hard("target", "alias").unwrap();
        assert_eq!(root.objinfo("target").unwrap().refcount, 2);
        root.link_hard("alias", "another").unwrap();
        assert_eq!(root.objinfo("alias").unwrap().refcount, 3);
    }
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np

with h5py.File(sys.argv[1], "r") as f:
    assert f["target"].id == f["alias"].id == f["another"].id
    assert h5py.h5o.get_info(f["target"].id).rc == 3
    np.testing.assert_array_equal(f["target"][:], [10])
"#,
    );
}
