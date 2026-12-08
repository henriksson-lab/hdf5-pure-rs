use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

fn h5py(path: &Path, script: &str, args: &[&str]) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .args(args)
        .output()
        .expect("run h5py reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn create_v1_btree(path: &Path, k: u16, count: usize, v108: bool) {
    h5py(
        path,
        r#"
import ctypes, sys, h5py, numpy as np
from h5py import h5f, h5p

fcpl = h5p.create(h5p.FILE_CREATE)
fapl = h5p.create(h5p.FILE_ACCESS)
if sys.argv[4] == "true":
    fapl.set_libver_bounds(h5f.LIBVER_V18, h5f.LIBVER_V18)
set_istore_k = ctypes.CDLL(h5p.__file__).H5Pset_istore_k
set_istore_k.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_istore_k.restype = ctypes.c_int
assert set_istore_k(fcpl.id, int(sys.argv[2])) == 0
fcpl.set_userblock(512)
count = int(sys.argv[3])
with h5py.File(h5f.create(sys.argv[1].encode(), fcpl=fcpl, fapl=fapl)) as f:
    data = f.create_dataset("data", shape=(100,), chunks=(1,), dtype="<i4", fillvalue=-7)
    data[:count] = np.arange(count, dtype="<i4")
with open(sys.argv[1], "rb+") as f:
    f.write(b"v1 B-tree write preflight")
"#,
        &[&k.to_string(), &count.to_string(), &v108.to_string()],
    );
    if v108 {
        assert_eq!(std::fs::read(path).unwrap()[512 + 8], 2);
    } else {
        assert_eq!(File::open(path).unwrap().create_plist().istore_k(), k);
    }
}

fn read_tree_root(path: &Path) -> (u64, u8, u16) {
    let file = File::open(path).unwrap();
    let index = file
        .dataset("data")
        .unwrap()
        .info()
        .unwrap()
        .layout
        .chunk_index_addr
        .unwrap();
    let offset = usize::try_from(index + file.userblock()).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[offset..offset + 4], b"TREE");
    let record_count = u16::from_le_bytes(bytes[offset + 6..offset + 8].try_into().unwrap());
    (index, bytes[offset + 5], record_count)
}

fn verify_contents(path: &Path, count: usize) {
    let file = File::open(path).unwrap();
    assert_eq!(file.eoa(), std::fs::metadata(path).unwrap().len());
    let mut expected = vec![-7; 100];
    for (index, output) in expected.iter_mut().take(count).enumerate() {
        *output = index as i32;
    }
    expected[0] = 777;
    let data = file.dataset("data").unwrap();
    assert_eq!(data.num_chunks().unwrap(), count);
    assert_eq!(data.read::<i32>().unwrap(), expected);
    h5py(
        path,
        r#"
import sys, h5py, numpy as np
count = int(sys.argv[2])
expected = np.full(100, -7, dtype="<i4")
expected[:count] = np.arange(count, dtype="<i4")
expected[0] = 777
with h5py.File(sys.argv[1], "r") as f:
    assert f["data"].id.get_num_chunks() == count
    np.testing.assert_array_equal(f["data"][:], expected)
"#,
        &[&count.to_string()],
    );
}

#[test]
fn v1_chunk_insertion_preflights_full_two_level_tree_with_custom_k() {
    let dir = tempfile::tempdir().unwrap();
    check_full_custom_tree(&dir.path().join("v1_custom_small_k.h5"), false);
    check_full_custom_tree(&dir.path().join("v2_custom_small_k.h5"), true);
}

fn check_full_custom_tree(path: &Path, v108: bool) {
    create_v1_btree(path, 2, 4, v108);
    let (index, level, records) = read_tree_root(path);
    assert_eq!((level, records), (0, 4));

    let mut file = MutableFile::open_rw(path).unwrap();
    for i in 4..16_i32 {
        file.write_chunk("data", &[i as u64], &i.to_le_bytes())
            .unwrap();
    }
    assert_eq!(read_tree_root(path), (index, 1, 4));
    let before = std::fs::read(path).unwrap();
    let err = file
        .write_chunk("data", &[16], &16_i32.to_le_bytes())
        .unwrap_err();
    assert!(err.to_string().contains("beyond a two-level root"));
    assert_eq!(std::fs::read(path).unwrap(), before);
    file.write_chunk("data", &[0], &777_i32.to_le_bytes())
        .unwrap();
    drop(file);
    assert_eq!(read_tree_root(path), (index, 1, 4));
    verify_contents(path, 16);
}

#[test]
fn v1_deep_tree_rejects_missing_chunk_without_writing_and_allows_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_deep_tree.h5");
    create_v1_btree(&path, 2, 40, false);
    let root = read_tree_root(&path);
    assert!(root.1 > 1);
    let before = std::fs::read(&path).unwrap();

    let mut file = MutableFile::open_rw(&path).unwrap();
    let err = file
        .write_chunk("data", &[40], &40_i32.to_le_bytes())
        .unwrap_err();
    assert!(err.to_string().contains("deeper than two levels"));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    file.write_chunk("data", &[0], &777_i32.to_le_bytes())
        .unwrap();
    drop(file);

    assert_eq!(read_tree_root(&path), root);
    verify_contents(&path, 40);
}

#[test]
fn v1_leaf_with_larger_custom_k_grows_without_splitting_at_default_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_custom_large_k.h5");
    create_v1_btree(&path, 40, 70, false);
    let (index, level, records) = read_tree_root(&path);
    assert_eq!((level, records), (0, 70));

    let mut file = MutableFile::open_rw(&path).unwrap();
    file.write_chunk("data", &[70], &70_i32.to_le_bytes())
        .unwrap();
    file.write_chunk("data", &[0], &777_i32.to_le_bytes())
        .unwrap();
    drop(file);

    assert_eq!(read_tree_root(&path), (index, 0, 71));
    verify_contents(&path, 71);
}
