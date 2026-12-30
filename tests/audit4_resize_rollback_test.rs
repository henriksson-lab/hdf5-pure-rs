//! A resize that fails part-way leaves the file as it was.
//!
//! Both fixtures were written by libhdf5 1.14.5 (h5py) with 2-byte file
//! addresses, so the address range runs out after about 64 KiB. Each holds
//! an early-allocated int32 dataset with fill value 5: `v1` (40 elements,
//! chunks of 4) in a v1 B-tree, `bt2` (8x8, chunks of 4x4) in a v2 B-tree.
//! Growing them allocates chunks into the existing B-tree, which updates
//! nodes already in the file before the address range runs out.

use hdf5_pure_rust::{File, MutableFile};

fn check_failed_resize_is_undone(fixture: &str, name: &str, too_big: &[u64], fits: &[u64]) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rollback.h5");
    std::fs::copy(format!("tests/data/hdf5_ref/{fixture}"), &path).unwrap();
    let before = std::fs::read(&path).unwrap();
    let old_len: u64 = File::open(&path)
        .unwrap()
        .dataset(name)
        .unwrap()
        .shape()
        .unwrap()
        .iter()
        .product();

    let mut file = MutableFile::open_rw(&path).unwrap();
    assert!(file.resize_dataset(name, too_big).is_err());
    assert!(std::fs::read(&path).unwrap() == before, "file changed");

    // The same handle is still usable, and a resize that fits works.
    file.resize_dataset(name, fits).unwrap();
    drop(file);
    let file = File::open(&path).unwrap();
    let dataset = file.dataset(name).unwrap();
    assert_eq!(dataset.shape().unwrap(), fits);
    let new_len: u64 = fits.iter().product();
    assert!(new_len > old_len);
    assert_eq!(dataset.read::<i32>().unwrap(), vec![5; new_len as usize]);
}

#[test]
fn failed_early_resize_into_a_v1_btree_is_undone() {
    check_failed_resize_is_undone("audit4_resize_rollback_sa2.h5", "v1", &[40_000], &[400]);
}

#[test]
fn failed_early_resize_into_a_v2_btree_is_undone() {
    check_failed_resize_is_undone(
        "audit4_resize_rollback_bt2_sa2.h5",
        "bt2",
        &[400, 400],
        &[40, 40],
    );
}
