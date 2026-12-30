//! Early allocation into an existing extensible-array chunk index, and
//! write_chunk into one, go through one in-memory edit of the array: each
//! block is read once and written back once, as libhdf5's metadata cache
//! does for `H5D__chunk_allocate`.
//!
//! `audit4_early_alloc_ea.h5` was written by libhdf5 1.14.5 (h5py,
//! libver latest). All datasets are int32, unlimited, fill value 7:
//! `plain` (10 elements, chunk 10, early allocation), `paged` (1
//! element, chunk 1, early: its later data blocks are paged), `gz` (10
//! elements, chunk 10, deflate, early) and `late` (40 elements, chunk
//! 4, late allocation, elements 0..8 written as 0..8).
//!
//! The libhdf5 growth figures below are h5py's for the same resizes.

use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

const FIXTURE: &str = "tests/data/hdf5_ref/audit4_early_alloc_ea.h5";

fn copy_fixture(dir: &tempfile::TempDir) -> PathBuf {
    let path = dir.path().join("ea.h5");
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

fn h5py_available() -> bool {
    Command::new("python3")
        .args(["-c", "import h5py"])
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Check with libhdf5 (h5py) that `name` reads as `expected`.
fn check_with_h5py(path: &Path, name: &str, expected: &[i32]) {
    if !h5py_available() {
        return;
    }
    let expected = expected
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let script = format!(
        "import sys, h5py, numpy as np\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   np.testing.assert_array_equal(f['{name}'][:], np.array([{expected}], dtype='i4'))\n"
    );
    let output = Command::new("python3")
        .args(["-c", &script])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Resize `name` through `steps` and check the file grew by at most
/// `max_growth` bytes and reads as fill value 7 throughout.
fn check_early_growth(name: &str, steps: &[u64], max_growth: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir);
    let before = std::fs::metadata(&path).unwrap().len();
    let mut file = MutableFile::open_rw(&path).unwrap();
    for &len in steps {
        file.resize_dataset(name, &[len]).unwrap();
    }
    drop(file);
    let growth = std::fs::metadata(&path).unwrap().len() - before;
    assert!(growth <= max_growth, "{name}: file grew by {growth} bytes");
    let len = *steps.last().unwrap() as usize;
    let expected = vec![7; len];
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), expected);
    drop(file);
    check_with_h5py(&path, name, &expected);
}

#[test]
fn early_allocation_grows_the_file_like_libhdf5() {
    // libhdf5: 109 742 bytes, of which 80 000 are chunks.
    check_early_growth("plain", &[5_010, 10_010, 15_010, 20_010], 110_000);
}

#[test]
fn early_allocation_into_paged_data_blocks_grows_the_file_like_libhdf5() {
    // libhdf5: 364 348 bytes; paged data blocks are allocated whole.
    check_early_growth("paged", &[30_000], 365_000);
}

#[test]
fn early_allocation_of_filtered_chunks_grows_the_file_like_libhdf5() {
    // libhdf5: 28 402 bytes; the fill chunk deflates to a few bytes.
    check_early_growth("gz", &[2_010, 4_010, 6_010, 8_010], 29_000);
}

#[test]
fn write_chunk_updates_an_existing_libhdf5_array_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir);
    let mut expected: Vec<i32> = (0..8).chain(std::iter::repeat_n(7, 4_992)).collect();
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.resize_dataset("late", &[5_000]).unwrap();
    // An inline element, an index-block data block, and chunks in super
    // blocks (some in paged data blocks), out of order.
    for start in [4_000u64, 8, 36, 2_400, 4_996, 100, 4] {
        let values: Vec<i32> = (0..4).map(|i| 1_000 + start as i32 + i).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_chunk("late", &[start], &bytes).unwrap();
        expected[start as usize..start as usize + 4].copy_from_slice(&values);
    }
    drop(file);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("late").unwrap().read::<i32>().unwrap(),
        expected
    );
    drop(file);
    check_with_h5py(&path, "late", &expected);
}
