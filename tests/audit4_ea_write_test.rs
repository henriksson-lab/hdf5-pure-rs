//! Extensible-array chunk writes in any order, as libhdf5's
//! H5EA__lookup_elmt does them: every block is created in place.
//!
//! `audit4_ea_write.h5` was written by libhdf5 1.14.5 (h5py) with 8-byte
//! addresses: `ref` holds all 300 one-element chunks, written by libhdf5
//! in order; `fwd`, `rev` (300 chunks) and `big` (4000 chunks) are
//! empty, with fill value -1. `audit4_ea_write_sa2.h5` has 2-byte
//! addresses: `d` (100 one-element chunks, empty), and `early` (4
//! elements) and `early0` (0 elements), early-allocated datasets with
//! 4-element chunks.

use std::path::Path;

use hdf5_pure_rust::{File, MutableFile};

const FIXTURE: &str = "tests/data/hdf5_ref/audit4_ea_write.h5";
const FIXTURE_SA2: &str = "tests/data/hdf5_ref/audit4_ea_write_sa2.h5";

fn copy_fixture(dir: &tempfile::TempDir, fixture: &str) -> std::path::PathBuf {
    let path = dir.path().join("ea.h5");
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn uint_le(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |value, &byte| (value << 8) | u64::from(byte))
}

/// The statistics of an extensible-array header: super-block count and
/// size, data-block count and size, max index set and realized elements.
fn ea_header_stats(bytes: &[u8], header_addr: u64) -> [u64; 6] {
    let at = usize::try_from(header_addr).unwrap();
    assert_eq!(&bytes[at..at + 4], b"EAHD");
    let stats = at + 12;
    std::array::from_fn(|i| uint_le(&bytes[stats + 8 * i..stats + 8 * i + 8]))
}

/// Every super block and data block owned by the header, as (magic,
/// stored block offset), found by scanning the file for their signatures.
fn ea_block_offsets(bytes: &[u8], header_addr: u64) -> Vec<([u8; 4], u64)> {
    let at = usize::try_from(header_addr).unwrap();
    let offset_size = (usize::from(bytes[at + 7]) + 7) / 8;
    let mut blocks = Vec::new();
    for pos in 0..bytes.len().saturating_sub(14 + offset_size) {
        let magic = &bytes[pos..pos + 4];
        if (magic == b"EADB" || magic == b"EASB")
            && uint_le(&bytes[pos + 6..pos + 14]) == header_addr
        {
            let offset = uint_le(&bytes[pos + 14..pos + 14 + offset_size]);
            blocks.push((magic.try_into().unwrap(), offset));
        }
    }
    blocks.sort();
    blocks
}

fn index_addr(path: &Path, name: &str) -> u64 {
    File::open(path)
        .unwrap()
        .dataset(name)
        .unwrap()
        .info()
        .unwrap()
        .layout
        .chunk_index_addr
        .unwrap()
}

fn write_in_order(path: &Path, name: &str, order: impl IntoIterator<Item = u64>) {
    let mut file = MutableFile::open_rw(path).unwrap();
    for chunk in order {
        let value = i32::try_from(chunk).unwrap();
        file.write_chunk(name, &[chunk], &value.to_le_bytes())
            .unwrap();
    }
}

/// A deterministic permutation of 0..n (xorshift Fisher-Yates).
fn shuffled(n: u64, mut state: u64) -> Vec<u64> {
    let mut order: Vec<u64> = (0..n).collect();
    for i in (1..order.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        order.swap(i, usize::try_from(state % (i as u64 + 1)).unwrap());
    }
    order
}

#[test]
fn in_place_writes_store_libhdf5_block_offsets_in_any_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir, FIXTURE);
    write_in_order(&path, "fwd", 0..300);
    write_in_order(&path, "rev", (0..300).rev());

    let bytes = std::fs::read(&path).unwrap();
    let ref_addr = index_addr(&path, "ref");
    let expected_blocks = ea_block_offsets(&bytes, ref_addr);
    // H5EA__lookup_elmt: index-block data blocks at start_idx + global
    // dblk_idx * dblk_nelmts, then the first super block and its block.
    let dblocks: Vec<u64> = expected_blocks
        .iter()
        .filter(|(magic, _)| magic == b"EADB")
        .map(|&(_, offset)| offset)
        .collect();
    assert_eq!(dblocks, [0, 48, 112, 144, 240, 368, 432]);
    let expected_stats = ea_header_stats(&bytes, ref_addr);
    let file = File::open(&path).unwrap();
    let expected: Vec<i32> = (0..300).collect();
    assert_eq!(
        file.dataset("ref").unwrap().read::<i32>().unwrap(),
        expected
    );
    for name in ["fwd", "rev"] {
        let addr = index_addr(&path, name);
        assert_eq!(ea_block_offsets(&bytes, addr), expected_blocks, "{name}");
        assert_eq!(ea_header_stats(&bytes, addr), expected_stats, "{name}");
        assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), expected);
    }
}

/// Writing every chunk of `big` in the given order must create each
/// block once, in place, rather than rewriting the array.
fn check_compact_growth(order: Vec<u64>) {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir, FIXTURE);
    let before = std::fs::metadata(&path).unwrap().len();
    write_in_order(&path, "big", order);
    let after = std::fs::metadata(&path).unwrap().len();
    // libhdf5 (h5py) grows the file by 50 408 bytes for the same reverse
    // writes: 16 KB of chunks, the rest index blocks. Rewriting the array
    // on every sparse write made it about 700 KB.
    assert!(
        after - before < 52_000,
        "file grew by {} bytes",
        after - before
    );

    let bytes = std::fs::read(&path).unwrap();
    let addr = index_addr(&path, "big");
    let [super_blocks, _, data_blocks, _, max_index_set, _] = ea_header_stats(&bytes, addr);
    assert_eq!(max_index_set, 4000);
    let blocks = ea_block_offsets(&bytes, addr);
    let count = |kind: &[u8; 4]| blocks.iter().filter(|(magic, _)| magic == kind).count();
    assert_eq!(count(b"EASB") as u64, super_blocks);
    assert_eq!(count(b"EADB") as u64, data_blocks);
    let expected: Vec<i32> = (0..4000).collect();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("big").unwrap().read::<i32>().unwrap(),
        expected
    );
}

#[test]
fn reverse_order_writes_grow_the_file_linearly() {
    check_compact_growth((0..4000).rev().collect());
}

#[test]
fn random_order_writes_grow_the_file_linearly() {
    check_compact_growth(shuffled(4000, 0x9e37_79b9_7f4a_7c15));
}

/// Pad a copy of the 2-byte-address fixture so that `room` bytes of
/// address space are left after its end. The padding is unused space.
fn pad_to_room(path: &Path, room: u64) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_len(0xffff - room).unwrap();
}

#[test]
fn first_write_that_runs_out_of_address_space_leaves_the_file_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir, FIXTURE_SA2);
    // Room for the chunk but not for the new index.
    pad_to_room(&path, 12);
    let before = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    assert!(file.write_chunk("d", &[0], &10i32.to_le_bytes()).is_err());
    assert!(std::fs::read(&path).unwrap() == before, "file changed");
}

#[test]
fn write_that_runs_out_of_address_space_leaves_the_file_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir, FIXTURE_SA2);
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.write_chunk("d", &[0], &10i32.to_le_bytes()).unwrap();
    drop(file);
    // Room for a 4-byte chunk but not for the data block chunk 50 needs.
    pad_to_room(&path, 12);
    let before = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    assert!(file.write_chunk("d", &[50], &11i32.to_le_bytes()).is_err());
    assert!(std::fs::read(&path).unwrap() == before, "file changed");
    // A chunk that needs no new block still fits.
    file.write_chunk("d", &[3], &12i32.to_le_bytes()).unwrap();
    drop(file);
    let mut expected = vec![-1; 100];
    expected[0] = 10;
    expected[3] = 12;
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<i32>().unwrap(), expected);
}

/// Resizing an early-allocated dataset allocates every new chunk. When
/// they cannot all fit in the address range, the resize must fail before
/// it writes anything.
fn check_early_resize_overflow(name: &str, old_len: usize) {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(&dir, FIXTURE_SA2);
    let before = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    assert!(file.resize_dataset(name, &[20_000]).is_err());
    assert!(std::fs::read(&path).unwrap() == before, "file changed");
    drop(file);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset(name).unwrap().read::<i32>().unwrap(),
        vec![0; old_len]
    );
    drop(file);

    // A resize that fits still works.
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.resize_dataset(name, &[2_000]).unwrap();
    drop(file);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset(name).unwrap().read::<i32>().unwrap(),
        vec![0; 2_000]
    );
}

#[test]
fn early_resize_of_an_existing_array_that_cannot_fit_leaves_the_file_unchanged() {
    check_early_resize_overflow("early", 4);
}

#[test]
fn early_resize_creating_an_array_that_cannot_fit_leaves_the_file_unchanged() {
    check_early_resize_overflow("early0", 0);
}
