//! Chunk writes anywhere in an extensible-array index, including sparse
//! regions whose data blocks, pages or super blocks were never created.
//! The fixture was written by libhdf5 1.14.5 (h5py): two 20000-element
//! datasets with 2-element chunks, `d` holding one chunk, `z` (deflate)
//! none.

use hdf5_pure_rust::{File, MutableFile};

fn sparse_writes(name: &str, mut model: Vec<i32>, seed: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ea.h5");
    std::fs::copy("tests/data/hdf5_ref/audit3_sparse_ea.h5", &path).unwrap();
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut file = MutableFile::open_rw(&path).unwrap();
    // Far-apart positions first (each reaches a new super block), then
    // random ones, some landing on chunks already written.
    let mut chunks = vec![9_999, 5_000, 2_047, 512, 40, 3];
    chunks.extend((0..150).map(|_| next() % 10_000));
    for (write, chunk) in chunks.into_iter().enumerate() {
        let values = [write as i32 * 10, write as i32 * 10 + 1];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_chunk(name, &[chunk * 2], &bytes).unwrap();
        let at = chunk as usize * 2;
        model[at..at + 2].copy_from_slice(&values);
    }
    drop(file);
    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), model);
}

#[test]
fn sparse_chunk_writes_into_an_existing_extensible_array() {
    let mut model = vec![-5; 20_000];
    model[0..2].copy_from_slice(&[1, 2]);
    sparse_writes("d", model, 0x9e37_79b9_7f4a_7c15);
}

#[test]
fn sparse_chunk_writes_into_a_filtered_extensible_array() {
    sparse_writes("z", vec![-5; 20_000], 0x2545_f491_4f6c_dd1d);
}
