//! The third-party HDF5 Zstandard filter (id 32015).
//!
//! `zstd_filter.h5` was written by libhdf5 1.14.5 (h5py) with the Zstd
//! plugin from hdf5plugin 7.1.0. Each filtered dataset `<name>` has an
//! unfiltered copy `<name>_plain` holding the same values. The datasets
//! cover compression levels 1, 3, 5, 22 and the plugin default, shuffle and
//! Fletcher-32 before zstd, a 2-D big-endian dataset with partial edge
//! chunks, and incompressible random bytes.

use hdf5_pure_rust::File;

const FIXTURE: &str = "tests/data/hdf5_ref/zstd_filter.h5";
const DATASETS: [&str; 7] = [
    "i32_level3",
    "i32_level22",
    "i32_default",
    "f64_shuffle",
    "u16be_2d_edges",
    "random_u8",
    "f32_fletcher",
];

#[cfg(feature = "zstd")]
#[test]
fn zstd_filtered_datasets_read_like_their_plain_copies() {
    let file = File::open(FIXTURE).unwrap();
    for name in DATASETS {
        let filtered = file.dataset(name).unwrap().read_raw().unwrap();
        let plain = file.dataset(&format!("{name}_plain")).unwrap();
        assert_eq!(filtered, plain.read_raw().unwrap(), "{name}");
    }
    let grid = file
        .dataset("u16be_2d_edges")
        .unwrap()
        .read::<u16>()
        .unwrap();
    assert_eq!(grid.len(), 37 * 53);
    assert!(grid.iter().enumerate().all(|(i, &v)| v as usize == i % 97));
}

#[cfg(not(feature = "zstd"))]
#[test]
fn zstd_filtered_datasets_need_the_zstd_feature() {
    let file = File::open(FIXTURE).unwrap();
    let error = file.dataset("i32_level3").unwrap().read_raw().unwrap_err();
    assert!(error.to_string().contains("32015"), "{error}");
}
