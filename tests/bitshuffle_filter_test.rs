//! The third-party Bitshuffle HDF5 filter (id 32008).
//!
//! `bitshuffle_filter.h5` was written by libhdf5 1.14.5 (h5py 3.12) with the
//! Bitshuffle plugin from hdf5plugin 7.1.0 (`libver="latest"`). Each filtered
//! dataset `<name>` has an unfiltered copy `<name>_plain` holding the same
//! values. The datasets cover no compression, LZ4 and Zstd; element sizes 1,
//! 2, 4, 8 and a 12-byte compound and array type; the default block size and
//! explicit `nelems`; chunks whose element count is not a multiple of 8 or of
//! the block size, and a chunk spanning more than one default block; 2-D
//! chunks with partial edge chunks (one big-endian); shuffle before and
//! Fletcher-32 after bitshuffle.

use hdf5_pure_rust::File;

const FIXTURE: &str = "tests/data/hdf5_ref/bitshuffle_filter.h5";
#[cfg(feature = "bitshuffle")]
const DATASETS: [&str; 18] = [
    "u8_none",
    "u16_lz4",
    "u32_zstd",
    "f64_lz4",
    "i64_none",
    "u16_lz4_nelems",
    "u32_none_nelems",
    "u16_zstd_nelems",
    "u8_lz4_odd",
    "compound12_lz4",
    "compound12_none",
    "array12_zstd",
    "u16be_2d_lz4",
    "i32_2d_none",
    "u32_shuffle_lz4",
    "u16_fletcher_lz4",
    "i32_fletcher_none",
    "u64_zstd",
];

#[cfg(feature = "bitshuffle")]
fn uses_zstd(name: &str) -> bool {
    name.contains("zstd")
}

#[cfg(feature = "bitshuffle")]
#[test]
fn bitshuffle_filtered_datasets_read_like_their_plain_copies() {
    let file = File::open(FIXTURE).unwrap();
    for name in DATASETS {
        let dataset = file.dataset(name).unwrap();
        let plain = file
            .dataset(&format!("{name}_plain"))
            .unwrap()
            .read_raw()
            .unwrap();
        if uses_zstd(name) && !cfg!(feature = "zstd") {
            let error = dataset.read_raw().unwrap_err();
            assert!(
                error.to_string().contains("zstd feature"),
                "{name}: {error}"
            );
            continue;
        }
        assert_eq!(dataset.read_raw().unwrap(), plain, "{name}");
    }
    let grid = file.dataset("u16be_2d_lz4").unwrap().read::<u16>().unwrap();
    assert_eq!(grid.len(), 37 * 53);
    assert!(grid.iter().enumerate().all(|(i, &v)| v as usize == i % 97));
}

#[cfg(not(feature = "bitshuffle"))]
#[test]
fn bitshuffle_filtered_datasets_need_the_bitshuffle_feature() {
    let file = File::open(FIXTURE).unwrap();
    for name in ["u16_lz4", "u8_none"] {
        let error = file.dataset(name).unwrap().read_raw().unwrap_err();
        assert!(
            matches!(error, hdf5_pure_rust::Error::Unsupported(_)),
            "{name}: {error}"
        );
        assert!(error.to_string().contains("32008"), "{name}: {error}");
    }
}
