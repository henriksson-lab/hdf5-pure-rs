//! SZip (filter 4) reads against files written by libhdf5 with libaec.
//!
//! `szip_fixtures.h5` comes from `scripts/generate-szip-fixtures.c`: every
//! SZip dataset `NAME` has an unfiltered copy `NAME_raw` written from the
//! same buffer.

use hdf5_pure_rust::filters::szip::{
    H5Z_SZIP_PARM_BPP, H5Z_SZIP_PARM_MASK, H5Z_SZIP_PARM_PPB, H5Z_SZIP_PARM_PPS,
    H5_SZIP_LSB_OPTION_MASK, H5_SZIP_MSB_OPTION_MASK, H5_SZIP_NN_OPTION_MASK,
};
use hdf5_pure_rust::format::messages::filter_pipeline::{
    FilterDesc, FilterPipelineMessage, FILTER_FLETCHER32, FILTER_SHUFFLE, FILTER_SZIP,
};
use hdf5_pure_rust::{Error, File};

const FIXTURES: &str = "tests/data/hdf5_ref/szip_fixtures.h5";

fn szip_params(file: &File, name: &str) -> Vec<u32> {
    let filters = file.dataset(name).unwrap().filters().unwrap();
    filters
        .iter()
        .find(|filter| filter.id == FILTER_SZIP)
        .unwrap_or_else(|| panic!("{name} has no SZip filter"))
        .client_data
        .clone()
}

#[test]
fn szip_datasets_read_like_their_unfiltered_copies() {
    let file = File::open(FIXTURES).unwrap();
    let names = file.member_names().unwrap();
    let mut checked = 0;
    for name in &names {
        if name.ends_with("_raw") || name.ends_with("_libhdf5_read") || name == "nn_u24" {
            continue;
        }
        let szip = file.dataset(name).unwrap().read_raw().unwrap();
        let raw = file
            .dataset(&format!("{name}_raw"))
            .unwrap()
            .read_raw()
            .unwrap();
        assert_eq!(szip, raw, "{name}");
        szip_params(&file, name);
        checked += 1;
    }
    assert_eq!(checked, 26);
}

#[test]
fn szip_parameters_are_the_ones_libhdf5_set() {
    let file = File::open(FIXTURES).unwrap();
    let cases: &[(&str, u32, u32, u32, bool, bool)] = &[
        // name, bits per pixel, pixels per block, pixels per scanline, NN, MSB
        ("ec_u8", 8, 8, 400, false, false),
        ("nn_i16be", 16, 16, 400, true, true),
        ("nn_i32be", 32, 8, 300, true, true),
        ("nn_f64be", 64, 32, 150, true, true),
        ("nn_u32_prec20", 20, 8, 600, true, false),
        ("nn_u16be_prec12", 12, 16, 600, true, true),
        ("nn_u24", 24, 8, 600, true, false),
        // Rows of 45 pixels: scanlines are padded to whole blocks.
        ("nn_i16_2d", 16, 8, 45, true, false),
        // Rows shorter than a block: the scanline is the whole chunk.
        ("ec_f32_2d_short_rows", 32, 32, 600, false, false),
    ];
    for &(name, bpp, ppb, pps, nn, msb) in cases {
        let cd = szip_params(&file, name);
        assert_eq!(cd.len(), 4, "{name}");
        assert_eq!(cd[H5Z_SZIP_PARM_BPP], bpp, "{name} bits per pixel");
        assert_eq!(cd[H5Z_SZIP_PARM_PPB], ppb, "{name} pixels per block");
        assert_eq!(cd[H5Z_SZIP_PARM_PPS], pps, "{name} pixels per scanline");
        let mask = cd[H5Z_SZIP_PARM_MASK];
        assert_eq!(mask & H5_SZIP_NN_OPTION_MASK != 0, nn, "{name} NN");
        assert_eq!(mask & H5_SZIP_MSB_OPTION_MASK != 0, msb, "{name} MSB");
        assert_eq!(mask & H5_SZIP_LSB_OPTION_MASK != 0, !msb, "{name} LSB");
    }
}

#[test]
fn szip_typed_reads_convert_byte_order() {
    let file = File::open(FIXTURES).unwrap();
    let be: Vec<f64> = file.dataset("nn_f64be").unwrap().read().unwrap();
    let raw: Vec<f64> = file.dataset("nn_f64be_raw").unwrap().read().unwrap();
    assert_eq!(be.len(), 300);
    assert_eq!(be, raw);
    let ints: Vec<i32> = file.dataset("nn_i32be").unwrap().read().unwrap();
    let raw: Vec<i32> = file.dataset("nn_i32be_raw").unwrap().read().unwrap();
    assert_eq!(ints, raw);
}

/// libhdf5 stores a 3-byte integer as 24-bit szip samples in 4-byte words,
/// so it does not read back what it wrote. A reader can only decode what
/// is stored; this crate decodes it exactly as libhdf5 does.
#[test]
fn szip_three_byte_integers_read_as_libhdf5_reads_them() {
    let file = File::open(FIXTURES).unwrap();
    let ours = file.dataset("nn_u24").unwrap().read_raw().unwrap();
    let libhdf5 = file
        .dataset("nn_u24_libhdf5_read")
        .unwrap()
        .read_raw()
        .unwrap();
    let written = file.dataset("nn_u24_raw").unwrap().read_raw().unwrap();
    assert_eq!(ours, libhdf5);
    assert_ne!(ours, written);
}

#[test]
fn szip_libhdf5_test_suite_files_read() {
    let file = File::open("tests/data/hdf5_ref/h5repack_szip.h5").unwrap();
    let values: Vec<i32> = file.dataset("dset_szip").unwrap().read().unwrap();
    assert_eq!(values, (0..800).collect::<Vec<i32>>());

    let file = File::open("tests/data/hdf5_ref/noencoder.h5").unwrap();
    let values: Vec<i32> = file
        .dataset("noencoder_szip_dset.h5")
        .unwrap()
        .read()
        .unwrap();
    let mut expected: Vec<i32> = (0..10).collect();
    expected.resize(20, 0);
    assert_eq!(values, expected);
    let values: Vec<i32> = file
        .dataset("noencoder_szip_shuffle_fletcher_dset.h5")
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(values, (0..10).collect::<Vec<i32>>());
}

fn szip_pipeline(cd: Vec<u32>) -> FilterPipelineMessage {
    FilterPipelineMessage {
        version: 2,
        filters: vec![FilterDesc {
            id: FILTER_SZIP,
            name: None,
            flags: 1,
            client_data: cd,
        }],
    }
}

#[test]
fn szip_malformed_chunks_fail_as_invalid_format() {
    let file = File::open(FIXTURES).unwrap();
    let cd = szip_params(&file, "nn_i16_2d");
    let pipeline = szip_pipeline(cd.clone());

    let cases: Vec<(Vec<u8>, Vec<u32>)> = vec![
        // Too short for the size prefix.
        (vec![1, 2, 3], cd.clone()),
        // Size prefix only.
        (vec![16, 0, 0, 0], cd.clone()),
        // Stream ends long before the stated size.
        (vec![0, 1, 0, 0, 0xde, 0xad], cd.clone()),
        // Wrong number of parameters.
        (vec![16, 0, 0, 0, 0, 0], vec![cd[0], cd[1]]),
        // Odd pixels per block.
        (vec![16, 0, 0, 0, 0, 0], vec![cd[0], 7, cd[2], cd[3]]),
    ];
    for (data, cd) in cases {
        let pipeline = szip_pipeline(cd);
        let err = hdf5_pure_rust::filters::apply_pipeline_reverse(&data, &pipeline, 2)
            .expect_err("malformed SZip input must fail");
        assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
    }

    // Every truncation and many bit flips of a chunk fail cleanly or
    // decode to the stated size; none panic.
    let mut chunk = 600u32.to_le_bytes().to_vec();
    chunk.extend(std::iter::repeat_n(0x5a, 64));
    let mut state = 0x1234_5678u32;
    for len in 0..chunk.len() {
        let _ = hdf5_pure_rust::filters::apply_pipeline_reverse(&chunk[..len], &pipeline, 2);
    }
    for _ in 0..2000 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let mut corrupt = chunk.clone();
        let at = 4 + (state as usize % (corrupt.len() - 4));
        corrupt[at] ^= 1 << (state >> 29);
        if let Ok(out) = hdf5_pure_rust::filters::apply_pipeline_reverse(&corrupt, &pipeline, 2) {
            assert_eq!(out.len(), 600);
        }
    }
}

#[test]
fn szip_chunks_claiming_oversized_output_are_rejected() {
    let file = File::open(FIXTURES).unwrap();
    let pipeline = szip_pipeline(szip_params(&file, "ec_u8"));
    let chunk = [0, 0, 0, 0x40, 0xff, 0xff];
    let err = hdf5_pure_rust::filters::apply_pipeline_reverse_with_mask_expected(
        &chunk, &pipeline, 1, 0, 400,
    )
    .expect_err("a 1 GiB claim for a 400-byte chunk must be rejected");
    assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
}

#[test]
fn szip_runs_between_shuffle_and_fletcher32() {
    let file = File::open(FIXTURES).unwrap();
    let ids: Vec<u16> = file
        .dataset("shuffle_szip_fletcher32")
        .unwrap()
        .filters()
        .unwrap()
        .iter()
        .map(|filter| filter.id)
        .collect();
    assert_eq!(ids, [FILTER_SHUFFLE, FILTER_SZIP, FILTER_FLETCHER32]);
}
