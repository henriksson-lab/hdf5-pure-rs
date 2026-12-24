//! Datatype decoding checked against libhdf5 2.4.0, which wrote the
//! fixtures (C programs).

use hdf5_pure_rust::File;

#[test]
fn v3_compound_offsets_use_libhdf5s_width_at_power_of_two_sizes() {
    // A 256-byte compound {a @ 0, b @ 200} of i32: libhdf5 encodes member
    // offsets in log2(256) / 8 + 1 = 2 bytes.
    let file = File::open("tests/data/hdf5_ref/audit4_compound256_v3.h5").unwrap();
    let dataset = file.dataset("c256").unwrap();
    let mut fields = Vec::new();
    dataset
        .dtype()
        .unwrap()
        .compound_fields_into(&mut fields)
        .unwrap();
    let offsets: Vec<_> = fields
        .iter()
        .map(|f| (f.name.as_str(), f.byte_offset))
        .collect();
    assert_eq!(offsets, [("a", 0), ("b", 200)]);
    let raw = dataset.read_raw().unwrap();
    let field = |row: usize, at: usize| {
        i32::from_le_bytes(raw[row * 256 + at..row * 256 + at + 4].try_into().unwrap())
    };
    assert_eq!(
        [field(0, 0), field(0, 200), field(1, 0), field(1, 200)],
        [11, 22, 33, 44]
    );
}

#[test]
fn integer_padding_comes_from_the_first_class_bits_byte() {
    // H5Tset_pad(H5T_PAD_ONE, H5T_PAD_ZERO) on a 16-bit-precision i32.
    let file = File::open("tests/data/hdf5_ref/audit4_int_pad_one.h5").unwrap();
    let plist = file.dataset("p").unwrap().dtype().unwrap().create_plist();
    assert_eq!((plist.low_pad(), plist.high_pad()), (1, 0));
}

#[test]
fn checksum_crc_matches_libhdf5() {
    // H5_checksum_crc("123456789") from libhdf5 2.4.0.
    assert_eq!(
        hdf5_pure_rust::engine::support_api::H5_checksum_crc(b"123456789"),
        0xfc4f_2be9
    );
}
