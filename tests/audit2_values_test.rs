//! Value-conversion regressions from the second audit. The fixture
//! `audit2_values_misc.h5` was written by libhdf5 2.4.0.

use hdf5_pure_rust::{File, H5Type};

fn open() -> File {
    File::open("tests/data/hdf5_ref/audit2_values_misc.h5").unwrap()
}

/// libhdf5 converts bitfields only to bitfields; reading the bits through
/// an integer is kept, a float conversion is refused.
#[test]
fn bitfields_do_not_convert_to_floats() {
    let file = open();
    let bits = file.dataset("bits").unwrap();
    assert_eq!(bits.read::<u8>().unwrap(), [0x0f, 0xf0]);
    assert!(matches!(
        bits.read::<f32>(),
        Err(hdf5_pure_rust::Error::Unsupported(_))
    ));
    assert!(bits.read::<f64>().is_err());
}

/// Latin-1 bytes in an ASCII-tagged string (libhdf5 passes them through)
/// are replaced, rather than failing the whole read.
#[test]
fn non_utf8_strings_are_read_lossily() {
    let file = open();
    let expected = ["caf\u{fffd}", "ok"];
    assert_eq!(
        file.dataset("latin1_fixed")
            .unwrap()
            .read_strings()
            .unwrap(),
        expected
    );
    assert_eq!(
        file.dataset("latin1_vlen").unwrap().read_strings().unwrap(),
        expected
    );
    assert_eq!(
        file.attr("latin1_attr").unwrap().read_string().unwrap(),
        expected[0]
    );
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Half3([u8; 6]);
unsafe impl H5Type for Half3 {
    fn type_size() -> usize {
        6
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Int24x3([u8; 9]);
unsafe impl H5Type for Int24x3 {
    fn type_size() -> usize {
        9
    }
}

/// Array elements without a native Rust type still come back in native
/// byte order, like the 1/2/4/8-byte ones.
#[test]
fn narrow_array_elements_are_byte_swapped_to_native_order() {
    let file = open();
    let half = file.dataset("f16be_arr").unwrap().read::<Half3>().unwrap();
    let int24 = file
        .dataset("i24be_arr")
        .unwrap()
        .read::<Int24x3>()
        .unwrap();
    if cfg!(target_endian = "little") {
        // 1.0, -2.0 and 65504 as little-endian halves.
        assert_eq!(half, [Half3([0x00, 0x3c, 0x00, 0xc0, 0xff, 0x7b])]);
        // 1, -2 and 65536 as little-endian 24-bit integers.
        assert_eq!(int24, [Int24x3([1, 0, 0, 0xfe, 0xff, 0xff, 0, 0, 1])]);
    }
}

/// A 1 GiB dataset stored in an external file that doesn't exist fails
/// before the read buffer is allocated.
#[test]
fn missing_external_file_fails_before_allocating() {
    let file = open();
    let err = file.dataset("ext_missing").unwrap().read_raw().unwrap_err();
    assert!(err.to_string().contains("missing_external.raw"), "{err}");
}
