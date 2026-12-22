//! Complex number datatypes (libhdf5 2.x, class 11). The fixture
//! `audit2_complex.h5` was written by libhdf5 2.4.0.

use hdf5_pure_rust::{DeriveH5Type, File, H5Value};

#[derive(DeriveH5Type, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct C64 {
    re: f64,
    im: f64,
}

#[derive(DeriveH5Type, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct C32 {
    real: f32,
    imag: f32,
}

fn open() -> File {
    File::open("tests/data/hdf5_ref/audit2_complex.h5").unwrap()
}

#[test]
fn complex_datasets_read_into_compatible_structs() {
    let file = open();
    let expected = [
        C64 { re: 1.5, im: -2.0 },
        C64 { re: 3.0, im: 4.0 },
        C64 {
            re: -0.25,
            im: 1e10,
        },
    ];
    assert_eq!(
        file.dataset("c64le").unwrap().read::<C64>().unwrap(),
        expected
    );
    // Big-endian f32 parts, chunked and deflated, widened to f64.
    assert_eq!(
        file.dataset("c32be").unwrap().read::<C64>().unwrap(),
        [
            C64 { re: 1.5, im: -2.0 },
            C64 { re: 3.0, im: 4.0 },
            C64 { re: -0.25, im: 8.0 },
        ]
    );
    assert_eq!(
        file.dataset("c32be").unwrap().read::<C32>().unwrap()[1],
        C32 {
            real: 3.0,
            imag: 4.0
        }
    );
    assert_eq!(
        file.attr("za").unwrap().read::<C64>().unwrap(),
        [expected[1]]
    );
}

#[test]
fn complex_to_scalar_reads_take_the_real_part() {
    // H5T__conv_complex_f / _i.
    let file = open();
    assert_eq!(
        file.dataset("c64le").unwrap().read::<f64>().unwrap(),
        [1.5, 3.0, -0.25]
    );
    assert_eq!(
        file.dataset("c64le").unwrap().read::<i32>().unwrap(),
        [1, 3, 0]
    );
}

#[test]
fn complex_compound_members_read_as_values_and_fields() {
    let file = open();
    let rec = file.dataset("rec").unwrap();
    assert_eq!(
        rec.read_field_values("z").unwrap(),
        [
            H5Value::Complex(1.0, 2.0),
            H5Value::Complex(3.0, -4.0),
            H5Value::Complex(0.5, 0.0),
        ]
    );
    assert_eq!(
        rec.read_field::<C32>("z").unwrap()[1],
        C32 {
            real: 3.0,
            imag: -4.0
        }
    );
    assert_eq!(rec.read_field::<i32>("k").unwrap(), [7, 8, 9]);
}

#[test]
fn structs_that_are_not_complex_compatible_are_refused() {
    #[derive(DeriveH5Type, Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    struct Swapped {
        im: f64,
        re: f64,
    }
    let file = open();
    assert!(file.dataset("c64le").unwrap().read::<Swapped>().is_err());
}
