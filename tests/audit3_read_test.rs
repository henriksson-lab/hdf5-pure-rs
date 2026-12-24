//! Virtual dataset reads checked against libhdf5 1.14.5 (h5py), which
//! wrote the fixtures.

use hdf5_pure_rust::{DatasetAccess, File};

#[test]
fn vds_extent_comes_from_bounded_virtual_selections() {
    // Three 1-D sources of 10 placed as the rows / columns of a 2-D VDS.
    let file = File::open("tests/data/hdf5_ref/audit3_vds_rank.h5").unwrap();
    let rows = file.dataset("rows").unwrap();
    assert_eq!(rows.shape().unwrap(), [3, 10]);
    let expected: Vec<f64> = (0..30).map(f64::from).collect();
    assert_eq!(rows.read::<f64>().unwrap(), expected);
    let cols = file.dataset("cols").unwrap();
    assert_eq!(cols.shape().unwrap(), [10, 3]);
    let expected: Vec<f64> = (0..10)
        .flat_map(|i| (0..3).map(move |s| f64::from(s * 10 + i)))
        .collect();
    assert_eq!(cols.read::<f64>().unwrap(), expected);
}

#[test]
fn printf_vds_extent_stops_at_the_first_missing_source() {
    // Sources src_0, src_1 and src_3 exist (5 elements each); src_2 does not.
    let file = File::open("tests/data/hdf5_ref/audit3_vgap/vds_printf.h5").unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.shape().unwrap(), [10]);
    // With a gap of 1 the extent reaches past the hole (H5Pset_virtual_printf_gap).
    let access = DatasetAccess::new().with_virtual_printf_gap(1);
    assert_eq!(v.shape_with_access(&access).unwrap(), [20]);
}

#[test]
fn crafted_vds_source_element_size_is_an_error_not_an_abort() {
    let file = File::open("tests/data/hdf5_ref/audit3_vds_huge_element.h5").unwrap();
    assert!(file.dataset("d").unwrap().read::<f64>().is_err());
}
