//! Engine datatype API (`engine::datatype_api`) checked against libhdf5's
//! H5T behaviour (audit 4, findings 10 and 23).

#![allow(deprecated, non_snake_case)]

use hdf5_pure_rust::engine::datatype_api::*;
use hdf5_pure_rust::format::messages::datatype::{ByteOrder, DatatypeClass};

fn int(size: u32, signed: bool, big_endian: bool) -> RuntimeDatatype {
    let mut b = vec![
        0x10u8,
        (if signed { 8 } else { 0 }) | u8::from(big_endian),
        0,
        0,
    ];
    b.extend_from_slice(&size.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    b.extend_from_slice(&((size * 8) as u16).to_le_bytes());
    H5T__decode_message(&b).unwrap()
}

fn f64_le() -> RuntimeDatatype {
    let mut b = vec![0x11u8, 0x20, 63, 0];
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    b.extend_from_slice(&64u16.to_le_bytes());
    b.extend_from_slice(&[52, 11, 0, 52]);
    b.extend_from_slice(&1023u32.to_le_bytes());
    H5T__decode_message(&b).unwrap()
}

fn member_names(dtype: &RuntimeDatatype) -> Vec<(String, usize)> {
    H5Tget_member_info_iter(dtype)
        .unwrap()
        .map(|f| f.map(|f| (f.name.into_owned(), f.byte_offset)).unwrap())
        .collect()
}

#[test]
fn set_ebias_only_applies_to_transient_floats() {
    // H5Tfloat.c H5Tset_ebias: "operation not defined for datatype class"
    // and "datatype is read-only".
    let mut i = int(4, true, false);
    let before = (i.message.class_bits, i.message.properties.clone());
    assert!(H5Tset_ebias(&mut i, 5).is_err());
    assert_eq!((i.message.class_bits, i.message.properties.clone()), before);

    let mut c = H5Tcreate(DatatypeClass::Compound, 8);
    H5Tinsert(&mut c, "a", 0, int(4, true, false)).unwrap();
    assert!(H5Tset_ebias(&mut c, 5).is_err());
    assert_eq!(member_names(&c), vec![("a".to_string(), 0)]);

    let mut f = f64_le();
    H5Tset_ebias(&mut f, 1000).unwrap();
    assert_eq!(H5Tget_ebias(&f), Some(1000));
    H5T_lock(&mut f);
    assert!(H5Tset_ebias(&mut f, 1).is_err());
    assert_eq!(H5Tget_ebias(&f), Some(1000));
}

#[test]
fn failed_insert_leaves_the_compound_unchanged() {
    let mut c = H5Tcreate(DatatypeClass::Compound, 8);
    let empty = H5Tcreate(DatatypeClass::Compound, 4);
    let before = (c.message.class_bits, c.message.properties.clone());
    assert!(H5Tinsert(&mut c, "e", 0, empty).is_err());
    assert_eq!((c.message.class_bits, c.message.properties.clone()), before);
    H5Tinsert(&mut c, "a", 4, int(4, true, false)).unwrap();
    assert_eq!(member_names(&c), vec![("a".to_string(), 4)]);
}

#[test]
fn insert_array_member_upgrades_the_parent() {
    // H5Tcompound.c H5T__insert -> H5T__upgrade_version.
    let i32 = int(4, true, false);
    let mut c = H5Tcreate(DatatypeClass::Compound, 16);
    H5Tinsert(&mut c, "x", 0, i32.clone()).unwrap();
    let arr = H5Tarray_create2(&i32, &[2]).unwrap();
    H5Tinsert(&mut c, "arr", 4, arr.clone()).unwrap();
    assert!(c.message.version >= arr.message.version);
    assert_eq!(
        member_names(&c),
        vec![("x".to_string(), 0), ("arr".to_string(), 4)]
    );
}

#[test]
fn variable_length_strings_match_h5t_set_size() {
    // H5T.c H5T__set_size(H5T_VARIABLE): VLEN string, uchar parent,
    // pointer size, cset and strpad kept.
    let mut s = H5Tcreate(DatatypeClass::String, 4);
    H5Tset_cset(&mut s, 1).unwrap();
    H5Tset_strpad(&mut s, 2).unwrap();
    H5Tset_size(&mut s, u32::MAX).unwrap();
    assert!(H5Tis_variable_str(&s));
    assert_eq!(H5Tget_size(&s), std::mem::size_of::<usize>());
    assert_eq!(H5Tget_cset(&s), Some(1));
    assert_eq!(H5Tget_strpad(&s), Some(2));
    assert_eq!(H5Tget_class(&s), DatatypeClass::String);
    let sup = H5Tget_super(&s).unwrap().unwrap();
    assert_eq!(sup.message.class, DatatypeClass::FixedPoint);
    assert_eq!(sup.message.size, 1);
    // Setting a size on a VL string leaves it alone.
    H5Tset_size(&mut s, 4).unwrap();
    assert_eq!(H5Tget_size(&s), std::mem::size_of::<usize>());
    // It can go into compounds and arrays.
    let mut c = H5Tcreate(DatatypeClass::Compound, 64);
    H5Tinsert(&mut c, "s", 0, s.clone()).unwrap();
    assert!(H5Tarray_create2(&s, &[2]).is_ok());
}

#[test]
fn opaque_tag_is_stored_in_the_message() {
    let mut o = H5Tcreate(DatatypeClass::Opaque, 4);
    H5Tset_tag(&mut o, "x").unwrap();
    let mut encoded = Vec::new();
    H5Tencode_into(&o, &mut encoded).unwrap();
    let decoded = H5Tdecode(&encoded).unwrap();
    assert_eq!(H5Tget_tag_ref(&decoded), Some("x"));

    let mut other = H5Tcreate(DatatypeClass::Opaque, 4);
    H5Tset_tag(&mut other, "y").unwrap();
    assert!(!H5T_cmp(&o, &other));

    let mut c = H5Tcreate(DatatypeClass::Compound, 4);
    H5Tinsert(&mut c, "o", 0, o).unwrap();
    let member = H5T_get_member_type(&c, 0).unwrap();
    assert_eq!(H5Tget_tag_ref(&member), Some("x"));

    // Tags whose padded length libhdf5 can't encode are refused.
    let mut long = H5Tcreate(DatatypeClass::Opaque, 4);
    assert!(H5Tset_tag(&mut long, "t".repeat(250)).is_err());
    assert!(H5Tset_tag(&mut long, "t".repeat(248)).is_ok());
}

#[test]
fn conversions_without_a_libhdf5_path_are_refused() {
    let i32 = int(4, true, false);
    let b32 = {
        let mut b = int(4, false, false);
        b.message.class = DatatypeClass::BitField;
        b
    };
    let mut e = H5Tenum_create(&i32).unwrap();
    H5Tenum_insert(&mut e, "A", 1).unwrap();
    let mut out = Vec::new();
    assert!(H5T_convert_into(&i32, &b32, &1i32.to_le_bytes(), &mut out).is_err());
    assert!(H5T_convert_into(&b32, &i32, &1i32.to_le_bytes(), &mut out).is_err());
    assert!(H5T_convert_into(&i32, &e, &1i32.to_le_bytes(), &mut out).is_err());
    assert!(!H5Tcompiler_conv(&i32, &e));
    // enum -> number exists (H5T__conv_enum_numeric).
    H5T_convert_into(&e, &i32, &1i32.to_le_bytes(), &mut out).unwrap();
    assert_eq!(out, 1i32.to_le_bytes());
}

#[test]
fn enum_conversion_writes_ff_for_values_with_no_destination_member() {
    let i32 = int(4, true, false);
    let mut src = H5Tenum_create(&i32).unwrap();
    H5Tenum_insert(&mut src, "A", 1).unwrap();
    H5Tenum_insert(&mut src, "B", 2).unwrap();
    let mut dst = H5Tenum_create(&i32).unwrap();
    H5Tenum_insert(&mut dst, "A", 10).unwrap();
    let mut data = 1i32.to_le_bytes().to_vec();
    data.extend_from_slice(&2i32.to_le_bytes());
    data.extend_from_slice(&3i32.to_le_bytes());
    let mut out = Vec::new();
    H5T_convert_into(&src, &dst, &data, &mut out).unwrap();
    let mut expected = 10i32.to_le_bytes().to_vec();
    expected.extend_from_slice(&[0xff; 8]);
    assert_eq!(out, expected);
}

#[test]
fn h5t_cmp_ignores_member_insertion_order() {
    let i32 = int(4, true, false);
    let mut c1 = H5Tcreate(DatatypeClass::Compound, 8);
    H5Tinsert(&mut c1, "a", 0, i32.clone()).unwrap();
    H5Tinsert(&mut c1, "b", 4, i32.clone()).unwrap();
    let mut c2 = H5Tcreate(DatatypeClass::Compound, 8);
    H5Tinsert(&mut c2, "b", 4, i32.clone()).unwrap();
    H5Tinsert(&mut c2, "a", 0, i32.clone()).unwrap();
    assert!(H5T_cmp(&c1, &c2));
    let mut c3 = H5Tcreate(DatatypeClass::Compound, 8);
    H5Tinsert(&mut c3, "a", 4, i32.clone()).unwrap();
    H5Tinsert(&mut c3, "b", 0, i32.clone()).unwrap();
    assert!(!H5T_cmp(&c1, &c3));

    let mut e1 = H5Tenum_create(&i32).unwrap();
    H5Tenum_insert(&mut e1, "X", 1).unwrap();
    H5Tenum_insert(&mut e1, "Y", 2).unwrap();
    let mut e2 = H5Tenum_create(&i32).unwrap();
    H5Tenum_insert(&mut e2, "Y", 2).unwrap();
    H5Tenum_insert(&mut e2, "X", 1).unwrap();
    assert!(H5T_cmp(&e1, &e2));
}

#[test]
fn native_type_is_native_order() {
    let be = int(4, true, true);
    let native = H5Tget_native_type(&be).unwrap();
    let expected = if cfg!(target_endian = "big") {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };
    assert_eq!(H5Tget_order(&native), Some(expected));
    assert_eq!(H5Tget_size(&native), 4);
    assert_eq!(H5Tget_sign(&native), Some(true));

    // A packed big-endian compound {i16 a @ 0, i32 b @ 2} is re-laid out
    // with native alignment.
    let mut c = H5Tcreate(DatatypeClass::Compound, 6);
    H5Tinsert(&mut c, "a", 0, int(2, true, true)).unwrap();
    H5Tinsert(&mut c, "b", 2, int(4, true, true)).unwrap();
    let native = H5Tget_native_type(&c).unwrap();
    assert_eq!(H5Tget_size(&native), 8);
    assert_eq!(
        member_names(&native),
        vec![("a".to_string(), 0), ("b".to_string(), 4)]
    );
}

#[test]
fn typed_hard_conversions_convert_and_generic_ones_refuse() {
    let mut out = Vec::new();
    H5T__conv_schar_short_into(&[0xff], &mut out).unwrap();
    assert_eq!(out, (-1i16).to_le_bytes());
    H5T__conv_int_float_into(&1i32.to_le_bytes(), &mut out).unwrap();
    assert_eq!(out, 1.0f32.to_le_bytes());
    H5T__conv_double_float_into(&1.5f64.to_le_bytes(), &mut out).unwrap();
    assert_eq!(out, 1.5f32.to_le_bytes());
    assert!(H5T__conv_double_ldouble_into(&1.5f64.to_le_bytes(), &mut out).is_err());
    assert!(matches!(
        H5T__conv_struct_into(&[1, 2], &mut out),
        Err(hdf5_pure_rust::Error::Unsupported(_))
    ));
    H5T__conv_noop_into(&[1, 2], &mut out);
    assert_eq!(out, [1, 2]);
}

#[test]
fn enum_values_must_fit_the_base_type() {
    let i8 = int(1, true, false);
    let mut e = H5Tenum_create(&i8).unwrap();
    H5Tenum_insert(&mut e, "NEG", (-1i64) as u64).unwrap();
    assert_eq!(
        H5Tenum_nameof(&e, (-1i64) as u64).unwrap().as_deref(),
        Some("NEG")
    );
    assert!(H5Tenum_insert(&mut e, "BIG", 300).is_err());
    H5Tenum_insert(&mut e, "X", 44).unwrap();
}

#[test]
fn committed_types_are_read_only() {
    let mut i = int(4, true, false);
    i.committed = true;
    assert!(H5Tset_precision(&mut i, 12).is_err());
}

#[test]
fn bit_helpers_treat_the_buffer_as_one_bit_vector() {
    assert_eq!(H5T__bit_shift(&[0x80, 0x00], 1), vec![0x00, 0x01]);
    assert_eq!(H5T__bit_shift(&[0x00, 0x01], -1), vec![0x80, 0x00]);
    assert_eq!(H5T__bit_shift(&[0xff, 0xff], 16), vec![0, 0]);
    assert_eq!(
        H5T__bit_find(&[0xff], usize::MAX, 2, H5TBitSearchDirection::Msb, true),
        None
    );
    assert_eq!(
        H5T__bit_find(&[0x04], 0, 8, H5TBitSearchDirection::Lsb, true),
        Some(2)
    );
}

#[test]
fn h5tencode_image_has_the_libhdf5_header() {
    // libhdf5 2.4.0 H5Tencode(H5T_STD_I32LE).
    let expected = [3u8, 0, 0x10, 0x08, 0, 0, 4, 0, 0, 0, 0, 0, 0x20, 0];
    let mut encoded = Vec::new();
    H5Tencode_into(&int(4, true, false), &mut encoded).unwrap();
    assert_eq!(encoded, expected);
    assert_eq!(H5Tget_size(&H5Tdecode(&expected).unwrap()), 4);
    assert!(H5Tdecode(&expected[2..]).is_err());
}
