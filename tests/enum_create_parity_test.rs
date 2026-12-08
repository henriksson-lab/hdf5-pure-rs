use std::process::Command;

use hdf5_pure_rust::engine::datatype_api::{
    H5T__enum_create, H5T__sort_name, H5T__sort_value, H5T_construct_datatype, H5T_lock, H5Tcreate,
    H5Tenum_create, H5Tenum_insert, H5Tset_precision,
};
use hdf5_pure_rust::format::messages::datatype::{ByteOrder, DatatypeClass, DatatypeMessage};
use hdf5_pure_rust::Datatype;

#[test]
fn enum_construction_copies_locked_integer_bases_and_rejects_non_integers() {
    let result = Command::new("python3")
        .args([
            "-c",
            r#"
from h5py import h5t

for datatype in (h5t.STD_B16BE, h5t.IEEE_F32LE):
    try:
        h5t.enum_create(datatype)
    except ValueError as err:
        assert "not an integer data type" in str(err).lower()
    else:
        raise AssertionError("enum constructor accepted a non-integer base")

base = h5t.STD_U16BE.copy()
base.set_precision(11)
base.set_offset(2)
base.lock()
enum = h5t.enum_create(base)
copied = enum.get_super()
assert copied.get_precision() == 11
assert copied.get_offset() == 2
assert copied.get_size() == 2
assert copied.get_order() == h5t.ORDER_BE
assert copied.get_sign() == h5t.SGN_NONE
enum.enum_insert(b"first", 3)
enum.lock()
enum.enum_insert(b"second", 5)
assert enum.get_nmembers() == 2
"#,
        ])
        .output()
        .expect("run h5py datatype reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    for (class, size) in [
        (DatatypeClass::BitField, 2),
        (DatatypeClass::FloatingPoint, 4),
    ] {
        let base = H5Tcreate(class, size);
        assert!(H5Tenum_create(&base).is_err());
        assert!(H5T__enum_create(&base).is_err());
        assert!(DatatypeMessage::enum_create(base.message.clone()).is_err());
        let base = Datatype::from_descriptor_owned(base.message).unwrap();
        assert!(Datatype::enum_create(&base).is_err());
    }

    let packed = DatatypeMessage {
        version: 1,
        class: DatatypeClass::FixedPoint,
        class_bits: [1, 0, 0],
        size: 2,
        properties: vec![2, 0, 11, 0],
    };
    let mut base = H5T_construct_datatype(packed.clone());
    H5T_lock(&mut base);
    let mut enumeration = H5Tenum_create(&base).unwrap();
    assert!(!enumeration.locked);
    assert!(!enumeration.immutable);
    let copied = enumeration.message.enum_base().unwrap();
    assert_eq!(copied.precision(), Some(11));
    assert_eq!(copied.bit_offset(), Some(2));
    assert_eq!(copied.byte_order(), Some(ByteOrder::BigEndian));
    assert_eq!(copied.is_signed(), Some(false));
    assert_eq!(copied.size, 2);
    assert_eq!(copied.properties, packed.properties);
    H5Tenum_insert(&mut enumeration, "first", 3 << 2).unwrap();
    H5T_lock(&mut enumeration);
    H5Tenum_insert(&mut enumeration, "second", 5 << 2).unwrap();
    assert_eq!(enumeration.message.enum_nmembers(), Some(2));
}

#[test]
fn sorting_retains_the_embedded_base_of_previously_constructed_enums() {
    let mut base = H5Tcreate(DatatypeClass::FixedPoint, 2);
    H5Tset_precision(&mut base, 16).unwrap();
    let mut enumeration = H5Tenum_create(&base).unwrap();
    H5Tenum_insert(&mut enumeration, "zeta", 2).unwrap();
    H5Tenum_insert(&mut enumeration, "alpha", 3).unwrap();

    // Older versions of the crate accepted an otherwise identical
    // BitField base message. Keep existing runtime metadata usable.
    enumeration.message.properties[0] |= 4;
    H5T__sort_name(&mut enumeration, None).unwrap();
    H5T__sort_value(&mut enumeration, None).unwrap();
    let legacy_base = enumeration.message.enum_base().unwrap();
    assert_eq!(legacy_base.class, DatatypeClass::BitField);
    assert_eq!(legacy_base.size, base.message.size);
    assert_eq!(legacy_base.properties, base.message.properties);
    assert_eq!(enumeration.message.enum_valueof("zeta").unwrap(), Some(2));
    assert_eq!(enumeration.message.enum_valueof("alpha").unwrap(), Some(3));
}
