use std::process::Command;

use hdf5_pure_rust::engine::datatype_api::{
    H5T__sort_name, H5T__sort_value, H5T_construct_datatype, H5T_lock,
};
use hdf5_pure_rust::format::messages::datatype::DatatypeMessage;

#[test]
fn enum_sorts_follow_native_byte_order_without_reencoding_members() {
    let dir = tempfile::tempdir().unwrap();
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes, pathlib, sys, h5py
from h5py import h5t

root = pathlib.Path(sys.argv[1])
insert = ctypes.CDLL(h5t.__file__).H5Tenum_insert
insert.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_void_p]
insert.restype = ctypes.c_int
wide_be = h5t.STD_U64BE.copy()
wide_le = h5t.STD_U64LE.copy()
for base in (wide_be, wide_le):
    base.set_size(10)
    base.set_precision(80)

def save(name, base, entries):
    dtype = h5t.enum_create(base)
    for member, raw in entries:
        assert insert(dtype.id, member, ctypes.create_string_buffer(raw)) == 0
    (root / name).write_bytes(dtype.encode()[2:])

for case, base, values in [
    ("unsigned_le", h5t.STD_U16LE, ["0100", "0001", "ff00"]),
    ("signed_be", h5t.STD_I16BE, ["fffe", "0001", "8000"]),
    ("wide_be", wide_be, ["00010000000000001234", "00020000000000001234",
                          "00000000000000005678"]),
    ("wide_le", wide_le, ["34120000000000000200", "34120000000000000100",
                          "00120000000000000000"]),
]:
    members = list(zip((b"zeta", b"alpha_member", b"middle"), map(bytes.fromhex, values)))
    save(case + ".before", base, members)
    save(case + ".by_name", base, sorted(members, key=lambda member: member[0]))
    # libhdf5 H5T__sort_value compares the stored byte strings with memcmp.
    save(case + ".by_value", base, sorted(members, key=lambda member: member[1]))
"#,
        ])
        .arg(dir.path())
        .output()
        .expect("run h5py enum fixture generator");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    for (name, value_order) in [
        ("unsigned_le", [1, 0, 2]),
        ("signed_be", [1, 2, 0]),
        ("wide_be", [2, 0, 1]),
        ("wide_le", [2, 1, 0]),
    ] {
        let read_message = |suffix: &str| {
            let bytes = std::fs::read(dir.path().join(format!("{name}.{suffix}"))).unwrap();
            DatatypeMessage::decode(&bytes).unwrap()
        };
        let before = read_message("before");
        let mut actual_by_name = H5T_construct_datatype(before.clone());
        let mut actual_by_value = H5T_construct_datatype(before.clone());
        H5T_lock(&mut actual_by_name);
        H5T_lock(&mut actual_by_value);
        let mut name_order = [10, 11, 12];
        let mut value_map = [10, 11, 12];
        H5T__sort_name(&mut actual_by_name, Some(&mut name_order)).unwrap();
        H5T__sort_value(&mut actual_by_value, Some(&mut value_map)).unwrap();
        assert_eq!(name_order, [11, 12, 10], "{name}");
        assert_eq!(value_map, value_order.map(|index| 10 + index), "{name}");

        for (actual, version) in [(&actual_by_name, "by_name"), (&actual_by_value, "by_value")] {
            let expected = read_message(version);
            assert!(actual.locked && actual.immutable);
            assert_eq!(actual.message.version, before.version);
            assert_eq!(actual.message.class_bits, before.class_bits);
            assert_eq!(actual.message.size, before.size);
            assert_eq!(actual.message.properties, expected.properties, "{name}");
            for member in before.enum_members_iter().unwrap() {
                let member = member.unwrap();
                assert_eq!(
                    actual.message.enum_valueof(member.name).unwrap(),
                    Some(member.value),
                    "{name}"
                );
            }
        }
    }
}
