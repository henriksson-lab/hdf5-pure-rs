use hdf5_pure_rust::format::messages::datatype::DatatypeMessage;
use std::process::Command;

#[test]
fn enum_insert_matches_hdf5_member_bytes_and_duplicate_checks() {
    let dir = tempfile::tempdir().unwrap();
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"import ctypes
import pathlib
import sys
import h5py

root = pathlib.Path(sys.argv[1])
insert = ctypes.CDLL(h5py.h5t.__file__).H5Tenum_insert
insert.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_void_p]
insert.restype = ctypes.c_int
wide_be = h5py.h5t.STD_U64BE.copy()
wide_le = h5py.h5t.STD_U64LE.copy()
for base in (wide_be, wide_le):
    base.set_size(10)
    base.set_precision(80)

cases = [
    ("unsigned_be", h5py.h5t.STD_U16BE, "1234", "5678"),
    ("unsigned_le", h5py.h5t.STD_U16LE, "3412", "7856"),
    ("signed_be", h5py.h5t.STD_I16BE, "fffe", "8000"),
    ("wide_be", wide_be, "00010000000000001234", "00000000000000001234"),
    ("wide_le", wide_le, "34120000000000000100", "34120000000000000000"),
]
for name, base, first, second in cases:
    first_buf = ctypes.create_string_buffer(bytes.fromhex(first))
    second_buf = ctypes.create_string_buffer(bytes.fromhex(second))
    dtype = h5py.h5t.enum_create(base)
    assert insert(dtype.id, b"first", first_buf) == 0
    (root / f"{name}.seed").write_bytes(dtype.encode()[2:])
    assert insert(dtype.id, b"second", second_buf) == 0
    assert insert(dtype.id, b"duplicate", second_buf) < 0
    assert insert(dtype.id, b"first", second_buf) < 0
    assert dtype.get_nmembers() == 2
    (root / f"{name}.expected").write_bytes(dtype.encode()[2:])
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !generated.status.success() {
        let stderr = String::from_utf8_lossy(&generated.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py enum fixture generation failed: {stderr}");
    }

    for (name, first, second) in [
        ("unsigned_be", 0x1234, 0x5678),
        ("unsigned_le", 0x1234, 0x5678),
        ("signed_be", 0xfffe, 0x8000),
        ("wide_be", 0x1234, 0x1234),
        ("wide_le", 0x1234, 0x1234),
    ] {
        let read_message = |suffix: &str| {
            let bytes = std::fs::read(dir.path().join(format!("{name}.{suffix}"))).unwrap();
            DatatypeMessage::decode(&bytes).unwrap()
        };
        let mut actual = read_message("seed");
        let expected = read_message("expected");
        assert_eq!(actual.enum_valueof("first").unwrap(), Some(first));
        actual.enum_insert("second", second).unwrap();
        assert_eq!(actual.enum_valueof("second").unwrap(), Some(second));
        assert_eq!(actual.properties, expected.properties, "{name}");
        assert_eq!(actual.class_bits, expected.class_bits, "{name}");

        assert!(actual.enum_insert("duplicate", second).is_err());
        assert!(actual.enum_insert("first", 1).is_err());
        if actual.size == 2 {
            assert!(actual.enum_insert("truncated", second + 0x1_0000).is_err());
            let mut fresh = DatatypeMessage::enum_create(actual.enum_base().unwrap()).unwrap();
            let first_input = if name == "signed_be" {
                (-2_i64) as u64
            } else {
                first
            };
            fresh.enum_insert("first", first_input).unwrap();
            fresh.enum_insert("second", second).unwrap();
            assert_eq!(fresh.properties, expected.properties, "{name}");
        }
        assert_eq!(actual.properties, expected.properties, "{name}");
        assert_eq!(actual.class_bits, expected.class_bits, "{name}");
    }
}
