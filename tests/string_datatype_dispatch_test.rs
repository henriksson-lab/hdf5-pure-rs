use hdf5_pure_rust::{Error, File, Result};
use std::process::Command;

fn assert_not_string<T>(result: Result<T>) {
    assert!(matches!(result, Err(Error::Unsupported(message)) if message.contains("not a string")));
}

#[test]
fn string_reads_require_the_actual_string_datatype() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("string_datatype_dispatch.h5");
    let produced = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", libver="latest") as f:
    numeric = np.array([int.from_bytes(b"ABCD", "little")], dtype="<u4")
    f.create_dataset("numeric", data=numeric)
    f.attrs["numeric"] = numeric
    for name, base, values in [
        ("numeric_sequence", np.dtype("<u2"), [65, 66]),
        ("fixed_string_sequence", np.dtype("S2"), [b"ab", b"cd"]),
    ]:
        dtype = h5py.vlen_dtype(base)
        objects = np.empty(1, dtype=dtype)
        objects[0] = np.asarray(values, dtype=base)
        f.create_dataset(name, data=objects, dtype=dtype)
        f.attrs.create(name, objects, dtype=dtype)

    for name, dtype, values in [
        ("fixed_string", np.dtype("S4"), [b"this", b"next"]),
        ("vlen_string", h5py.string_dtype("utf-8"), ["hello", "世界"]),
    ]:
        f.create_dataset(name, data=values, dtype=dtype)
        f.attrs.create(name, values, dtype=dtype)
        f.create_dataset(f"{name}_null", data=h5py.Empty(dtype))
        f.attrs[f"{name}_null"] = h5py.Empty(dtype)

with h5py.File(sys.argv[1], "r") as f:
    for name in ("numeric", "numeric_sequence", "fixed_string_sequence"):
        try:
            f[name].asstr()
        except TypeError:
            pass
        else:
            raise AssertionError(f"{name} unexpectedly exposed as a string")
    assert f["numeric_sequence"][0].tolist() == [65, 66]
    assert f["fixed_string_sequence"][0].tolist() == [b"ab", b"cd"]
    assert f["fixed_string"].asstr()[:].tolist() == ["this", "next"]
    assert f["vlen_string"].asstr()[:].tolist() == ["hello", "世界"]
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !produced.status.success() {
        let stderr = String::from_utf8_lossy(&produced.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py string dispatch fixture failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    for (name, raw_prefix) in [
        ("numeric", *b"ABCD"),
        ("numeric_sequence", 2_u32.to_le_bytes()),
        ("fixed_string_sequence", 2_u32.to_le_bytes()),
    ] {
        let dataset = file.dataset(name).unwrap();
        let mut scalar = String::from("unchanged");
        let mut strings = vec![String::from("unchanged")];
        assert_not_string(dataset.read_string());
        assert_not_string(dataset.read_strings());
        assert_not_string(dataset.read_string_into(&mut scalar));
        assert_not_string(dataset.read_strings_into(&mut strings));
        assert_not_string(dataset.visit_strings(|_| panic!("visited a non-string value")));
        assert_eq!(scalar, "unchanged");
        assert_eq!(strings, ["unchanged"]);
        assert!(dataset.read_raw().unwrap().starts_with(&raw_prefix));

        let attr = file.attr(name).unwrap();
        assert_not_string(attr.read_string_cow());
        assert_not_string(attr.read_strings());
        assert_not_string(attr.read_string_into(&mut scalar));
        assert_not_string(attr.visit_strings(|_| panic!("visited a non-string value")));
        assert_eq!(scalar, "unchanged");
        assert_not_string(attr.read_string());
        assert!(attr.raw_data().starts_with(&raw_prefix));
    }

    for (name, expected) in [
        ("fixed_string", ["this", "next"]),
        ("vlen_string", ["hello", "世界"]),
    ] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read_string().unwrap(), expected[0]);
        assert_eq!(dataset.read_strings().unwrap(), expected);
        let attr = file.attr(name).unwrap();
        assert_eq!(attr.read_string_cow().unwrap(), expected[0]);
        assert_eq!(attr.read_strings().unwrap(), expected);

        let null = format!("{name}_null");
        let dataset = file.dataset(&null).unwrap();
        let mut scalar = String::from("unchanged");
        let mut strings = vec![String::from("unchanged")];
        dataset.read_strings_into(&mut strings).unwrap();
        assert!(strings.is_empty());
        assert!(dataset.read_string_into(&mut scalar).is_err());
        assert_eq!(scalar, "unchanged");

        let attr = file.attr(&null).unwrap();
        assert!(attr.read_strings().unwrap().is_empty());
        assert_eq!(attr.read_string_cow().unwrap(), "");
    }
}
