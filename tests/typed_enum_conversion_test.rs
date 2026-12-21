#![cfg(feature = "derive")]

use hdf5_pure_rust::{DeriveH5Type, File};

#[derive(Clone, Copy, Debug, PartialEq, Eq, DeriveH5Type)]
#[repr(u8)]
enum Color {
    Red = 1,
    Green = 2,
    Max = 255,
}

#[test]
fn typed_enum_reads_map_shared_names_at_different_storage_widths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("typed_enums.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import h5py, numpy as np, sys

destination = h5py.enum_dtype({"Red": 1, "Green": 2}, basetype="u1")
memory_type = h5py.h5t.py_create(destination, logical=True)
with h5py.File(sys.argv[1], "w") as f:
    for name, base, red, green in (
        ("same_width", "u1", 2, 1),
        ("big_endian", ">i2", 278, -38),
    ):
        source = h5py.enum_dtype({"Red": red, "Green": green}, basetype=base)
        values = np.array([red, green], dtype=source)
        d = f.create_dataset(name, data=values, dtype=source)
        d.attrs.create("codes", values, dtype=source)
        actual = np.zeros(2, dtype=destination)
        d.id.read(h5py.h5s.ALL, h5py.h5s.ALL, actual, mtype=memory_type)
        assert actual.tolist() == [1, 2]
        d.attrs.get_id("codes").read(actual, mtype=memory_type)
        assert actual.tolist() == [1, 2]

    source = h5py.enum_dtype({"Red": 2, "Green": 1, "Other": 3}, basetype="u1")
    f.create_dataset("partial", data=np.array([2, 1, 3], dtype=source), chunks=(3,))
    wide = h5py.enum_dtype({"Red": 278, "Green": -38, "Other": 300}, basetype=">i2")
    f.create_dataset("wide_partial", data=np.array([278, -38, 300], dtype=wide))
    signed = h5py.enum_dtype({"Red": 2, "Green": 1, "Other": -1}, basetype="i1")
    f.create_dataset("signed_partial", data=np.array([2, 1, -1], dtype=signed))
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
        return;
    }
    assert!(output.status.success(), "{stderr}");

    let file = File::open(path).unwrap();
    let expected = [Color::Red, Color::Green];
    for (name, numeric) in [("same_width", [2, 1]), ("big_endian", [278, -38])] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<Color>().unwrap(), expected);
        assert_eq!(dataset.read_slice::<Color, _>(0..2).unwrap(), expected);
        let attr = dataset.attr("codes").unwrap();
        assert_eq!(attr.read::<Color>().unwrap(), expected);
        assert_eq!(dataset.read::<i16>().unwrap(), numeric);
    }

    for name in ["partial", "wide_partial"] {
        let partial = file.dataset(name).unwrap();
        let mut selected = [Color::Green; 2];
        partial.read_slice_into(0..2, &mut selected).unwrap();
        assert_eq!(selected, expected);
        let mut unchanged = [Color::Green; 3];
        assert!(partial.read_into(&mut unchanged).is_err());
        assert_eq!(unchanged, [Color::Green; 3]);
    }
    // "Other" (-1) has no counterpart in Color; it must not be mapped to
    // Max just because Max shares its numeric code (libhdf5 refuses the
    // conversion).
    let signed = file.dataset("signed_partial").unwrap();
    assert!(signed.read::<Color>().is_err());
}
