use hdf5_pure_rust::{File, H5Value};

#[test]
fn recursive_compound_vlen_strings_and_string_sequences_match_libhdf5() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("compound-vlen-strings.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w") as f:
    text = np.dtype([("value", h5py.string_dtype("utf-8"))])
    f.create_dataset("text", data=np.array([("hello",), ("",), ("世界",)], dtype=text))

    tags = np.dtype([("value", h5py.vlen_dtype(np.dtype("S3")))])
    items = np.empty(3, dtype=tags)
    for i, words in enumerate(([b"abc", b"def"], [b"g"], [])):
        items["value"][i] = np.array(words, dtype="S3")
    f.create_dataset("tags", data=items)

with h5py.File(sys.argv[1], "r") as f:
    assert [item[0].decode("utf-8") for item in f["text"][:]] == ["hello", "", "世界"]
    assert [item[0].tolist() for item in f["tags"][:2]] == [[b"abc", b"def"], [b"g"]]
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py compound VLEN fixture failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    let text = file.dataset("text").unwrap();
    assert_eq!(
        text.read_field_values("value").unwrap(),
        [
            H5Value::String("hello".into()),
            H5Value::String(String::new()),
            H5Value::String("世界".into()),
        ],
    );
    let tags = file.dataset("tags").unwrap();
    let mut values = vec![H5Value::Empty];
    tags.read_field_values_into("value", &mut values).unwrap();
    assert_eq!(
        values,
        [
            H5Value::VarLen(vec![
                H5Value::String("abc".into()),
                H5Value::String("def".into()),
            ]),
            H5Value::VarLen(vec![H5Value::String("g".into())]),
            H5Value::VarLen(Vec::new()),
        ],
    );
}
