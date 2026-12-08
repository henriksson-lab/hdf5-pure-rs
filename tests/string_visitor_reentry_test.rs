use hdf5_pure_rust::{Error, File, H5Value};
use std::process::Command;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

#[test]
fn variable_length_visitors_allow_reads_from_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("string_visitor_reentry.h5");
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", libver="latest") as f:
    text = h5py.string_dtype("utf-8")
    f.create_dataset("strings", data=["hello", "", "世界"], dtype=text)
    f.create_dataset("unallocated", shape=(1,), dtype=text)
    f.attrs.create("labels", ["red", "blue"], dtype=text)
    fields = np.empty(2, dtype=[("label", text)])
    fields["label"] = ["left", "right"]
    f.create_dataset("compound", data=fields)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py string visitor fixture failed: {stderr}");
    }

    let (completed, wait) = channel();
    let worker = std::thread::spawn(move || {
        let file = File::open(path).unwrap();
        let dataset = file.dataset("strings").unwrap();
        let attr = file.attr("labels").unwrap();

        let mut visited = Vec::new();
        dataset
            .visit_strings(|value| {
                assert_eq!(attr.read_strings()?, ["red", "blue"]);
                visited.push(value.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(visited, ["hello", "", "世界"]);

        visited.clear();
        attr.visit_strings(|value| {
            assert_eq!(dataset.shape()?, [3]);
            assert_eq!(dataset.read_string()?, "hello");
            visited.push(value.to_owned());
            Ok(())
        })
        .unwrap();
        assert_eq!(visited, ["red", "blue"]);

        file.dataset("unallocated")
            .unwrap()
            .visit_strings(|value| {
                assert_eq!(value, "");
                assert_eq!(dataset.shape()?, [3]);
                Ok(())
            })
            .unwrap();
        let mut values = Vec::new();
        file.dataset("compound")
            .unwrap()
            .visit_field_values("label", |value| {
                assert_eq!(dataset.read_string()?, "hello");
                values.push(value);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            values,
            [
                H5Value::String("left".into()),
                H5Value::String("right".into()),
            ]
        );

        let mut calls = 0;
        let err = dataset
            .visit_strings(|_| {
                calls += 1;
                Err(Error::Other("stop visiting".into()))
            })
            .unwrap_err();
        assert!(matches!(err, Error::Other(message) if message == "stop visiting"));
        assert_eq!(calls, 1);
        assert_eq!(dataset.read_string().unwrap(), "hello");
        completed.send(()).unwrap();
    });

    match wait.recv_timeout(Duration::from_secs(10)) {
        Ok(()) | Err(RecvTimeoutError::Disconnected) => worker.join().unwrap(),
        Err(RecvTimeoutError::Timeout) => panic!("same-file visitor reads did not finish"),
    }
}
