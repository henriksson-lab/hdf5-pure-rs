#![cfg(feature = "derive")]

use hdf5_pure_rust::hl::types::PrimitiveType;
use hdf5_pure_rust::{Dataset, DeriveH5Type, Error, File, H5Type, Selection};

#[derive(Clone, Copy, Debug, PartialEq, Eq, DeriveH5Type)]
#[repr(u8)]
enum Flag {
    Off = 0,
    On = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
struct CheckedBool(bool);

unsafe impl H5Type for CheckedBool {
    fn type_size() -> usize {
        std::mem::size_of::<Self>()
    }

    fn primitive_type() -> Option<PrimitiveType> {
        Some(PrimitiveType::Integer {
            signed: false,
            size: 1,
        })
    }

    fn requires_validation() -> bool {
        true
    }

    fn validate_bytes(bytes: &[u8]) -> hdf5_pure_rust::Result<()> {
        if matches!(bytes, [0] | [1]) {
            Ok(())
        } else {
            Err(Error::InvalidFormat("invalid boolean value".into()))
        }
    }
}

fn check_reads<T: H5Type + Eq + std::fmt::Debug>(dataset: &Dataset, off: T, on: T) {
    let columns = (.., 0..1);
    assert_eq!(
        dataset.read_slice::<T, _>(columns.clone()).unwrap(),
        [off, on]
    );
    let mut buffer = [on; 2];
    dataset.read_slice_into(columns, &mut buffer).unwrap();
    assert_eq!(buffer, [off, on]);
    buffer = [on; 2];
    assert!(dataset.read_slice_into((0..1, ..), &mut buffer).is_err());
    assert_eq!(buffer, [on; 2]);
    let points = Selection::Points(vec![vec![1, 0], vec![0, 0], vec![1, 0]]);
    assert_eq!(dataset.read_slice::<T, _>(points).unwrap(), [on, off, on]);
    let mut whole = [on; 4];
    assert!(dataset.read_into(&mut whole).is_err());
    assert_eq!(whole, [on; 4]);
}

#[test]
fn chunk_slice_validates_only_selected_values() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("validation.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys

import h5py
import numpy as np

path = sys.argv[1]
enum = h5py.enum_dtype({"Off": 0, "On": 1, "Other": 3}, basetype="u1")
with h5py.File(path, "w", libver=("v110", "v110")) as f:
    for name, options in [
        ("contiguous", {}), ("chunked", {"chunks": (1, 2)}),
        ("filtered", {"chunks": (1, 2), "compression": "gzip"}),
    ]:
        group = f.create_group(name)
        for field, datatype in [("integer", "u1"), ("enum", enum)]:
            data = np.array([[0, 3], [1, 1]], dtype=datatype)
            group.create_dataset(field, data=data, dtype=datatype, **options)
with h5py.File(path, "r") as f:
    for group in f.values():
        for dataset in group.values():
            assert dataset[:].tolist() == [[0, 3], [1, 1]]
            assert dataset[:, :1].tolist() == [[0], [1]]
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
        panic!("native validated-selection fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    for group in ["contiguous", "chunked", "filtered"] {
        for field in ["integer", "enum"] {
            let dataset = file.dataset(&format!("{group}/{field}")).unwrap();
            let check = || {
                check_reads(&dataset, Flag::Off, Flag::On);
                check_reads(&dataset, CheckedBool(false), CheckedBool(true));
            };
            if group == "contiguous" {
                check();
            } else {
                let mut chunks = 0;
                dataset
                    .visit_chunk_infos(|_, _, _, _| {
                        chunks += 1;
                        check();
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(chunks, 2, "{group}/{field}");
            }
        }
    }
}
