use std::process::Command;

use hdf5_pure_rust::format::messages::fill_value::FILL_TIME_NEVER;
use hdf5_pure_rust::{MutableFile, WritableFile};

#[test]
fn vlen_fill_survives_growth_into_written_edge_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_fill_chunk_padding.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("raw")
            .shape(&[2])
            .max_shape(&[8])
            .chunk(&[4])
            .vlen_utf8_fill_value("missing")
            .write_vlen_utf8_strings(&["", "猫"])
            .unwrap();
        file.new_dataset_builder("filtered")
            .shape(&[2, 3])
            .max_shape(&[3, 4])
            .chunk(&[3, 2])
            .deflate(3)
            .fill_properties(1, 0)
            .vlen_utf8_fill_value("待機")
            .write_vlen_utf8_strings(&["a", "b", "c", "d", "", "f"])
            .unwrap();
        file.close().unwrap();
    }

    let raw = ["", "猫", "missing", "missing"];
    let filtered = [
        "a", "b", "c", "待機", "d", "", "f", "待機", "待機", "待機", "待機", "待機",
    ];
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("raw", &[4]).unwrap();
        file.resize_dataset("filtered", &[3, 4]).unwrap();
        assert_eq!(file.dataset("raw").unwrap().read_strings().unwrap(), raw);
        assert_eq!(
            file.dataset("filtered").unwrap().read_strings().unwrap(),
            filtered
        );
    }

    let Ok(result) = Command::new("python3")
        .args([
            "-c",
            r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(77)

with h5py.File(sys.argv[1], 'r+') as f:
    assert f['raw'].asstr()[:].tolist() == ['', '猫', 'missing', 'missing']
    assert f['filtered'].asstr()[:].tolist() == [
        ['a', 'b', 'c', '待機'], ['d', '', 'f', '待機'], ['待機'] * 4,
    ]
    f['raw'][2] = 'replacement'
    f['filtered'][2, 0] = 'replacement'

with h5py.File(sys.argv[1]) as f:
    assert f['raw'].asstr()[:].tolist() == ['', '猫', 'replacement', 'missing']
    assert f['filtered'].asstr()[:].tolist()[2] == ['replacement', '待機', '待機', '待機']
"#,
        ])
        .arg(&path)
        .output()
    else {
        return;
    };
    if result.status.code() != Some(77) {
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn vlen_writer_does_not_materialize_disabled_or_raw_fills() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_unwritten_padding.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        // libhdf5 refuses fill time NEVER for variable-length data
        // (H5D__create): unwritten elements would hold garbage heap IDs.
        assert!(file
            .new_dataset_builder("never")
            .shape(&[2])
            .max_shape(&[8])
            .chunk(&[4])
            .fill_properties(1, FILL_TIME_NEVER)
            .vlen_utf8_fill_value("missing")
            .write_vlen_utf8_strings(&["a", "b"])
            .is_err());
        file.new_dataset_builder("raw_descriptor")
            .shape(&[2])
            .max_shape(&[8])
            .chunk(&[4])
            .fill_value(0u128)
            .write_vlen_utf8_strings(&["a", "b"])
            .unwrap();
        file.close().unwrap();
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    file.resize_dataset("raw_descriptor", &[4]).unwrap();
    assert_eq!(
        file.dataset("raw_descriptor")
            .unwrap()
            .read_strings()
            .unwrap(),
        ["a", "b", "", ""]
    );
}
