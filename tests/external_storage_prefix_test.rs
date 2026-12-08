use std::io;
use std::process::{Command, Output};

use hdf5_pure_rust::{DatasetAccess, File};

const TEST_EXPECTED: &str = "HDF5_RUST_EXTERNAL_PREFIX_TEST_EXPECTED";
const TEST_PROPERTY: &str = "HDF5_RUST_EXTERNAL_PREFIX_TEST_PROPERTY";
const EXTERNAL_PREFIX: &str = "HDF5_EXTFILE_PREFIX";
const CONTAINER: &str = "../container/file.h5";

fn assert_process_ok(output: io::Result<Output>) {
    let output = output.unwrap();
    assert!(
        output.status.success(),
        "external storage check failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn set_optional_env(command: &mut Command, name: &str, value: Option<&str>) {
    if let Some(value) = value {
        command.env(name, value);
    } else {
        command.env_remove(name);
    }
}

#[test]
fn external_prefix_child_process() {
    let Ok(expected) = std::env::var(TEST_EXPECTED) else {
        return;
    };
    let expected = expected.parse::<i32>().unwrap();
    let file = File::open(CONTAINER).unwrap();
    let mut access = DatasetAccess::new();
    access.set_efile_prefix(std::env::var_os(TEST_PROPERTY));
    for (name, value) in [("relative", expected), ("absolute", 35)] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read_with_access::<i32>(&access).unwrap(), [value]);
    }
}

#[test]
fn external_raw_file_prefix_precedence_and_origin_match_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let setup = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import struct
from pathlib import Path
import h5py

root = Path.cwd()
for directory, value in [('container', 11), ('container/env', 23),
                         ('container/property', 19), ('cwd', 13)]:
    directory = root / directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'value.bin').write_bytes(struct.pack('<i', value))
absolute = root / 'container' / 'absolute.bin'
absolute.write_bytes(struct.pack('<i', 35))
with h5py.File(root / 'container' / 'file.h5', 'w') as f:
    for name, filename in [('relative', 'value.bin'), ('absolute', str(absolute))]:
        f.create_dataset(name, (1,), dtype='<i4', external=[(filename, 0, 4)])
"#,
        )
        .current_dir(dir.path())
        .env_remove(EXTERNAL_PREFIX)
        .output();
    if matches!(&setup, Err(err) if err.kind() == io::ErrorKind::NotFound) {
        return;
    }
    assert_process_ok(setup);

    for (env_prefix, property, expected_c, expected_rust) in [
        (Some("${ORIGIN}/env"), Some("${ORIGIN}/property"), 23, 23),
        (None, Some("${ORIGIN}property"), 19, 19),
        (Some("."), Some("${ORIGIN}/property"), 13, 13),
        (Some(""), Some("${ORIGIN}/property"), 19, 19),
        // The existing Rust default resolves beside the HDF5 file.
        (None, None, 13, 11),
    ] {
        let cwd = dir.path().join("cwd");
        let mut reference = Command::new("python3");
        reference
            .arg("-c")
            .arg(
                r#"
import os
import sys
import h5py

with h5py.File(sys.argv[1]) as f:
    for name, expected in [('relative', int(sys.argv[2])), ('absolute', 35)]:
        access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        if 'HDF5_RUST_EXTERNAL_PREFIX_TEST_PROPERTY' in os.environ:
            access.set_efile_prefix(os.fsencode(os.environ['HDF5_RUST_EXTERNAL_PREFIX_TEST_PROPERTY']))
        dataset = h5py.Dataset(h5py.h5d.open(f.id, name.encode(), dapl=access))
        assert dataset[:].tolist() == [expected], name
"#,
            )
            .arg(CONTAINER)
            .arg(expected_c.to_string())
            .current_dir(&cwd);
        set_optional_env(&mut reference, EXTERNAL_PREFIX, env_prefix);
        set_optional_env(&mut reference, TEST_PROPERTY, property);
        assert_process_ok(reference.output());

        let mut rust = Command::new(std::env::current_exe().unwrap());
        rust.args(["--exact", "external_prefix_child_process", "--nocapture"])
            .current_dir(&cwd)
            .env(TEST_EXPECTED, expected_rust.to_string());
        set_optional_env(&mut rust, EXTERNAL_PREFIX, env_prefix);
        set_optional_env(&mut rust, TEST_PROPERTY, property);
        assert_process_ok(rust.output());
    }
}
