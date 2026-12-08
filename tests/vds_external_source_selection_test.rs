use std::path::Path;
use std::process::{Command, Output};

use hdf5_pure_rust::{DatasetAccess, File, HyperslabDim, Selection, SliceInfo};

const ROOT: &str = "HDF5_RUST_VDS_EXTERNAL_SOURCE_ROOT";
const BASE: &str = "HDF5_RUST_VDS_EXTERNAL_SOURCE_BASE";
const PROPERTY: &str = "HDF5_RUST_VDS_EXTERNAL_SOURCE_PROPERTY";
const PREFIX: &str = "HDF5_EXTFILE_PREFIX";

fn assert_ok(output: Output) {
    assert!(
        output.status.success(),
        "status: {}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn optional_env(command: &mut Command, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        command.env(key, value);
    } else {
        command.env_remove(key);
    }
}

#[test]
fn vds_external_source_child() {
    let Some(root) = std::env::var_os(ROOT) else {
        return;
    };
    let expected = std::env::var(BASE).unwrap().parse::<i64>().unwrap();
    let file = File::open(Path::new(&root).join("target/vds.h5")).unwrap();
    let mut access = DatasetAccess::new();
    access.set_efile_prefix(std::env::var_os(PROPERTY));
    let data = file.dataset("selected").unwrap();
    assert_eq!(
        data.read_with_access::<i64>(&access).unwrap(),
        [expected, expected + 1]
    );
    let mut out = [0i16; 2];
    data.read_into_with_access(&access, &mut out).unwrap();
    assert_eq!(out.map(i64::from), [expected, expected + 1]);
    assert_eq!(
        file.dataset("strided")
            .unwrap()
            .read_with_access::<i64>(&access)
            .unwrap(),
        [expected, expected + 2]
    );

    let mut untouched = [91i64; 4];
    let err = file
        .dataset("requires_missing")
        .unwrap()
        .read_into_with_access(&access, &mut untouched)
        .unwrap_err();
    assert!(
        matches!(err, hdf5_pure_rust::Error::Io(err) if err.kind() == std::io::ErrorKind::NotFound)
    );
    assert_eq!(untouched, [91; 4]);

    // The selection APIs use default access properties.
    let standard = if std::env::var_os(PREFIX).is_some() {
        expected
    } else {
        7
    };
    let split = file.dataset("split").unwrap();
    assert_eq!(
        split.read_slice::<i64, _>(0..4).unwrap(),
        [standard, standard + 1, -99, -99]
    );
    let points = Selection::Points(vec![vec![3], vec![1], vec![1], vec![0]]);
    let mut selected = [0i16; 4];
    split.read_slice_into(points, &mut selected).unwrap();
    assert_eq!(
        selected.map(i64::from),
        [-99, standard + 1, standard + 1, standard]
    );
    let strided = Selection::Slice(vec![SliceInfo::with_step(0, 4, 2)]);
    assert_eq!(
        split.read_slice::<i64, _>(strided).unwrap(),
        [standard, -99]
    );
    let blocks = Selection::Hyperslab(vec![HyperslabDim::new(0, 2, 2, 1)]);
    assert_eq!(split.read_slice::<i64, _>(blocks).unwrap(), [standard, -99]);

    let data = file.dataset("requires_missing").unwrap();
    assert_eq!(
        data.read_slice::<i64, _>(0..3).unwrap(),
        [standard, standard + 1, standard + 2]
    );
    assert!(data.read_slice_into(1..4, &mut untouched[..3]).is_err());
    assert_eq!(untouched, [91; 4]);
}

#[test]
fn vds_source_selection_skips_unmapped_external_members() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let target = root.path().join("target/vds.h5");
    assert_ok(
        Command::new("python3")
            .args([
                "-c",
                r#"
import struct, sys, pathlib, h5py

root = pathlib.Path(sys.argv[1])
source, target = root / "source", root / "target"
target.mkdir()
for folder, start in [(source, 7), (source / "property", 17), (source / "environment", 27)]:
    folder.mkdir(exist_ok=True)
    (folder / "head.bin").write_bytes(b"pad!" + struct.pack(">iii", start, start + 1, start + 2))
with h5py.File(source / "source.h5", "w", libver=("v110", "v110")) as f:
    f.create_dataset("data", (6,), dtype=">i4",
                     external=[("head.bin", 4, 12), ("unavailable.bin", 0, 12)])
with h5py.File(source / "second.h5", "w", libver=("v110", "v110")) as f:
    f.create_dataset("data", (2,), dtype=">i4",
                     external=[("unavailable.bin", 0, 8)])
src = h5py.VirtualSource(source / "source.h5", "data", shape=(6,))
with h5py.File(target / "vds.h5", "w", libver=("v110", "v110")) as f:
    for name, count, selection in [
        ("selected", 2, slice(0, 2)),
        ("strided", 2, slice(0, 3, 2)),
        ("requires_missing", 4, slice(0, 4)),
    ]:
        layout = h5py.VirtualLayout(shape=(count,), dtype="<i8")
        layout[:] = src[selection]
        f.create_virtual_dataset(name, layout)
    split = h5py.VirtualLayout(shape=(6,), dtype="<i8")
    split[:2] = src[:2]
    split[4:] = h5py.VirtualSource(source / "second.h5", "data", shape=(2,))
    f.create_virtual_dataset("split", split, fillvalue=-99)
"#,
            ])
            .arg(root.path())
            .env_remove(PREFIX)
            .output()
            .expect("generate h5py VDS fixture"),
    );

    for (env_prefix, property, expected_c, expected_rust) in [
        (None, None, 7, 7),
        (None, Some("${ORIGIN}/property"), 7, 17),
        (
            Some("${ORIGIN}/environment"),
            Some("${ORIGIN}/property"),
            27,
            27,
        ),
    ] {
        let mut reference = Command::new("python3");
        reference
            .args([
                "-c",
                r#"
import os, sys, h5py

expected = int(sys.argv[2])
with h5py.File(sys.argv[1]) as f:
    access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
    if sys.argv[3]:
        access.set_efile_prefix(os.fsencode(sys.argv[3]))
    def dataset(name):
        return h5py.Dataset(h5py.h5d.open(f.id, name, dapl=access))
    assert dataset(b"selected")[:].tolist() == [expected, expected + 1]
    assert dataset(b"strided")[:].tolist() == [expected, expected + 2]
    assert dataset(b"requires_missing")[:3].tolist() == [expected, expected + 1, expected + 2]
    split = dataset(b"split")
    assert split[:4].tolist() == [expected, expected + 1, -99, -99]
    assert split[:4:2].tolist() == [expected, -99]
    try:
        dataset(b"requires_missing")[:]
    except OSError:
        pass
    else:
        raise AssertionError("an absent mapped raw member must report failure")
"#,
            ])
            .arg(&target)
            .arg(expected_c.to_string())
            .arg(property.unwrap_or(""))
            .current_dir(&source);
        optional_env(&mut reference, PREFIX, env_prefix);
        assert_ok(reference.output().expect("run h5py VDS reference"));

        // The existing Rust access property is passed to the source dataset.
        // Native HDF5 uses its VDS source defaults when only the outer DAPL
        // has an external prefix.
        let mut rust = Command::new(std::env::current_exe().unwrap());
        rust.args(["--exact", "vds_external_source_child", "--nocapture"])
            .env(ROOT, root.path())
            .env(BASE, expected_rust.to_string());
        optional_env(&mut rust, PROPERTY, property);
        optional_env(&mut rust, PREFIX, env_prefix);
        assert_ok(rust.output().expect("run Rust VDS prefix reference"));
    }
}
