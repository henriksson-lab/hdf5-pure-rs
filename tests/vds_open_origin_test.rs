use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_pure_rust::{DatasetAccess, File};

const ROOT: &str = "HDF5_RUST_VDS_OPEN_ORIGIN_ROOT";
const MODE: &str = "HDF5_RUST_VDS_OPEN_ORIGIN_MODE";
const PREFIX: &str = "HDF5_VDS_PREFIX";
const CONTAINER: &str = "entry/vds.h5";

#[test]
fn vds_open_origin_child() {
    let Some(root) = std::env::var_os(ROOT).map(PathBuf::from) else {
        return;
    };
    let file = File::open(CONTAINER).unwrap();
    std::env::set_current_dir(root.join("decoy")).unwrap();
    assert_eq!(file.path().as_deref(), Some(Path::new(CONTAINER)));

    let mode = std::env::var(MODE).unwrap();
    let first = match mode.as_str() {
        "default" | "property" => 11i32,
        "origin" => 41,
        "relative_prefix" => 94,
        other => panic!("unexpected prefix mode {other}"),
    };
    for (name, value, count) in [
        ("relative", first, 2),
        ("same_file", 22, 2),
        ("printf", first, 4),
    ] {
        let dataset = file.dataset(name).unwrap();
        let expected: Vec<_> = (value..value + count).collect();
        assert_eq!(dataset.shape().unwrap(), [count as u64], "{name}");
        assert_eq!(dataset.read::<i32>().unwrap(), expected, "{name}");
        let mut raw = vec![0x7d; expected.len() * 4];
        dataset.read_raw_into(&mut raw).unwrap();
        assert_eq!(
            raw,
            expected
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
            "{name}"
        );
        assert_eq!(
            dataset.read_slice::<i32, _>(1..2).unwrap(),
            [value + 1],
            "{name}"
        );
    }
    if mode == "property" {
        let access = DatasetAccess::new().with_virtual_prefix("${ORIGIN}/pref");
        assert_eq!(
            file.dataset("relative")
                .unwrap()
                .read_with_access::<i32>(&access)
                .unwrap(),
            [41, 42]
        );
        assert_eq!(
            file.dataset("printf")
                .unwrap()
                .read_with_access::<i32>(&access)
                .unwrap(),
            [41, 42, 43, 44]
        );
    }
}

#[test]
fn relative_virtual_sources_use_the_open_file_origin() {
    let root = tempfile::tempdir().unwrap();
    let setup = Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

import h5py

root = Path(sys.argv[1])
bounds = ('v110', 'v110')
s, d, t = h5py.h5s, h5py.h5d, h5py.h5t
u = s.UNLIMITED
for tree, direct, prefixed, local in [('opened', 11, 41, 22), ('decoy', 91, 94, 92)]:
    directory = root / tree / 'entry'
    (directory / 'pref').mkdir(parents=True)
    for origin, value in [(directory, direct), (directory / 'pref', prefixed)]:
        for name, first in [('src.h5', value), ('block-0.h5', value), ('block-1.h5', value + 2)]:
            with h5py.File(origin / name, 'w', libver=bounds) as f:
                f.create_dataset('data', data=[first, first + 1], dtype='<i4')
    with h5py.File(directory / 'vds.h5', 'w', libver=bounds) as f:
        f.create_dataset('local', data=[local, local + 1], dtype='<i4')
        if tree != 'opened':
            continue
        data_space = s.create_simple((2,))
        for name, filename, data in [(b'relative', b'src.h5', b'/data'),
                                     (b'same_file', b'.', b'/local')]:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_virtual(data_space, filename, data, data_space)
            d.create(f.id, name, t.STD_I32LE, data_space, dcpl=dcpl)
        unlimited = s.create_simple((0,), (u,))
        selection = unlimited.copy()
        selection.select_hyperslab(start=(0,), stride=(2,), count=(u,), block=(2,))
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_virtual(selection, b'block-%b.h5', b'/data', data_space)
        d.create(f.id, b'printf', t.STD_I32LE, unlimited, dcpl=dcpl)
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !setup.status.success() {
        let stderr = String::from_utf8_lossy(&setup.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("native VDS origin fixture failed: {stderr}");
    }

    for (mode, prefix) in [
        ("default", None),
        ("origin", Some("${ORIGIN}/pref")),
        ("relative_prefix", Some("entry/pref")),
        ("property", None),
    ] {
        let mut native = Command::new("python3");
        native
            .args([
                "-c",
                r#"import os
import sys
from pathlib import Path

import h5py

root, mode = Path(sys.argv[1]), sys.argv[2]
first = {'default': 11, 'origin': 41, 'relative_prefix': 94, 'property': 11}[mode]
with h5py.File('entry/vds.h5', 'r') as f:
    os.chdir(root / 'decoy')
    for name, value, count in [('relative', first, 2), ('same_file', 22, 2), ('printf', first, 4)]:
        dataset = f[name]
        assert dataset.shape == (count,), (name, dataset.shape)
        assert dataset[:].tolist() == list(range(value, value + count)), (name, dataset[:].tolist())
    if mode == 'property':
        access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        access.set_virtual_prefix(b'${ORIGIN}/pref')
        for name, count in [('relative', 2), ('printf', 4)]:
            dataset = h5py.Dataset(h5py.h5d.open(f.id, name.encode(), access))
            assert dataset[:].tolist() == list(range(41, 41 + count))
"#,
            ])
            .arg(root.path())
            .arg(mode);
        let mut rust = Command::new(std::env::current_exe().unwrap());
        rust.args(["--exact", "vds_open_origin_child"])
            .env(ROOT, root.path())
            .env(MODE, mode);
        for command in [&mut native, &mut rust] {
            command.current_dir(root.path().join("opened"));
            if let Some(prefix) = prefix {
                command.env(PREFIX, prefix);
            } else {
                command.env_remove(PREFIX);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{mode}\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
