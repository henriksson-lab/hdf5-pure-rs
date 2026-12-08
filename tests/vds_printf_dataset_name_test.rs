use std::process::Command;

use hdf5_pure_rust::{DatasetAccess, File, VdsView};

#[test]
fn printf_dataset_name_discovers_sparse_blocks_in_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vds_printf_datasets.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    for block in (0, 1, 7):
        source = f.create_dataset(f"source_{block}", data=np.array([2 * block, 2 * block + 1], dtype="<i4"))
        f.require_group(f"tiles%/batch-{block}{block}")[f"tile-{block}"] = source

    f.require_group("tiles%/batch-22")["unrelated"] = np.array([4, 5], dtype="<i4")
    f.require_group("tiles%/batch-008008")["tile-8"] = np.array([16, 17], dtype="<i4")
    f.require_group("tiles%/batch-78")["tile-7"] = np.array([88, 89], dtype="<i4")

    virtual = h5s.create_simple((0,), (h5s.UNLIMITED,))
    virtual.select_hyperslab((0,), (h5s.UNLIMITED,), stride=(2,), block=(2,))
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(-9, dtype="<i4"))
    dcpl.set_virtual(virtual, b".", b"/tiles%%/batch-%b%b/tile-%b", h5s.create_simple((2,)))
    h5d.create(f.id, b"virtual", h5t.STD_I32LE, h5s.create_simple((0,), (h5s.UNLIMITED,)), dcpl=dcpl)

for view, expected in [
    (h5d.VDS_LAST_AVAILABLE, [0, 1, 2, 3] + [-9] * 10 + [14, 15]),
    (h5d.VDS_FIRST_MISSING, [0, 1, 2, 3]),
]:
    with h5py.File(sys.argv[1], "r") as f:
        dapl = h5p.create(h5p.DATASET_ACCESS)
        dapl.set_virtual_view(view)
        dapl.set_virtual_printf_gap(5)
        dataset = h5py.Dataset(h5d.open(f.id, b"virtual", dapl=dapl))
        np.testing.assert_array_equal(dataset[:], expected)
"#,
        )
        .arg(&path)
        .env_remove("HDF5_VDS_PREFIX")
        .output()
        .expect("run h5py VDS fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference VDS data: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("virtual").unwrap();
    let mut expected = vec![-9; 16];
    expected[..4].copy_from_slice(&[0, 1, 2, 3]);
    expected[14..].copy_from_slice(&[14, 15]);
    assert_eq!(dataset.shape().unwrap(), [16]);
    assert_eq!(dataset.read::<i32>().unwrap(), expected);

    let first_missing = DatasetAccess::new().with_virtual_view(VdsView::FirstMissing);
    let mut shape = Vec::new();
    dataset
        .shape_with_access_into(&first_missing, &mut shape)
        .unwrap();
    assert_eq!(shape, [4]);
    let mut values = [0; 4];
    dataset
        .read_into_with_access(&first_missing, &mut values)
        .unwrap();
    assert_eq!(values, [0, 1, 2, 3]);
}

#[test]
fn printf_source_file_discovery_uses_cwd_and_absolute_basename_fallback() {
    let cwd = std::env::current_dir().unwrap();
    let cwd_sources = tempfile::tempdir_in(&cwd).unwrap();
    let cwd_relative = cwd_sources.path().strip_prefix(&cwd).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vds_printf_fallback.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import os, sys, h5py, numpy as np
from pathlib import Path
from h5py import h5d, h5p, h5s, h5t

vds_path, cwd_sources = map(Path, sys.argv[1:])
for root, stem, first in [(cwd_sources, "cwd-source", 10), (vds_path.parent, "fallback-source", 20)]:
    for block in (0, 1):
        with h5py.File(root / f"{stem}-{block}.h5", "w") as f:
            f["value"] = np.array([first + 2 * block, first + 2 * block + 1], dtype="<i4")

with h5py.File(vds_path, "w", libver=("v110", "v110")) as f:
    for name, pattern in [
        ("cwd_only", cwd_sources / "cwd-source-%b.h5"),
        ("absolute_fallback", vds_path.parent / "does-not-exist" / "fallback-source-%b.h5"),
    ]:
        virtual = h5s.create_simple((0,), (h5s.UNLIMITED,))
        virtual.select_hyperslab((0,), (h5s.UNLIMITED,), stride=(2,), block=(2,))
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_virtual(virtual, os.fsencode(pattern), b"/value", h5s.create_simple((2,)))
        h5d.create(f.id, name.encode(), h5t.STD_I32LE, h5s.create_simple((0,), (h5s.UNLIMITED,)),
                   dcpl=dcpl)

with h5py.File(vds_path, "r") as f:
    np.testing.assert_array_equal(f["cwd_only"][:], [10, 11, 12, 13])
    np.testing.assert_array_equal(f["absolute_fallback"][:], [20, 21, 22, 23])
"#,
        )
        .arg(&path)
        .arg(cwd_relative)
        .current_dir(&cwd)
        .env_remove("HDF5_VDS_PREFIX")
        .output()
        .expect("run h5py VDS fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference VDS data: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    for (name, expected) in [
        ("cwd_only", [10, 11, 12, 13]),
        ("absolute_fallback", [20, 21, 22, 23]),
    ] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.shape().unwrap(), [4], "{name}");
        assert_eq!(dataset.read::<i32>().unwrap(), expected, "{name}");
    }
}
