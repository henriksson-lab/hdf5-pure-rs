use std::process::Command;

use hdf5_pure_rust::{DatasetAccess, File, VdsView};

#[test]
fn printf_source_directories_discover_real_blocks_and_keep_lookup_fallbacks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vds_printf_directories.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import os, sys, h5py, numpy as np
from pathlib import Path
from h5py import h5d, h5p, h5s, h5t

vds_path = Path(sys.argv[1])
base = vds_path.parent
def write_source(path, block):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["values"] = np.array([block * 2, block * 2 + 1], dtype="<i4")

for block in (0, 1, 7):
    write_source(base / f"tiles%/part-{block}/batch-{block}{block}/data.h5", block)
    write_source(base / f"prefix/units/part-{block}/data-{block}.h5", block)
    if block != 1:
        write_source(base / f"absolute/part-{block}/source-{block}.h5", block)
write_source(base / "source-1.h5", 1)

# Directory names alone must not extend the view. Later substitutions use
# the same block number as the first one.
write_source(base / "tiles%/part-2/batch-23/data.h5", 2)
write_source(base / "tiles%/part-008/batch-88/data.h5", 8)
write_source(base / "tiles%/part-9/batch-99/unrelated.h5", 9)

with h5py.File(vds_path, "w", libver=("v110", "v110")) as f:
    for name, pattern in [
        ("relative", "tiles%%/part-%b/batch-%b%b/data.h5"),
        ("absolute", base / "absolute/part-%b/source-%b.h5"),
        ("prefixed", "units/part-%b/data-%b.h5"),
    ]:
        virtual = h5s.create_simple((0,), (h5s.UNLIMITED,))
        virtual.select_hyperslab((0,), (h5s.UNLIMITED,), stride=(2,), block=(2,))
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-9, dtype="<i4"))
        dcpl.set_virtual(virtual, os.fsencode(pattern), b"/values", h5s.create_simple((2,)))
        h5d.create(f.id, name.encode(), h5t.STD_I32LE, h5s.create_simple((0,), (h5s.UNLIMITED,)),
                   dcpl=dcpl)

for name in ("relative", "absolute", "prefixed"):
    for view, expected in [
        (h5d.VDS_LAST_AVAILABLE, [0, 1, 2, 3] + [-9] * 10 + [14, 15]),
        (h5d.VDS_FIRST_MISSING, [0, 1, 2, 3]),
    ]:
        with h5py.File(vds_path, "r") as f:
            access = h5p.create(h5p.DATASET_ACCESS)
            access.set_virtual_printf_gap(5)
            access.set_virtual_view(view)
            if name == "prefixed":
                access.set_virtual_prefix(b'${ORIGIN}/prefix')
            dataset = h5py.Dataset(h5d.open(f.id, name.encode(), dapl=access))
            np.testing.assert_array_equal(dataset[:], expected, err_msg=name)
"#,
        )
        .arg(&path)
        .env_remove("HDF5_VDS_PREFIX")
        .output()
        .expect("run h5py fixture generator");
    assert!(
        output.status.success(),
        "could not produce reference VDS data: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    let mut expected = vec![-9; 16];
    expected[..4].copy_from_slice(&[0, 1, 2, 3]);
    expected[14..].copy_from_slice(&[14, 15]);
    for name in ["relative", "absolute", "prefixed"] {
        let dataset = file.dataset(name).unwrap();
        // As in the h5py reference above (H5Pset_virtual_printf_gap(5)).
        let mut access = DatasetAccess::new().with_virtual_printf_gap(5);
        if name == "prefixed" {
            access.set_virtual_prefix(Some("${ORIGIN}/prefix"));
        }
        assert_eq!(dataset.shape_with_access(&access).unwrap(), [16], "{name}");
        assert_eq!(
            dataset.read_with_access::<i32>(&access).unwrap(),
            expected,
            "{name}"
        );
        access.set_virtual_view(VdsView::FirstMissing);
        assert_eq!(dataset.shape_with_access(&access).unwrap(), [4], "{name}");
        assert_eq!(
            dataset.read_with_access::<i32>(&access).unwrap(),
            [0, 1, 2, 3],
            "{name}"
        );
    }
}
