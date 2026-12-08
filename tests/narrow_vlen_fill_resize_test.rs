use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{Error, File, MutableFile};
use std::collections::BTreeSet;
use std::process::Command;

#[test]
fn narrow_vlen_resize_clones_independent_heap_values() {
    let dir = tempfile::tempdir().unwrap();
    let produced = Command::new("python3")
        .args([
            "-c",
            r#"import os
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
cases = [("two", 2, 2, 4, "fallback"), ("four", 4, 4, 4, "fallback"),
         ("split", 8, 2, 24, "s" * 5200), ("near_limit", 8, 2, 4, "n" * 62000),
         ("address_limit", 2, 2, 4, "fallback")]
for name, address_size, length_size, extent, fill in cases:
    path = root / f"{name}.h5"
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(address_size, length_size)
    fcpl.set_userblock(512)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    fid = h5py.h5f.create(os.fsencode(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    with h5py.File(fid) as f:
        d = f.create_dataset("values", (extent,), maxshape=(2 * extent,), chunks=(extent,),
                             dtype=h5py.string_dtype(), fillvalue=fill)
        d[:] = [f"val{i}" for i in range(extent)]
        if name == "address_limit":
            f.create_dataset("ordinary_bytes", data=np.arange(56000, dtype="u1"))
    with h5py.File(path, "r") as f:
        assert f["values"].fillvalue == fill.encode(), name
        assert f["values"].asstr()[:].tolist() == [f"val{i}" for i in range(extent)], name
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !produced.status.success() {
        let stderr = String::from_utf8_lossy(&produced.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py narrow VLEN fixture failed: {stderr}");
    }

    for (name, address_size, extent, fill, collections) in [
        ("two", 2, 4, String::from("fallback"), 1),
        ("four", 4, 4, String::from("fallback"), 1),
        ("split", 8, 24, "s".repeat(5200), 2),
        ("near_limit", 8, 4, "n".repeat(62000), 3),
    ] {
        let path = dir.path().join(format!("{name}.h5"));
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            let info = file.dataset("values").unwrap().info().unwrap();
            assert_eq!(
                info.layout.chunk_index_type,
                Some(ChunkIndexType::FixedArray)
            );
            file.resize_dataset("values", &[1])
                .unwrap_or_else(|err| panic!("shrink {name} failed: {err}"));
            file.resize_dataset("values", &[extent])
                .unwrap_or_else(|err| panic!("regrow {name} failed: {err}"));
        }
        let file = File::open(&path).unwrap();
        let dataset = file.dataset("values").unwrap();
        let mut expected = vec![fill; extent as usize];
        expected[0] = "val0".into();
        assert_eq!(dataset.read_strings().unwrap(), expected, "{name}");
        let raw = dataset.read_raw().unwrap();
        let mut object_refs = BTreeSet::new();
        let mut heap_addrs = BTreeSet::new();
        for descriptor in raw.chunks_exact(address_size + 8).skip(1) {
            object_refs.insert(&descriptor[4..]);
            heap_addrs.insert(&descriptor[4..4 + address_size]);
        }
        assert_eq!(object_refs.len(), extent as usize - 1, "{name}");
        assert_eq!(heap_addrs.len(), collections, "{name}");
    }

    let path = dir.path().join("address_limit.h5");
    let original = std::fs::read(&path).unwrap();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        assert!(matches!(
            file.resize_dataset("values", &[1]),
            Err(Error::InvalidFormat(message)) if message.contains("variable-length fill heap end")
        ));
    }
    assert_eq!(std::fs::read(path).unwrap(), original);

    let verified = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py

root = pathlib.Path(sys.argv[1])
cases = [("two", 4, "fallback"), ("four", 4, "fallback"),
         ("split", 24, "s" * 5200), ("near_limit", 4, "n" * 62000)]
for name, extent, fill in cases:
    path = root / f"{name}.h5"
    with h5py.File(path, "r+") as f:
        d = f["values"]
        assert d.fillvalue == fill.encode(), name
        assert d.asstr()[:].tolist() == ["val0"] + [fill] * (extent - 1), name
        d[1] = "replacement"
    with h5py.File(path, "r") as f:
        d = f["values"]
        assert d.fillvalue == fill.encode(), name
        assert d.asstr()[:].tolist() == ["val0", "replacement"] + [fill] * (extent - 2), name
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        verified.status.success(),
        "h5py narrow VLEN overwrite failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
}
