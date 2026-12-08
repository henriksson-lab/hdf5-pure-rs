use hdf5_pure_rust::File;
use std::process::Command;

#[test]
fn vds_compounds_convert_members_by_name_and_match_native_record_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let produced = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])

def create_case(name, source, destination, fill=None):
    source_path = root / f"{name}_source.h5"
    with h5py.File(source_path, "w", libver="earliest") as f:
        d = f.create_dataset("data", shape=source.shape, dtype=source.dtype)
        d.id.write(h5py.h5s.ALL, h5py.h5s.ALL, source, mtype=d.id.get_type())
    layout = h5py.VirtualLayout(shape=(len(source) + 1,), dtype=destination)
    layout[:-1] = h5py.VirtualSource(source_path, "data", shape=source.shape)
    path = root / f"{name}.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_virtual_dataset("data", layout, fillvalue=fill)
    with h5py.File(path, "r") as f:
        d = f["data"]
        result = np.zeros(d.shape, dtype=destination)
        d.id.read(h5py.h5s.ALL, h5py.h5s.ALL, result, mtype=d.id.get_type())
    (root / f"{name}.raw").write_bytes(result.tobytes())
    return result

reorder = create_case("reorder", np.array([(1, 101), (2, 102)], dtype=[("a", "<i4"), ("b", "<i4")]),
                      np.dtype([("b", "<i4"), ("a", "<i4")]))
assert reorder.tolist() == [(101, 1), (102, 2), (0, 0)]

partial_type = np.dtype([("extra", "<i4"), ("a", "<i4")])
partial = create_case("partial", np.array([(1,), (2,)], dtype=[("a", "<i4")]),
                      partial_type, np.array((88, 9), dtype=partial_type)[()])
assert partial.tolist() == [(0, 1), (0, 2), (88, 9)]

same_type = np.dtype({"names": ["a", "b"], "formats": [">i2", "<i4"],
                      "offsets": [2, 8], "itemsize": 16})
with_padding = np.empty(2, dtype=same_type)
with_padding.view("u1")[:] = 0xab
with_padding["a"] = [7, 8]
with_padding["b"] = [101, 102]
exact = create_case("exact", with_padding, same_type)
assert exact[:2].tobytes() == with_padding.tobytes()
redeclared = np.dtype({"names": ["b", "a"], "formats": ["<i4", ">i2"],
                      "offsets": [8, 2], "itemsize": 16})
assert create_case("redeclared", with_padding, redeclared)[:2].tobytes() == with_padding.tobytes()
prefix_type = np.dtype({"names": ["a"], "formats": [">i2"], "offsets": [2], "itemsize": 8})
prefix = create_case("prefix", with_padding, prefix_type)
assert prefix[:2].tolist() == [(7,), (8,)]
assert prefix[0].tobytes() == bytes.fromhex("abab000700000000")

src_inner = np.dtype({"names": ["b", "a"], "formats": [">i2", "<i4"],
                      "offsets": [0, 4], "itemsize": 8})
dst_inner = np.dtype({"names": ["a", "b"], "formats": [">i8", "<i4"],
                      "offsets": [8, 0], "itemsize": 16})
src_type = np.dtype({"names": ["id", "nested", "weights", "unused"],
                     "formats": [">u2", src_inner, (">i2", (2,)), "<u4"],
                     "offsets": [0, 4, 12, 16], "itemsize": 24})
dst_type = np.dtype({"names": ["weights", "nested", "id", "missing"],
                     "formats": [("<i4", (2,)), dst_inner, "<u4", "<u4"],
                     "offsets": [0, 8, 24, 28], "itemsize": 32})
source = np.empty(2, dtype=src_type)
source.view("u1")[:] = 0xcd
source["id"] = [81, 82]
source["nested"]["a"] = [303, 304]
source["nested"]["b"] = [-11, -12]
source["weights"] = [[-3, 5], [6, -7]]
source["unused"] = [90, 91]
nested = create_case("nested", source, dst_type)
assert nested["id"].tolist() == [81, 82, 0]
assert nested["nested"].tolist() == [(303, -11), (304, -12), (0, 0)]
assert nested["weights"].tolist() == [[-3, 5], [6, -7], [0, 0]]
assert nested["missing"].tolist() == [0, 0, 0]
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
        panic!("h5py compound VDS fixture failed: {stderr}");
    }

    for name in [
        "reorder",
        "partial",
        "exact",
        "redeclared",
        "prefix",
        "nested",
    ] {
        let file = File::open(dir.path().join(format!("{name}.h5"))).unwrap();
        let dataset = file.dataset("data").unwrap();
        let expected = std::fs::read(dir.path().join(format!("{name}.raw"))).unwrap();
        assert_eq!(dataset.read_raw().unwrap(), expected, "{name}");
        let mut output = vec![0x7d; expected.len()];
        dataset.read_raw_into(&mut output).unwrap();
        assert_eq!(output, expected, "{name}");
        if name == "reorder" {
            assert_eq!(dataset.read_field::<i32>("b").unwrap(), [101, 102, 0]);
        }
    }
}
