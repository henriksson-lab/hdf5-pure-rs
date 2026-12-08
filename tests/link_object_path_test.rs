use hdf5_pure_rust::File;
use std::process::Command;

#[test]
fn links_resolve_literal_dotdot_group_names() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py

root = pathlib.Path(sys.argv[1])
with h5py.File(root / "target.h5", "w", libver="latest") as f:
    f.create_dataset("data", data=[55], dtype="<i4")
    outer = f.create_group("outer")
    outer.create_dataset("data", data=[26], dtype="<i4")
    outer.create_group("..").create_dataset("data", data=[19], dtype="<i4")
    f["absolute_soft"] = h5py.SoftLink("/outer/../data")
    outer["relative_soft"] = h5py.SoftLink("../data")
with h5py.File(root / "target.h5", "r") as f:
    for path in ("outer/../data", "absolute_soft", "outer/relative_soft"):
        assert f[path][:].tolist() == [19]

with h5py.File(root / "links.h5", "w", libver="latest") as f:
    f["external_data"] = h5py.ExternalLink("target.h5", "/outer/../data")
    f["external_group"] = h5py.ExternalLink("target.h5", "/outer/..")
    f["external_outer"] = h5py.ExternalLink("target.h5", "/outer")
    f["through_soft"] = h5py.ExternalLink("target.h5", "/absolute_soft")
with h5py.File(root / "links.h5", "r") as f:
    for path in ("external_data", "external_group/data", "external_outer/../data", "through_soft"):
        assert f[path][:].tolist() == [19]
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py object-path fixture failed: {stderr}");
    }

    let target = File::open(dir.path().join("target.h5")).unwrap();
    for path in ["outer/../data", "absolute_soft", "outer/relative_soft"] {
        assert_eq!(target.dataset(path).unwrap().read::<i32>().unwrap(), [19]);
    }
    let source = File::open(dir.path().join("links.h5")).unwrap();
    for path in [
        "external_data",
        "external_group/data",
        "external_outer/../data",
        "through_soft",
    ] {
        assert_eq!(source.dataset(path).unwrap().read::<i32>().unwrap(), [19]);
    }
    let group = source.group("external_group").unwrap();
    assert_eq!(group.name(), "/outer/..");
    assert_eq!(
        group.open_dataset("data").unwrap().read::<i32>().unwrap(),
        [19]
    );
}
