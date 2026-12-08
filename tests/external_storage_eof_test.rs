use hdf5_pure_rust::File;

#[test]
fn short_external_members_zero_fill_only_their_reserved_spans() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("external.h5");
    let first = root.path().join("first.bin");
    let second = root.path().join("second.bin");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import os
import sys
import h5py

path, first, second = sys.argv[1:]
with h5py.File(path, "w") as f:
    d = f.create_dataset("data", shape=(9,), dtype="<i4",
                         external=[(first, 11, 16), (second, 9, h5py.h5f.UNLIMITED)])
    d[:2] = [12, 34]
    d[4:7] = [56, 78, 90]
assert os.stat(first).st_size == 19
assert os.stat(second).st_size == 21
with h5py.File(path, "r") as f:
    assert f["data"][:].tolist() == [12, 34, 0, 0, 56, 78, 90, 0, 0]
    assert f["data"][1:8].tolist() == [34, 0, 0, 56, 78, 90, 0]
    assert f["data"][7:].tolist() == [0, 0]
"#,
        ])
        .args([&path, &first, &second])
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py external storage fixture failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    let data = file.dataset("data").unwrap();
    assert_eq!(
        data.read::<i32>().unwrap(),
        [12, 34, 0, 0, 56, 78, 90, 0, 0],
    );
    let mut cross_span = [-1; 7];
    data.read_slice_into(1..8, &mut cross_span).unwrap();
    assert_eq!(cross_span, [34, 0, 0, 56, 78, 90, 0]);
    assert_eq!(data.read_slice::<i32, _>(7..9).unwrap(), [0, 0]);

    let moved = root.path().join("moved.bin");
    std::fs::rename(&second, &moved).unwrap();
    let mut untouched = [-1_i32; 9];
    assert!(data.read_into(&mut untouched).is_err());
    assert_eq!(untouched, [-1; 9]);
    std::fs::rename(&moved, &second).unwrap();

    std::fs::rename(&first, &moved).unwrap();
    assert_eq!(data.read_slice::<i32, _>(4..9).unwrap(), [56, 78, 90, 0, 0],);
}
