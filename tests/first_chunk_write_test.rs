//! Writing the first chunk of a chunked dataset whose index was never
//! created (libhdf5's late allocation), and removing every link from a
//! dense group. The fixtures were written by libhdf5 (h5py) with no chunks:
//! `latest` uses fixed arrays, extensible arrays and v2 B-trees,
//! `earliest` v1 B-trees for all of them.

use std::process::Command;

use hdf5_pure_rust::{File, MutableFile, WritableFile};

const NAMES: [&str; 8] = [
    "fa",
    "ea",
    "bt2",
    "ea_sized",
    "fa_z",
    "ea_z",
    "bt2_z",
    "ea_sized_z",
];

fn has_h5py() -> bool {
    Command::new("python3")
        .args(["-c", "import h5py"])
        .status()
        .is_ok_and(|status| status.success())
}

fn run_python(script: &str, path: &std::path::Path) {
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .output()
        .expect("run python3");
    assert!(
        output.status.success(),
        "h5py check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn chunk_bytes() -> Vec<u8> {
    [10i32, 11, 12, 13]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn expected(name: &str) -> Vec<i32> {
    if name.starts_with("bt2") {
        // 4x4, chunk (2, 2) at the origin.
        let mut out = vec![-1; 16];
        out[0] = 10;
        out[1] = 11;
        out[4] = 12;
        out[5] = 13;
        out
    } else {
        let mut out = vec![-1; 16];
        out[8..12].copy_from_slice(&[10, 11, 12, 13]);
        out
    }
}

fn write_first_chunks(fixture: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("first.h5");
    std::fs::copy(format!("tests/data/hdf5_ref/{fixture}"), &path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    for name in NAMES {
        // Grow the empty extendible datasets first; with incremental
        // allocation that leaves the index undefined.
        if name.starts_with("bt2") {
            file.resize_dataset(name, &[4, 4]).unwrap();
            file.write_chunk(name, &[0, 0], &chunk_bytes()).unwrap();
        } else {
            if name == "ea" || name == "ea_z" {
                file.resize_dataset(name, &[16]).unwrap();
            }
            file.write_chunk(name, &[8], &chunk_bytes()).unwrap();
        }
    }
    dir
}

fn check(fixture: &str) {
    let dir = write_first_chunks(fixture);
    let path = dir.path().join("first.h5");
    let file = File::open(&path).unwrap();
    for name in NAMES {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<i32>().unwrap(), expected(name), "{name}");
        let mut chunks = Vec::new();
        dataset.chunk_infos_into(&mut chunks).unwrap();
        assert_eq!(chunks.len(), 1, "{name}");
    }
    drop(file);
    if has_h5py() {
        // libhdf5 reads the new index and keeps extending it.
        run_python(
            r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    for n in f:
        d = f[n]
        assert d.id.get_num_chunks() == 1, n
        exp = np.full(d.shape, -1, "i4")
        if n.startswith("bt2"):
            exp[0:2, 0:2] = [[10, 11], [12, 13]]
        else:
            exp[8:12] = [10, 11, 12, 13]
        assert (d[()] == exp).all(), (n, d[()])
with h5py.File(sys.argv[1], "r+") as f:
    for n in f:
        d = f[n]
        if n.startswith("bt2"):
            d.resize((6, 6)); d[4:6, 4:6] = 7
        elif n.startswith("fa"):
            d[0:4] = 7
        else:
            d.resize((24,)); d[20:24] = 7
"#,
            &path,
        );
        let file = File::open(&path).unwrap();
        for name in NAMES {
            let values = file.dataset(name).unwrap().read::<i32>().unwrap();
            assert_eq!(values.iter().filter(|&&v| v == 7).count(), 4, "{name}");
            assert_eq!(values.iter().filter(|&&v| v >= 10).count(), 4, "{name}");
        }
    }
}

#[test]
fn first_chunk_creates_fixed_array_extensible_array_and_v2_btree_indexes() {
    check("audit3_first_chunk_latest.h5");
}

#[test]
fn first_chunk_creates_v1_btree_indexes() {
    check("audit3_first_chunk_earliest.h5");
}

#[test]
fn rejected_first_chunk_leaves_the_file_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("first.h5");
    std::fs::copy("tests/data/hdf5_ref/audit3_first_chunk_latest.h5", &path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    assert!(file.write_chunk("fa", &[16], &chunk_bytes()).is_err());
    assert!(file.write_chunk("fa", &[8], &chunk_bytes()[..8]).is_err());
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

/// Removing every link of a dense group leaves an empty name index (no
/// root node), which libhdf5 reads and extends, and links can be added
/// back.
#[test]
fn dense_group_can_lose_every_link() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        for idx in 0..9 {
            file.new_dataset_builder(&format!("d{idx}"))
                .write::<i32>(&[idx])
                .unwrap();
        }
        file.flush().unwrap();
    }
    {
        let file = File::open_rw(&path).unwrap();
        let root = file.root_group().unwrap();
        for idx in 0..9 {
            root.unlink(&format!("d{idx}")).unwrap();
        }
        assert!(root.member_names().unwrap().is_empty());
    }
    assert!(File::open(&path)
        .unwrap()
        .member_names()
        .unwrap()
        .is_empty());
    if has_h5py() {
        let copy = dir.path().join("dense_libhdf5.h5");
        std::fs::copy(&path, &copy).unwrap();
        run_python(
            r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    assert list(f) == []
with h5py.File(sys.argv[1], "r+") as f:
    for i in range(12):
        f[f"n{i}"] = [i]
    del f["n3"]
"#,
            &copy,
        );
        let file = File::open(&copy).unwrap();
        assert_eq!(file.member_names().unwrap().len(), 11);
        assert_eq!(file.dataset("n11").unwrap().read::<i32>().unwrap(), [11]);
    }
    {
        let file = File::open_rw(&path).unwrap();
        let root = file.root_group().unwrap();
        root.link_soft("/nowhere", "again").unwrap();
        root.create_group("g").unwrap();
    }
    let file = File::open(&path).unwrap();
    assert_eq!(file.member_names().unwrap(), ["again", "g"]);
}
