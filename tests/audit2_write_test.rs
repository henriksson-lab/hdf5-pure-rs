//! Regressions from the second write-path audit: invalid arguments the
//! writer used to accept, and layouts libhdf5 could not extend.

use std::process::Command;

use hdf5_pure_rust::engine::writer::{CompoundFieldSpec, DtypeSpec};
use hdf5_pure_rust::{ChunkedDatasetStream, File, MutableFile, WritableFile};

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

#[test]
fn names_libhdf5_refuses_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = WritableFile::create(dir.path().join("names.h5")).unwrap();
    for bad in ["", ".", "a\0b", "a/b"] {
        assert!(w.create_group(bad).is_err(), "group name {bad:?}");
    }
    assert!(w.add_attr("", 1i32).is_err());
    assert!(w.add_attr("a\0b", 1i32).is_err());
    assert!(w.link_soft("s", "").is_err());
    assert!(w.link_external("e", "", "/x").is_err());
    assert!(w.link_external("e", "other.h5", "").is_err());
    // ".." is an ordinary name in HDF5.
    w.create_group("..").unwrap();
    w.add_attr("ok", 1i32).unwrap();
    w.flush().unwrap();
}

#[test]
fn same_length_rename_validates_the_new_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rename.h5");
    {
        let mut w = WritableFile::create(&path).unwrap();
        w.create_group("ab").unwrap();
        w.add_attr("xy", 1i32).unwrap();
        w.flush().unwrap();
    }
    let mut m = MutableFile::open_rw(&path).unwrap();
    assert!(m.rename_group_link("/", "ab", "a/").is_err());
    assert!(m.rename_group_link("/", "ab", "a\0").is_err());
    assert!(m.rename_root_attr("xy", "x\0").is_err());
    drop(m);
    let f = File::open(&path).unwrap();
    assert!(f.group("ab").is_ok());
}

#[test]
fn userblock_sizes_follow_h5pset_userblock() {
    let dir = tempfile::tempdir().unwrap();
    for bad in [100u64, 513, 768] {
        let path = dir.path().join(format!("ub{bad}.h5"));
        assert!(WritableFile::create_with_userblock(&path, bad).is_err());
        assert!(
            !path.exists(),
            "an invalid userblock must not create the file"
        );
    }
    let path = dir.path().join("ub512.h5");
    let mut w = WritableFile::create_with_userblock(&path, 512).unwrap();
    w.flush().unwrap();
    assert_eq!(File::open(&path).unwrap().userblock(), 512);
}

#[test]
fn compound_and_enum_definitions_are_validated() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = WritableFile::create(dir.path().join("types.h5")).unwrap();
    let field = |name: &str, offset| CompoundFieldSpec {
        name: name.into(),
        offset,
        dtype: DtypeSpec::I32,
    };
    let overlapping = DtypeSpec::Compound {
        size: 8,
        fields: vec![field("a", 0), field("b", 2)],
    };
    assert!(w
        .new_dataset_builder("overlap")
        .write_raw_with_dtype(overlapping, &[0; 8])
        .is_err());
    let duplicate = DtypeSpec::Compound {
        size: 8,
        fields: vec![field("a", 0), field("a", 4)],
    };
    assert!(w
        .new_dataset_builder("dup")
        .write_raw_with_dtype(duplicate, &[0; 8])
        .is_err());

    let enum_of = |base: DtypeSpec, members: &[(&str, u64)]| DtypeSpec::Enum {
        base: Box::new(base),
        members: members.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
    };
    for (name, bad) in [
        ("truncated", enum_of(DtypeSpec::U8, &[("A", 0), ("B", 256)])),
        ("same_value", enum_of(DtypeSpec::U8, &[("A", 1), ("B", 1)])),
        ("same_name", enum_of(DtypeSpec::U8, &[("A", 1), ("A", 2)])),
        ("signed_wide", enum_of(DtypeSpec::I8, &[("A", 200 << 1)])),
    ] {
        assert!(
            w.new_dataset_builder(name)
                .write_raw_with_dtype(bad, &[0])
                .is_err(),
            "{name}"
        );
    }
    // -1 as the raw bit pattern or sign-extended.
    w.new_dataset_builder("signed")
        .write_raw_with_dtype(
            enum_of(DtypeSpec::I8, &[("NEG", u64::MAX), ("POS", 1)]),
            &[0xff, 1],
        )
        .unwrap();
    w.new_dataset_builder("signed_raw")
        .write_raw_with_dtype(enum_of(DtypeSpec::I8, &[("NEG", 0xff)]), &[0xff])
        .unwrap();
}

#[test]
fn unsupported_storage_requests_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = WritableFile::create(dir.path().join("storage.h5")).unwrap();
    // H5D__chunk_set_sizes: chunk size must be < 4GB.
    assert!(w
        .new_dataset_builder("big_chunk")
        .shape(&[1 << 31])
        .chunk(&[1 << 30])
        .write_fill::<i32>()
        .is_err());
    // Only chunked datasets are extendible.
    assert!(w
        .new_dataset_builder("contig")
        .shape(&[4])
        .max_shape(&[8])
        .write(&[1i32, 2, 3, 4])
        .is_err());
    assert!(w
        .new_dataset_builder("contig_unlimited")
        .resizable()
        .write(&[1i32, 2])
        .is_err());
    // Variable-length elements can't come from raw bytes.
    assert!(w
        .new_dataset_builder("vlen")
        .write_raw_with_dtype(DtypeSpec::VarLenUtf8String, &[0; 16])
        .is_err());
    // A missing parent group is an error, not a silently dropped link.
    let stream = ChunkedDatasetStream::new::<i32>("/missing", "d", &[4], &[4]).unwrap();
    assert!(stream.finish(&mut w).is_err());
    w.flush().unwrap();
}

#[test]
fn dense_groups_and_attributes_can_be_extended_by_libhdf5() {
    if !has_h5py() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // Counts at the v2 B-tree split and merge thresholds, and enough
    // entries for an indirect-root fractal heap.
    for n in [47usize, 93, 500, 1000] {
        let path = dir.path().join(format!("dense{n}.h5"));
        {
            let mut w = WritableFile::create(&path).unwrap();
            for i in 0..n {
                w.create_group(&format!("g{i}")).unwrap();
                w.add_attr(&format!("a{i}"), i as i32).unwrap();
            }
            w.flush().unwrap();
        }
        run_python(
            r#"
import sys, h5py
with h5py.File(sys.argv[1], "r+") as f:
    n = len(f)
    for i in range(n):
        f.create_group(f"new{i}")
        f.attrs[f"new{i}"] = i
    for i in range(0, n, 3):
        del f[f"g{i}"]
        del f.attrs[f"a{i}"]
with h5py.File(sys.argv[1], "r") as f:
    removed = len(range(0, n, 3))
    assert len(f) == 2 * n - removed and len(f.attrs) == 2 * n - removed
    assert "g1" in f and f.attrs["a1"] == 1 and f.attrs[f"new{n-1}"] == n - 1
"#,
            &path,
        );
        let f = File::open(&path).unwrap();
        let removed = (0..n).step_by(3).count();
        assert_eq!(f.member_names().unwrap().len(), 2 * n - removed, "{n}");
    }
}

#[test]
fn sparse_paginated_fixed_array_writes_only_used_pages() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse_fa.h5");
    {
        let mut w = WritableFile::create(&path).unwrap();
        w.new_dataset_builder("d")
            .shape(&[100_000])
            .chunk(&[1])
            .fill_value(-7i32)
            .write_chunks(vec![(vec![0u64], &[11i32][..]), (vec![5000], &[22][..])])
            .unwrap();
        w.flush().unwrap();
    }
    let f = File::open(&path).unwrap();
    let values = f.dataset("d").unwrap().read::<i32>().unwrap();
    assert_eq!((values[0], values[5000], values[99_999]), (11, 22, -7));
    // libhdf5 cannot open the file read-write while it is open (and
    // read-locked) here.
    drop(f);
    if has_h5py() {
        run_python(
            r#"
import sys, h5py
with h5py.File(sys.argv[1], "r+") as f:
    f["d"][70000] = 44
with h5py.File(sys.argv[1], "r") as f:
    d = f["d"][:]
    assert d[0] == 11 and d[5000] == 22 and d[70000] == 44
    assert (d == -7).sum() == 99997
"#,
            &path,
        );
    }
}

/// Datasets with no chunks yet get an undefined index address, as libhdf5
/// writes them with late allocation, instead of being refused; libhdf5
/// creates the index when it writes the first chunk.
#[test]
fn chunked_datasets_without_chunks_are_written_with_an_undefined_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty_index.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("ea")
            .shape(&[0])
            .chunk(&[4])
            .resizable()
            .write::<i32>(&[])
            .unwrap();
        file.new_dataset_builder("ea2")
            .shape(&[0, 3])
            .chunk(&[2, 3])
            .max_shape(&[u64::MAX, 3])
            .write::<f64>(&[])
            .unwrap();
        ChunkedDatasetStream::new::<i32>("/", "v1", &[8], &[4])
            .unwrap()
            .chunk_index(hdf5_pure_rust::ChunkIndexChoice::BTreeV1)
            .finish(&mut file)
            .unwrap();
        file.flush().unwrap();
    }
    {
        let file = File::open(&path).unwrap();
        assert!(file
            .dataset("ea")
            .unwrap()
            .read::<i32>()
            .unwrap()
            .is_empty());
        assert_eq!(file.dataset("v1").unwrap().read::<i32>().unwrap(), [0; 8]);
    }
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<u8> = [1i32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // The first chunk creates the v1 B-tree.
        file.write_chunk("v1", &[0], &chunk).unwrap();
        drop(file);
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("v1").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4, 0, 0, 0, 0]
        );
    }
    if has_h5py() {
        run_python(
            r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r+") as f:
    f["ea"].resize((10,)); f["ea"][:] = np.arange(10)
    f["ea2"].resize((5, 3)); f["ea2"][:] = np.arange(15).reshape(5, 3)
    f["v1"][4:8] = [5, 6, 7, 8]
"#,
            &path,
        );
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("ea").unwrap().read::<i32>().unwrap(),
            (0..10).collect::<Vec<_>>()
        );
        assert_eq!(
            file.dataset("ea2").unwrap().read::<f64>().unwrap()[14],
            14.0
        );
        assert_eq!(
            file.dataset("v1").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
    }
}

/// Removing the only link to an object leaves it unreachable (libhdf5
/// would also free its space) instead of being refused.
#[test]
fn unlinking_the_last_hard_link_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unlink.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("victim")
            .shape(&[2])
            .write::<i32>(&[1, 2])
            .unwrap();
        file.new_dataset_builder("keep")
            .shape(&[1])
            .write::<i32>(&[7])
            .unwrap();
        file.create_group("g").unwrap();
        file.flush().unwrap();
    }
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.unlink_group_link("/", "victim").unwrap();
        file.unlink_group_link("/", "g").unwrap();
    }
    let file = File::open(&path).unwrap();
    assert_eq!(file.member_names().unwrap(), ["keep"]);
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [7]);
    if has_h5py() {
        run_python(
            r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    assert list(f) == ["keep"], list(f)
"#,
            &path,
        );
    }
}

/// A huge fixed-size grid with a few streamed chunks: the index holds only
/// the written chunks in memory, and only their fixed-array pages are
/// written, as libhdf5 does.
#[test]
fn huge_sparse_chunk_grids_stream_without_grid_sized_memory() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("huge_grid.h5");
    let n: u64 = 1 << 26;
    {
        let mut file = WritableFile::create(&path).unwrap();
        let mut stream = ChunkedDatasetStream::new::<i32>("/", "fa", &[n], &[1]).unwrap();
        for (coord, value) in [(0, 1i32), (1 << 20, 2), (n - 1, 3)] {
            stream.write_chunk(&mut file, &[coord], &[value]).unwrap();
        }
        stream.finish(&mut file).unwrap();
        file.flush().unwrap();
    }
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("fa").unwrap();
    let last = (n - 1) as usize;
    for (coord, value) in [(0usize, 1i32), (1, 0), (1 << 20, 2), (last, 3)] {
        assert_eq!(
            dataset.read_slice::<i32, _>(coord..coord + 1).unwrap(),
            [value]
        );
    }
    if has_h5py() {
        run_python(
            r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    d = f["fa"]
    # (get_num_chunks would make libhdf5 walk every element.)
    assert d.id.get_chunk_info_by_coord((1 << 20,)).size == 4
    assert (d[0], d[1], d[1 << 20], d[-1]) == (1, 0, 2, 3)
"#,
            &path,
        );
    }
}
