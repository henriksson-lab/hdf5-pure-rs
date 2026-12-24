use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{Dataset, File, H5Type, MutableFile, Result, WritableFile};

const V0_BASE_ADDR_OFFSET: usize = 24;
const USERBLOCK_SIZE: usize = 512;

fn dataset_shape_into(ds: &Dataset, shape: &mut Vec<u64>) -> Result<()> {
    ds.shape_into(shape)
}

fn dataset_read_into<T>(ds: &Dataset, values: &mut [T]) -> Result<()>
where
    T: H5Type,
{
    ds.read_into(values)
}

fn assert_h5dump_dataset_read(path: &std::path::Path, dataset: &str, context: &str) {
    let out = std::process::Command::new("h5dump")
        .arg("-d")
        .arg(dataset)
        .arg(path)
        .output();
    if let Ok(out) = out {
        assert!(
            out.status.success(),
            "h5dump data read failed on {context}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn assert_h5py_script(path: &std::path::Path, script: &str, context: &str) {
    let code = format!(
        "import sys, h5py\n\
         f = h5py.File(sys.argv[1], 'r')\n\
         {script}\n\
         f.close()\n\
         print('OK')"
    );
    let out = std::process::Command::new("python3")
        .arg("-c")
        .arg(code)
        .arg(path)
        .output();
    if let Ok(out) = out {
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("OK"),
            "h5py verification failed on {context}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn assert_eoa_matches_file_len(path: &std::path::Path) {
    let f = File::open(path).unwrap();
    let physical_len = std::fs::metadata(path).unwrap().len();
    assert_eq!(f.eoa(), physical_len);
}

fn copy_v0_fixture_with_userblock(src: &str, dst: &std::path::Path) {
    let mut original = std::fs::read(src).unwrap();
    original[V0_BASE_ADDR_OFFSET..V0_BASE_ADDR_OFFSET + 8]
        .copy_from_slice(&(USERBLOCK_SIZE as u64).to_le_bytes());
    let eof_offset = V0_BASE_ADDR_OFFSET + 16;
    let eof = u64::from_le_bytes(original[eof_offset..eof_offset + 8].try_into().unwrap());
    original[eof_offset..eof_offset + 8]
        .copy_from_slice(&(eof + USERBLOCK_SIZE as u64).to_le_bytes());
    let mut with_userblock = vec![0u8; USERBLOCK_SIZE];
    with_userblock[..b"resize test userblock\0".len()].copy_from_slice(b"resize test userblock\0");
    with_userblock.extend_from_slice(&original);
    std::fs::write(dst, with_userblock).unwrap();
}

#[test]
fn test_resize_chunked_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_test.h5");

    // Create a chunked dataset with unlimited max dims
    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[10])
            .chunk(&[5])
            .resizable()
            .write::<f64>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
            .unwrap();
        wf.flush().unwrap();
    }

    // Verify initial shape
    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut shape = Vec::new();
        dataset_shape_into(&ds, &mut shape).unwrap();
        assert_eq!(shape, vec![10]);
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals.len(), 10);
        assert_eq!(vals[0], 1.0);
        assert_eq!(vals[9], 10.0);
    }

    // Resize to smaller (shrink)
    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[7]).unwrap();
    }

    // Verify shrunk shape
    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut shape = Vec::new();
        dataset_shape_into(&ds, &mut shape).unwrap();
        assert_eq!(shape, vec![7]);
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals.len(), 7);
        assert_eq!(vals[0], 1.0);
        assert_eq!(vals[6], 7.0);
    }

    // Resize to larger (extend -- new region reads as zeros)
    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[15]).unwrap();
    }

    // Verify extended shape
    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut shape = Vec::new();
        dataset_shape_into(&ds, &mut shape).unwrap();
        assert_eq!(shape, vec![15]);
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals.len(), 15);
        assert_eq!(vals[0], 1.0);
        // Original data preserved in existing chunks
        assert_eq!(vals[4], 5.0);
    }
}

#[test]
fn test_resize_respects_writer_max_shape() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_max_shape.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[4])
            .max_shape(&[6])
            .chunk(&[2])
            .write::<i32>(&[1, 2, 3, 4])
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(ds.space().unwrap().maxdims().unwrap(), &[6]);
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[6]).unwrap();
        let err = mf
            .resize_dataset("data", &[7])
            .expect_err("resize beyond writer max_shape should fail");
        assert!(err.to_string().contains("exceeds max 6"));
    }
}

#[test]
fn test_mutable_file_deletes_compact_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete_compact_attrs.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.add_attr("root_keep", 1i32).unwrap();
        wf.add_attr("root_drop", 2i32).unwrap();
        let mut group = wf.create_group("metadata").unwrap();
        group.add_attr("group_keep", 3i32).unwrap();
        group.add_attr("group_drop", 4i32).unwrap();
        group
            .new_dataset_builder("values")
            .attr("dataset_keep", 5i32)
            .unwrap()
            .attr("dataset_drop", 6i32)
            .unwrap()
            .write::<i32>(&[10, 20])
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.delete_root_attr("root_drop").unwrap();
        mf.delete_group_attr("metadata", "group_drop").unwrap();
        mf.delete_dataset_attr("metadata/values", "dataset_drop")
            .unwrap();
        let err = mf
            .delete_root_attr("missing")
            .expect_err("missing compact attribute should fail");
        assert!(err.to_string().contains("attribute 'missing' not found"));
    }

    {
        let f = File::open(&path).unwrap();
        assert!(f.attr_exists("root_keep").unwrap());
        assert!(!f.attr_exists("root_drop").unwrap());
        let group = f.group("metadata").unwrap();
        assert!(group.attr_exists("group_keep").unwrap());
        assert!(!group.attr_exists("group_drop").unwrap());
        let ds = f.dataset("metadata/values").unwrap();
        assert!(ds.attr_exists("dataset_keep").unwrap());
        assert!(!ds.attr_exists("dataset_drop").unwrap());
        let mut values = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut values).unwrap();
        assert_eq!(values, vec![10, 20]);
    }
}

#[test]
fn test_mutable_file_deletes_dense_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete_dense_attr.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        for idx in 0..12 {
            wf.add_attr(&format!("attr_{idx:02}"), idx).unwrap();
        }
        wf.flush().unwrap();
    }

    let mut mf = MutableFile::open_rw(&path).unwrap();
    mf.delete_root_attr("attr_03").unwrap();
    drop(mf);

    let f = File::open(&path).unwrap();
    assert!(!f.attr_exists("attr_03").unwrap());
    assert_eq!(f.attr("attr_04").unwrap().read_scalar::<i32>().unwrap(), 4);
}

#[test]
fn test_mutable_file_renames_dense_attribute_same_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rename_dense_attr.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        for idx in 0..12 {
            wf.add_attr(&format!("attr_{idx:02}"), idx).unwrap();
        }
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.rename_root_attr("attr_03", "renm_03").unwrap();
    }

    let f = File::open(&path).unwrap();
    assert!(!f.attr_exists("attr_03").unwrap());
    assert!(f.attr_exists("renm_03").unwrap());
    assert_eq!(f.attr("renm_03").unwrap().read_scalar::<i32>().unwrap(), 3);
}

#[test]
fn test_mutable_file_renames_indirect_dense_attribute_heap_same_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rename_indirect_dense_attr.h5");
    let out = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"import sys
try:
    import h5py
    import numpy as np
except ModuleNotFoundError as exc:
    raise exc
payload = np.arange(900, dtype=np.int32)
with h5py.File(sys.argv[1], "w", libver="latest") as f:
    for i in range(20):
        f.attrs.create(f"attr_{i:02d}", payload + i)
"#,
        )
        .arg(&path)
        .output()
        .unwrap();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py fixture creation failed: {stderr}");
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.rename_root_attr("attr_08", "renm_08").unwrap();
    }

    let f = File::open(&path).unwrap();
    assert!(!f.attr_exists("attr_08").unwrap());
    assert!(f.attr_exists("renm_08").unwrap());
    assert!(f.attr_exists("attr_09").unwrap());
}

#[test]
fn test_mutable_file_mutates_group_and_dataset_dense_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mutate_nested_dense_attrs.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        let mut group = wf.create_group("metadata").unwrap();
        for idx in 0..12 {
            group.add_attr(&format!("gattr_{idx:02}"), idx).unwrap();
        }
        let mut builder = group.new_dataset_builder("values");
        for idx in 0..12 {
            builder = builder.attr(&format!("dattr_{idx:02}"), idx * 10).unwrap();
        }
        builder.write::<i32>(&[1, 2, 3]).unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.delete_group_attr("metadata", "gattr_03").unwrap();
        mf.rename_group_attr("metadata", "gattr_04", "grnam_04")
            .unwrap();
        mf.delete_dataset_attr("metadata/values", "dattr_03")
            .unwrap();
        mf.rename_dataset_attr("metadata/values", "dattr_04", "drnam_04")
            .unwrap();
    }

    let f = File::open(&path).unwrap();
    let group = f.group("metadata").unwrap();
    assert!(!group.attr_exists("gattr_03").unwrap());
    assert!(!group.attr_exists("gattr_04").unwrap());
    assert_eq!(
        group
            .attr("grnam_04")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        4
    );
    let dataset = f.dataset("metadata/values").unwrap();
    assert!(!dataset.attr_exists("dattr_03").unwrap());
    assert!(!dataset.attr_exists("dattr_04").unwrap());
    assert_eq!(
        dataset
            .attr("drnam_04")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        40
    );
    let mut values = vec![0; dataset.size().unwrap() as usize];
    dataset_read_into(&dataset, &mut values).unwrap();
    assert_eq!(values, vec![1, 2, 3]);
}

#[test]
fn test_mutable_file_renames_compact_attributes_same_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rename_compact_attrs.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.add_attr("alpha", 11i32).unwrap();
        wf.add_attr("taken", 12i32).unwrap();
        let mut group = wf.create_group("metadata").unwrap();
        group.add_attr("g_old", 13i32).unwrap();
        group
            .new_dataset_builder("values")
            .attr("dsold", 14i32)
            .unwrap()
            .write::<i32>(&[10, 20])
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.rename_root_attr("alpha", "omega").unwrap();
        mf.rename_group_attr("metadata", "g_old", "g_new").unwrap();
        mf.rename_dataset_attr("metadata/values", "dsold", "dsnew")
            .unwrap();

        let err = mf
            .rename_root_attr("omega", "om")
            .expect_err("shrinking compact rename should be rejected");
        assert!(err.to_string().contains("cannot grow"));

        let err = mf
            .rename_root_attr("omega", "taken")
            .expect_err("duplicate compact rename target should be rejected");
        assert!(err.to_string().contains("already exists"));
    }

    {
        let f = File::open(&path).unwrap();
        assert!(!f.attr_exists("alpha").unwrap());
        assert!(f.attr_exists("omega").unwrap());
        assert_eq!(f.attr("omega").unwrap().read_scalar::<i32>().unwrap(), 11);
        assert!(f.attr_exists("taken").unwrap());

        let group = f.group("metadata").unwrap();
        assert!(!group.attr_exists("g_old").unwrap());
        assert!(group.attr_exists("g_new").unwrap());
        assert_eq!(
            group.attr("g_new").unwrap().read_scalar::<i32>().unwrap(),
            13
        );

        let ds = f.dataset("metadata/values").unwrap();
        assert!(!ds.attr_exists("dsold").unwrap());
        assert!(ds.attr_exists("dsnew").unwrap());
        assert_eq!(ds.attr("dsnew").unwrap().read_scalar::<i32>().unwrap(), 14);
        let mut values = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut values).unwrap();
        assert_eq!(values, vec![10, 20]);
    }
}

#[test]
fn test_resize_then_write_appended_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_write_chunk.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[10])
            .chunk(&[5])
            .resizable()
            .write::<i32>(&(0..10).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[15]).unwrap();
        let chunk: Vec<i32> = (10..15).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[10], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, (0..15).collect::<Vec<_>>());
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "resized fixed-array appended chunk file");
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (15,)\n\
         assert d.chunks == (5,)\n\
         assert d.maxshape == (None,)\n\
         assert d.dtype.kind == 'i'\n\
         assert d.dtype.itemsize == 4\n\
         assert d[:].tolist() == list(range(15))",
        "resized fixed-array appended chunk file",
    );
}

#[test]
fn test_resize_then_write_appended_fixed_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_write_fixed_array_chunk.h5");

    {
        // As in libhdf5, a dataset created without a maximum stores maximum =
        // current dimensions (H5S_set_extent_simple, H5S.c:1290-1298) and
        // cannot grow, so the room to grow is an explicit fixed maximum, which
        // gets a fixed-array index sized by the maximum (H5Dchunk.c:1033-1038,
        // H5Dfarray.c:851).
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[10])
            .max_shape(&[20])
            .chunk(&[5])
            .write::<i32>(&(0..10).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[15]).unwrap();
        let chunk: Vec<i32> = (10..15).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[10], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, (0..15).collect::<Vec<_>>());
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "data",
        "resized grown fixed-array appended chunk file",
    );
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (15,)\n\
         assert d.chunks == (5,)\n\
         assert d.dtype.kind == 'i'\n\
         assert d.dtype.itemsize == 4\n\
         assert d[:].tolist() == list(range(15))",
        "resized grown fixed-array appended chunk file",
    );
}

#[test]
fn test_resize_shrink_hides_removed_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_shrink_hides_chunks.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[15])
            .max_shape(&[20])
            .chunk(&[5])
            .resizable()
            .write::<i32>(&(0..15).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[6]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, 5]);
    }
}

#[test]
fn test_resize_fixed_max_shrink_then_grow_does_not_reexpose_pruned_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_btree_v2_shrink_grow.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[15])
            .max_shape(&[20])
            .chunk(&[5])
            .fill_value::<i32>(-7)
            .write::<i32>(&(0..15).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[5]).unwrap();
        mf.resize_dataset("data", &[15]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let info = ds.info().unwrap();
        assert_eq!(
            info.layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(
            vals,
            vec![0, 1, 2, 3, 4, -7, -7, -7, -7, -7, -7, -7, -7, -7, -7]
        );
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "B-tree v2 shrink-grow pruned file");
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (15,)\n\
         assert d.chunks == (5,)\n\
         assert d.maxshape == (20,)\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4] + [-7] * 10",
        "B-tree v2 shrink-grow pruned file",
    );
}

#[test]
fn test_resize_fixed_max_partial_shrink_then_grow_scrubs_boundary_chunk_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_btree_v2_partial_shrink_grow.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[15])
            .max_shape(&[20])
            .chunk(&[5])
            .fill_value::<i32>(-7)
            .write::<i32>(&(0..15).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[7]).unwrap();
        mf.resize_dataset("data", &[15]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(
            vals,
            vec![0, 1, 2, 3, 4, 5, 6, -7, -7, -7, -7, -7, -7, -7, -7]
        );
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "B-tree v2 partial shrink-grow scrubbed file");
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (15,)\n\
         assert d.chunks == (5,)\n\
         assert d.maxshape == (20,)\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4, 5, 6] + [-7] * 8",
        "B-tree v2 partial shrink-grow scrubbed file",
    );
}

#[test]
fn test_resize_2d_btree_v2_partial_shrink_then_grow_scrubs_boundary_chunk_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_2d_btree_v2_partial_shrink_grow.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_btree2_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("btree_v2", &[6, 8]).unwrap();
        mf.resize_dataset("btree_v2", &[8, 8]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v2").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::BTreeV2)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<i32> = (0..64).collect();
        expected[48..64].fill(0);
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "btree_v2",
        "2D B-tree v2 partial shrink-grow scrubbed file",
    );
    assert_h5py_script(
        &path,
        "x = f['btree_v2']\n\
         assert x.shape == (8, 8)\n\
         assert x.chunks == (4, 4)\n\
         assert x[:6, :].reshape(-1).tolist() == list(range(48))\n\
         assert x[6:, :].reshape(-1).tolist() == [0] * 16",
        "2D B-tree v2 partial shrink-grow scrubbed file",
    );
}

#[test]
fn test_resize_fixed_array_partial_shrink_then_grow_scrubs_boundary_chunk_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_fixed_array_partial_shrink_grow.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[15])
            .chunk(&[5])
            .fill_value::<i32>(-7)
            .write::<i32>(&(0..15).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[7]).unwrap();
        mf.resize_dataset("data", &[10]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, 5, 6, -7, -7, -7]);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "data",
        "fixed-array partial shrink-grow scrubbed file",
    );
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (10,)\n\
         assert d.chunks == (5,)\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4, 5, 6, -7, -7, -7]",
        "fixed-array partial shrink-grow scrubbed file",
    );
}

#[test]
fn test_resize_sparse_boundary_keeps_unallocated_chunks_sparse() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse_boundary.h5");
    let source = r#"
import h5py, sys
with h5py.File(sys.argv[1], 'w', libver='latest') as f:
    d = f.create_dataset('data', (8, 8), maxshape=(8, 8), chunks=(4, 4), dtype='<i4', fillvalue=-7)
    d[:4, :4] = 42
    assert d.id.get_num_chunks() == 1
"#;
    let output = std::process::Command::new("python3")
        .args(["-c", source])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "h5py fixture failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("data", &[5, 8]).unwrap();
        file.resize_dataset("data", &[8, 8]).unwrap();
    }

    let dataset = File::open(&path).unwrap().dataset("data").unwrap();
    assert_eq!(dataset.num_chunks().unwrap(), 1);
    let expected: Vec<i32> = (0..64)
        .map(|index| {
            if index / 8 < 4 && index % 8 < 4 {
                42
            } else {
                -7
            }
        })
        .collect();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.id.get_num_chunks() == 1\n\
         assert (d[:4, :4] == 42).all()\n\
         assert (d[4:, :] == -7).all()",
        "shrunken sparse boundary",
    );
}

#[test]
fn test_resize_extensible_array_partial_shrink_then_grow_scrubs_boundary_chunk_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("resize_extensible_array_partial_shrink_grow.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[9])
            .chunk(&[5])
            .fill_value::<i32>(-7)
            .resizable()
            .write::<i32>(&(0..9).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[7]).unwrap();
        mf.resize_dataset("data", &[9]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, 5, 6, -7, -7]);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "data",
        "extensible-array partial shrink-grow scrubbed file",
    );
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (9,)\n\
         assert d.chunks == (5,)\n\
         assert d.maxshape == (None,)\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4, 5, 6, -7, -7]",
        "extensible-array partial shrink-grow scrubbed file",
    );
}

#[test]
fn test_resize_v1_btree_partial_shrink_then_grow_scrubs_boundary_chunk_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_v1_btree_partial_shrink_grow.h5");
    std::fs::copy("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (320..325).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v1_full_leaf_gap", &[320], bytes)
            .unwrap();
        mf.resize_dataset("btree_v1_full_leaf_gap", &[322]).unwrap();
        mf.resize_dataset("btree_v1_full_leaf_gap", &[325]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
        assert_eq!(ds.info().unwrap().layout.chunk_index_type, None);
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(&vals[..320], &(0..320).collect::<Vec<_>>());
        assert_eq!(&vals[320..325], &[320, 321, -1, -1, -1]);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "btree_v1_full_leaf_gap",
        "v1 B-tree partial shrink-grow scrubbed file",
    );
    assert_h5py_script(
        &path,
        "x = f['btree_v1_full_leaf_gap'][:]\n\
         assert len(x) == 325\n\
         assert list(x[:3]) == [0, 1, 2]\n\
         assert list(x[319:325]) == [319, 320, 321, -1, -1, -1]",
        "v1 B-tree partial shrink-grow scrubbed file",
    );
}

#[test]
fn test_resize_v1_btree_userblock_partial_shrink_scrubs_without_corrupting_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_v1_btree_userblock_partial.h5");
    copy_v0_fixture_with_userblock("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path);
    let before = std::fs::read(&path).unwrap();
    let prefix = before[..USERBLOCK_SIZE].to_vec();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (320..325).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v1_full_leaf_gap", &[320], bytes)
            .unwrap();
        mf.resize_dataset("btree_v1_full_leaf_gap", &[322]).unwrap();
        mf.resize_dataset("btree_v1_full_leaf_gap", &[325]).unwrap();
    }

    let after = std::fs::read(&path).unwrap();
    assert_eq!(&after[..USERBLOCK_SIZE], prefix.as_slice());
    let f = File::open(&path).unwrap();
    assert_eq!(f.userblock(), USERBLOCK_SIZE as u64);
    let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
    let mut vals = vec![0; ds.size().unwrap() as usize];
    dataset_read_into(&ds, &mut vals).unwrap();
    assert_eq!(&vals[..320], &(0..320).collect::<Vec<_>>());
    assert_eq!(&vals[320..325], &[320, 321, -1, -1, -1]);
    assert_eoa_matches_file_len(&path);
}

#[test]
fn test_resize_v1_btree_userblock_chunk_boundary_updates_dataspace_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_v1_btree_userblock_boundary.h5");
    copy_v0_fixture_with_userblock("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path);
    let before = std::fs::read(&path).unwrap();
    let prefix = before[..USERBLOCK_SIZE].to_vec();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("btree_v1_full_leaf_gap", &[320]).unwrap();
    }

    let after = std::fs::read(&path).unwrap();
    assert_eq!(&after[..USERBLOCK_SIZE], prefix.as_slice());
    let f = File::open(&path).unwrap();
    assert_eq!(f.userblock(), USERBLOCK_SIZE as u64);
    let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
    let mut vals = vec![0; ds.size().unwrap() as usize];
    dataset_read_into(&ds, &mut vals).unwrap();
    assert_eq!(vals, (0..320).collect::<Vec<_>>());

    assert_eoa_matches_file_len(&path);
    // This synthetic userblock fixture is made by shifting the v0 superblock
    // only. libhdf5 can inspect its headers but cannot read its raw chunk data,
    // so this test verifies the in-place dataspace rewrite with the pure reader.
}

#[test]
fn test_resize_v1_btree_prunes_interleaved_and_empty_subtrees() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_prune_subtrees.h5");
    let generated = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np

with h5py.File(sys.argv[1], "w", libver="earliest", userblock_size=512) as f:
    data = f.create_dataset("data", data=np.arange(66 * 66, dtype="<i4").reshape((66, 66)),
                            chunks=(1, 1), maxshape=(None, None), fillvalue=-7, compression="gzip")
    f["alias"] = data
    f.create_dataset("empty", data=np.arange(4, dtype="<i4"),
                     chunks=(1,), maxshape=(None,), fillvalue=-7)
with open(sys.argv[1], "rb+") as f:
    f.write(b"v1 prune userblock")
"#,
        )
        .arg(&path)
        .output()
        .expect("run h5py fixture generator");
    assert!(
        generated.status.success(),
        "h5py fixture generation failed: {}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let (data_root, empty_root, alias_addr) = {
        let file = File::open(&path).unwrap();
        let data = file.dataset("data").unwrap();
        let empty = file.dataset("empty").unwrap();
        (
            data.info().unwrap().layout.chunk_index_addr.unwrap(),
            empty.info().unwrap().layout.chunk_index_addr.unwrap(),
            file.dataset("alias").unwrap().addr(),
        )
    };
    let before = std::fs::read(&path).unwrap();
    let data_pos = USERBLOCK_SIZE + usize::try_from(data_root).unwrap();
    assert_eq!(&before[data_pos..data_pos + 4], b"TREE");
    assert!(before[data_pos + 5] >= 2, "expected a multilevel v1 B-tree");

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("data", &[60, 1]).unwrap();
        file.resize_dataset("data", &[66, 66]).unwrap();
        file.resize_dataset("empty", &[0]).unwrap();
        file.resize_dataset("empty", &[4]).unwrap();
    }

    let after = std::fs::read(&path).unwrap();
    assert_eq!(before.len(), after.len());
    assert_eq!(&before[..USERBLOCK_SIZE], &after[..USERBLOCK_SIZE]);
    let empty_pos = USERBLOCK_SIZE + usize::try_from(empty_root).unwrap();
    assert_eq!(&after[empty_pos..empty_pos + 8], b"TREE\x01\x00\x00\x00");
    let file = File::open(&path).unwrap();
    let data = file.dataset("alias").unwrap();
    let empty = file.dataset("empty").unwrap();
    assert_eq!(data.addr(), alias_addr);
    assert_eq!(
        data.info().unwrap().layout.chunk_index_addr,
        Some(data_root)
    );
    assert_eq!(
        empty.info().unwrap().layout.chunk_index_addr,
        Some(empty_root)
    );
    assert_eq!(data.num_chunks().unwrap(), 60);
    assert_eq!(empty.num_chunks().unwrap(), 0);
    let mut expected = vec![-7; 66 * 66];
    for row in 0..60 {
        expected[row * 66] = i32::try_from(row * 66).unwrap();
    }
    assert_eq!(data.read::<i32>().unwrap(), expected);
    assert_eq!(empty.read::<i32>().unwrap(), [-7; 4]);
    // Open datasets keep the file open (read-only); libhdf5 refuses a
    // read-write open of a file that is open read-only.
    drop((data, empty, file));

    let mut file = MutableFile::open_rw(&path).unwrap();
    file.write_chunk("data", &[0, 0], &901_i32.to_le_bytes())
        .unwrap();
    file.write_chunk("empty", &[3], &902_i32.to_le_bytes())
        .unwrap();
    drop(file);

    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.len() > after.len());
    assert_eq!(&bytes[..USERBLOCK_SIZE], &before[..USERBLOCK_SIZE]);
    let file = File::open(&path).unwrap();
    assert_eq!(file.eoa(), bytes.len() as u64);
    let data = file.dataset("alias").unwrap();
    assert_eq!(
        data.info().unwrap().layout.chunk_index_addr,
        Some(data_root)
    );
    assert_eq!(data.num_chunks().unwrap(), 60);
    expected[0] = 901;
    assert_eq!(data.read::<i32>().unwrap(), expected);
    let empty = file.dataset("empty").unwrap();
    assert_eq!(
        empty.info().unwrap().layout.chunk_index_addr,
        Some(empty_root)
    );
    assert_eq!(empty.num_chunks().unwrap(), 1);
    assert_eq!(empty.read::<i32>().unwrap(), [-7, -7, -7, 902]);
    assert_h5py_script(
        &path,
        "import numpy as np\n\
         data = f['data']\n\
         assert data.id == f['alias'].id\n\
         assert data.id.get_num_chunks() == 60\n\
         expected = np.full((66, 66), -7)\n\
         expected[:60, 0] = np.arange(60) * 66\n\
         expected[0, 0] = 901\n\
         np.testing.assert_array_equal(data[:], expected)\n\
         assert f['empty'].id.get_num_chunks() == 1\n\
         np.testing.assert_array_equal(f['empty'][:], [-7, -7, -7, 902])",
        "v1 B-tree pruning and writes with a userblock",
    );
}

#[test]
fn test_resize_implicit_matches_hdf5_for_alloc_ifset_and_never_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("implicit_resize.h5");
    let generated = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t

with h5py.File(sys.argv[1], "w", libver=("v110", "v110"), userblock_size=512) as f:
    for policy, mode in [
        ("alloc", h5d.FILL_TIME_ALLOC),
        ("ifset", h5d.FILL_TIME_IFSET),
        ("never", h5d.FILL_TIME_NEVER),
    ]:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2))
        dcpl.set_alloc_time(h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_value(np.array(-7, dtype="<i4"))
        dcpl.set_fill_time(mode)
        for prefix in ("rust", "reference"):
            name = (prefix + "_" + policy).encode()
            space = h5s.create_simple((4, 6), (6, 8))
            dataset = h5py.Dataset(h5d.create(f.id, name, h5t.STD_I32LE, space, dcpl=dcpl))
            dataset[:] = np.arange(24, dtype="<i4").reshape((4, 6))
with h5py.File(sys.argv[1], "r+") as f:
    for policy in ("alloc", "ifset", "never"):
        dataset = f["reference_" + policy]
        dataset.resize((3, 3))
        dataset.resize((5, 7))
with open(sys.argv[1], "rb+") as f:
    f.write(b"implicit resize userblock")
"#,
        )
        .arg(&path)
        .output()
        .expect("run h5py fixture generator");
    assert!(
        generated.status.success(),
        "h5py fixture generation failed: {}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let prefix = std::fs::read(&path).unwrap()[..USERBLOCK_SIZE].to_vec();
    let size = std::fs::metadata(&path).unwrap().len();
    let policies = ["alloc", "ifset", "never"];
    let mut addresses = Vec::new();
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for policy in policies {
            let name = format!("rust_{policy}");
            let layout = file.dataset(&name).unwrap().info().unwrap().layout;
            assert_eq!(layout.chunk_index_type, Some(ChunkIndexType::Implicit));
            addresses.push(layout.chunk_index_addr);
            file.resize_dataset(&name, &[3, 3]).unwrap();
            file.resize_dataset(&name, &[5, 7]).unwrap();
        }
    }

    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
    assert_eq!(&std::fs::read(&path).unwrap()[..USERBLOCK_SIZE], prefix);
    let file = File::open(&path).unwrap();
    for (policy, address) in policies.into_iter().zip(addresses) {
        let data = file.dataset(&format!("rust_{policy}")).unwrap();
        let reference = file.dataset(&format!("reference_{policy}")).unwrap();
        assert_eq!(data.info().unwrap().layout.chunk_index_addr, address);
        assert_eq!(data.shape().unwrap(), [5, 7]);
        let values = data.read::<i32>().unwrap();
        assert_eq!(values, reference.read::<i32>().unwrap(), "{policy}");
        assert_eq!(&values[..4], &[0, 1, 2, -7]);
        assert_eq!(
            &values[4..6],
            if policy == "never" {
                &[4, 5]
            } else {
                &[-7, -7]
            }
        );
    }
    assert_h5py_script(
        &path,
        "import numpy as np\n\
         for mode in ('alloc', 'ifset', 'never'):\n    \
             np.testing.assert_array_equal(f['rust_' + mode][:], f['reference_' + mode][:])",
        "implicit resize across allocation fill policies",
    );
}

#[test]
fn test_resize_grow_uses_chunked_fill_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_grow_fill.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[5])
            .chunk(&[5])
            .resizable()
            .fill_properties(1, 2)
            .fill_value::<i32>(-7)
            .write::<i32>(&(0..5).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[10]).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, -7, -7, -7, -7, -7]);
    }

    assert_h5dump_dataset_read(&path, "data", "resized fill-value growth file");
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (10,)\n\
         assert d.chunks == (5,)\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4, -7, -7, -7, -7, -7]",
        "resized fill-value growth file",
    );
}

#[test]
fn test_write_chunk_replaces_existing_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_chunk.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[10])
            .chunk(&[5])
            .resizable()
            .write::<i32>(&(0..10).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (100..105).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[5], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, 100, 101, 102, 103, 104]);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "simple replaced chunk file");
    assert_h5py_script(
        &path,
        "d = f['data']\n\
         assert d.shape == (10,)\n\
         assert d.maxshape == (None,)\n\
         assert d.chunks == (5,)\n\
         assert d.dtype.kind == 'i'\n\
         assert d.dtype.itemsize == 4\n\
         assert d[:].tolist() == [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]",
        "simple replaced chunk file",
    );
}

#[test]
fn test_write_chunk_splits_full_v1_btree_leaf() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split_full_v1_btree_leaf.h5");
    std::fs::copy("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path).unwrap();

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
        assert_eq!(ds.info().unwrap().layout.chunk_index_type, None);
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(&vals[..320], &(0..320).collect::<Vec<_>>());
        assert_eq!(&vals[320..325], &[-1; 5]);
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (320..325).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v1_full_leaf_gap", &[320], bytes)
            .unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, (0..325).collect::<Vec<_>>());
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "btree_v1_full_leaf_gap", "split v1 B-tree file");
    assert_h5py_script(
        &path,
        "x = f['btree_v1_full_leaf_gap']\n\
         assert x.shape == (325,)\n\
         assert list(x[:]) == list(range(325))",
        "split v1 B-tree file",
    );
}

#[test]
fn test_write_chunk_rejects_out_of_extent_v1_btree_without_appending() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reject_out_of_extent_v1_btree.h5");
    std::fs::copy("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path).unwrap();
    let before = std::fs::read(&path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (325..330).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        let err = mf
            .write_chunk("btree_v1_full_leaf_gap", &[325], bytes)
            .expect_err("out-of-extent v1 B-tree chunk should be rejected");
        assert!(err.to_string().contains("outside dataset extent"));
    }

    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn test_write_chunk_updates_v0_userblock_v1_btree_without_corrupting_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("userblock_split_full_v1_btree_leaf.h5");
    copy_v0_fixture_with_userblock("tests/data/hdf5_ref/v1_btree_full_leaf_gap.h5", &path);
    let before = std::fs::read(&path).unwrap();
    let prefix = before[..USERBLOCK_SIZE].to_vec();

    {
        let f = File::open(&path).unwrap();
        assert_eq!(f.userblock(), 512);
        let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(&vals[..320], &(0..320).collect::<Vec<_>>());
        assert_eq!(&vals[320..325], &[-1; 5]);
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (320..325).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v1_full_leaf_gap", &[320], bytes)
            .unwrap();
    }

    let after = std::fs::read(&path).unwrap();
    assert_eq!(&after[..USERBLOCK_SIZE], prefix.as_slice());
    {
        let f = File::open(&path).unwrap();
        assert_eq!(f.userblock(), 512);
        let ds = f.dataset("btree_v1_full_leaf_gap").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, (0..325).collect::<Vec<_>>());
    }
    assert_eoa_matches_file_len(&path);
}

#[test]
fn test_resize_then_write_appended_extensible_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_extensible_array_chunks.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[320])
            .chunk(&[5])
            .resizable()
            .write::<i32>(&(0..320).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[325]).unwrap();
        let chunk: Vec<i32> = (320..325).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[320], bytes).unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("data", &[330]).unwrap();
        let chunk: Vec<i32> = (325..330).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[325], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, (0..330).collect::<Vec<_>>());
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "writer-created extensible-array append file");
    assert_h5py_script(
        &path,
        "x = f['data']\n\
         assert x.shape == (330,)\n\
         assert x.chunks == (5,)\n\
         assert list(x[:]) == list(range(330))",
        "writer-created extensible-array append file",
    );
}

#[test]
fn test_write_chunk_replaces_existing_v4_fixed_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_v4_fixed_array.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_fixed_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (1000..1010).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("fixed_array", &[0], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("fixed_array").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<i32> = (0..100).collect();
        expected[..10].copy_from_slice(&(1000..1010).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }
    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "fixed_array", "replaced fixed-array file");
    assert_h5py_script(
        &path,
        "x = f['fixed_array'][:]\n\
         assert len(x) == 100\n\
         assert list(x[:10]) == list(range(1000, 1010))\n\
         assert list(x[10:13]) == [10, 11, 12]\n\
         assert int(x[-1]) == 99",
        "replaced fixed-array file",
    );
}

#[test]
fn test_write_chunk_uses_reference_array_slot_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_multidim_array_chunks.h5");
    let fixture = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"import sys
import h5py
import numpy as np

values = np.arange(16, dtype="<i4").reshape((4, 4))
with h5py.File(sys.argv[1], "w", libver="latest") as f:
    f.create_dataset("fixed", data=values, chunks=(2, 2), maxshape=(4, 8))
    f.create_dataset("extensible_stride", data=values, chunks=(2, 2), maxshape=(None, 8))
    f.create_dataset("extensible_axis", data=values, chunks=(2, 2), maxshape=(4, None))
"#,
        )
        .arg(&path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py fixture creation failed: {stderr}");
    }

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        let replacement = [100_i32.to_le_bytes(); 4].concat();
        for (name, index_type, coords) in [
            ("fixed", ChunkIndexType::FixedArray, [2, 0]),
            ("extensible_stride", ChunkIndexType::ExtensibleArray, [2, 0]),
            ("extensible_axis", ChunkIndexType::ExtensibleArray, [0, 2]),
        ] {
            let info = file.dataset(name).unwrap().info().unwrap();
            assert_eq!(info.layout.chunk_index_type, Some(index_type));
            file.write_chunk(name, &coords, &replacement).unwrap();
        }
    }
    assert_eoa_matches_file_len(&path);
    assert_h5py_script(
        &path,
        "import numpy as np\n\
         lower_left = np.arange(16).reshape((4, 4))\n\
         lower_left[2:4, 0:2] = 100\n\
         upper_right = np.arange(16).reshape((4, 4))\n\
         upper_right[0:2, 2:4] = 100\n\
         np.testing.assert_array_equal(f['fixed'][:], lower_left)\n\
         np.testing.assert_array_equal(f['extensible_stride'][:], lower_left)\n\
         np.testing.assert_array_equal(f['extensible_axis'][:], upper_right)",
        "multidimensional array index chunk replacement",
    );
}

#[test]
fn test_array_index_shrink_prunes_whole_chunks_before_regrow() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prune_array_index_chunks.h5");
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w", libver="latest") as f:
    for name, cols, maxshape in [("fixed", 2060, (4, 2080)),
                                ("extensible", 300, (4, None))]:
        values = np.arange(4 * cols, dtype="<i4").reshape((4, cols))
        f.create_dataset(name, data=values, chunks=(2, 2), maxshape=maxshape,
                         compression="gzip", fillvalue=-7)
"#,
        )
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py fixture creation failed: {stderr}");
    }

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for (name, cols, index) in [
            ("fixed", 2060, ChunkIndexType::FixedArray),
            ("extensible", 300, ChunkIndexType::ExtensibleArray),
        ] {
            assert_eq!(
                file.dataset(name)
                    .unwrap()
                    .info()
                    .unwrap()
                    .layout
                    .chunk_index_type,
                Some(index)
            );
            file.resize_dataset(name, &[2, 8]).unwrap();
            file.resize_dataset(name, &[4, cols]).unwrap();
            let dataset = file.dataset(name).unwrap();
            let actual = dataset.read::<i32>().unwrap();
            let cols = cols as usize;
            let mut expected = vec![-7; 4 * cols];
            for idx in 0..8 {
                expected[idx] = idx as i32;
                expected[cols + idx] = (cols + idx) as i32;
            }
            assert_eq!(actual, expected, "{name}");
            let mut chunks = Vec::new();
            dataset.chunk_infos_into(&mut chunks).unwrap();
            assert_eq!(chunks.len(), 4, "{name}");
        }
    }

    assert_h5py_script(
        &path,
        r#"import numpy as np
for name in ['fixed', 'extensible']:
    dataset = f[name]
    expected = np.arange(dataset.size).reshape(dataset.shape)
    expected[2:, :] = -7
    expected[:, 8:] = -7
    np.testing.assert_array_equal(dataset[:], expected)"#,
        "array indexes after shrink and regrow",
    );
}

#[test]
fn test_fixed_max_shape_shrinks_and_regrows_trailing_dimension() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_fixed_array_fixed_max.h5");
    {
        // libhdf5 always stores maximum dimensions (equal to the dimensions
        // when none are given), so growing past 6 needs an explicit maximum.
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("data")
            .shape(&[4, 6])
            .max_shape(&[4, 8])
            .chunk(&[2, 2])
            .deflate(1)
            .fill_value(-7_i32)
            .write(&(0..24_i32).collect::<Vec<_>>())
            .unwrap();
        file.flush().unwrap();
    }

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        let info = file.dataset("data").unwrap().info().unwrap();
        assert_eq!(
            info.layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        assert_eq!(info.dataspace.max_dims, Some(vec![4, 8]));
        file.resize_dataset("data", &[4, 4]).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read::<i32>().unwrap(),
            [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21]
        );
    }
    assert_h5py_script(
        &path,
        "assert f['data'][:].tolist() == [[0, 1, 2, 3], [6, 7, 8, 9], [12, 13, 14, 15], [18, 19, 20, 21]]",
        "fixed array with fixed maximum dimensions after shrink",
    );

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("data", &[4, 8]).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read::<i32>().unwrap(),
            [
                0, 1, 2, 3, -7, -7, -7, -7, 6, 7, 8, 9, -7, -7, -7, -7, 12, 13, 14, 15, -7, -7, -7,
                -7, 18, 19, 20, 21, -7, -7, -7, -7
            ]
        );
    }
    assert_h5py_script(
        &path,
        r#"d = f['data']
assert d[:, :4].tolist() == [[0, 1, 2, 3], [6, 7, 8, 9], [12, 13, 14, 15], [18, 19, 20, 21]]
assert (d[:, 4:] == -7).all()"#,
        "fixed array with fixed maximum dimensions after growth",
    );

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("data", &[4, 0]).unwrap();
        assert!(file
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap()
            .is_empty());
        file.resize_dataset("data", &[4, 6]).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read::<i32>().unwrap(),
            [-7; 24]
        );
        let chunk = [100_i32.to_le_bytes(); 4].concat();
        file.write_chunk("data", &[2, 4], &chunk).unwrap();
    }
    assert_eoa_matches_file_len(&path);
    assert_h5py_script(
        &path,
        r#"d = f['data']
assert d[:2, :].tolist() == [[-7] * 6] * 2
assert d[2:, :].tolist() == [[-7, -7, -7, -7, 100, 100]] * 2"#,
        "fixed array after shrinking an axis to zero, regrowing and writing",
    );
}

#[test]
fn test_write_chunk_replaces_paged_v4_fixed_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_paged_v4_fixed_array.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_fixed_array_paged_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk = [900_123i32];
        let bytes = unsafe {
            std::slice::from_raw_parts(chunk.as_ptr() as *const u8, std::mem::size_of_val(&chunk))
        };
        mf.write_chunk("fixed_array_paged", &[2048], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("fixed_array_paged").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals[2047], 2047);
        assert_eq!(vals[2048], 900_123);
        assert_eq!(vals[2049], 2049);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "fixed_array_paged",
        "replaced paged fixed-array file",
    );
    assert_h5py_script(
        &path,
        "x = f['fixed_array_paged']\n\
         assert int(x[2047]) == 2047\n\
         assert int(x[2048]) == 900123\n\
         assert int(x[2049]) == 2049",
        "replaced paged fixed-array file",
    );
}

#[test]
fn test_write_chunk_replaces_paged_v4_fixed_array_partial_final_page() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("replace_paged_v4_fixed_array_partial_final_page.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        let data: Vec<i32> = (0..4105).collect();
        wf.new_dataset_builder("data")
            .shape(&[4105])
            .chunk(&[1])
            .write::<i32>(&data)
            .unwrap();
        wf.close().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk = [910_405i32];
        let bytes = unsafe {
            std::slice::from_raw_parts(chunk.as_ptr() as *const u8, std::mem::size_of_val(&chunk))
        };
        mf.write_chunk("data", &[4104], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray)
        );
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals[4102], 4102);
        assert_eq!(vals[4103], 4103);
        assert_eq!(vals[4104], 910_405);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "data",
        "replaced paged fixed-array partial final page file",
    );
    assert_h5py_script(
        &path,
        "x = f['data']\n\
         assert x.shape == (4105,)\n\
         assert x.chunks == (1,)\n\
         assert int(x[4102]) == 4102\n\
         assert int(x[4103]) == 4103\n\
         assert int(x[4104]) == 910405",
        "replaced paged fixed-array partial final page file",
    );
}

#[test]
fn test_write_chunk_replaces_existing_v4_extensible_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_v4_extensible_array.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<f64> = (1000..1020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[20], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<f64> = (0..80).map(|value| value as f64).collect();
        expected[20..40]
            .copy_from_slice(&(1000..1020).map(|value| value as f64).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "extensible_array", "replaced extensible-array file");
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (80,)\n\
         assert abs(float(x[19]) - 19.0) < 1e-12\n\
         assert abs(float(x[20]) - 1000.0) < 1e-12\n\
         assert abs(float(x[39]) - 1019.0) < 1e-12\n\
         assert abs(float(x[40]) - 40.0) < 1e-12",
        "replaced extensible-array file",
    );
}

#[test]
fn test_write_chunk_replaces_existing_v4_btree2_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_v4_btree2.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_btree2_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (1000..1016).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v2", &[4, 0], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v2").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<i32> = (0..64).collect();
        for row in 0..4 {
            let src = row * 4;
            let dst = (4 + row) * 8;
            expected[dst..dst + 4]
                .copy_from_slice(&(1000 + src as i32..1004 + src as i32).collect::<Vec<_>>());
        }
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "btree_v2", "replaced v2 B-tree file");
    assert_h5py_script(
        &path,
        "x = f['btree_v2']\n\
         assert x.shape == (8, 8)\n\
         assert list(x[4, 0:4]) == [1000, 1001, 1002, 1003]\n\
         assert list(x[7, 0:4]) == [1012, 1013, 1014, 1015]\n\
         assert int(x[7, 7]) == 63",
        "replaced v2 B-tree file",
    );
}

#[test]
fn test_write_chunk_rejects_out_of_extent_v4_btree2_without_appending() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reject_out_of_extent_v4_btree2.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_btree2_chunks.h5", &path).unwrap();
    let before = std::fs::read(&path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (1000..1016).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        let err = mf
            .write_chunk("btree_v2", &[8, 0], bytes)
            .expect_err("out-of-extent v2 B-tree chunk should be rejected");
        assert!(err.to_string().contains("outside dataset extent"));
    }

    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn test_write_chunk_replaces_existing_deep_v4_btree2_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_deep_v4_btree2.h5");
    std::fs::copy(
        "tests/data/hdf5_ref/v4_btree2_deep_internal_chunks.h5",
        &path,
    )
    .unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk = [900_123i32];
        let bytes = unsafe {
            std::slice::from_raw_parts(chunk.as_ptr() as *const u8, std::mem::size_of_val(&chunk))
        };
        mf.write_chunk("btree_v2_deep_internal", &[0, 0], bytes)
            .unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v2_deep_internal").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals.len(), 160 * 160);
        assert_eq!(vals[0], 900_123);
        assert_eq!(vals[1], 1);
        assert_eq!(vals[159], 159);
        assert_eq!(vals[160], 160);
        assert_eq!(vals[25_599], 25_599);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "btree_v2_deep_internal",
        "replaced deep v2 B-tree file",
    );
    assert_h5py_script(
        &path,
        "x = f['btree_v2_deep_internal']\n\
         assert x.shape == (160, 160)\n\
         assert int(x[0, 0]) == 900123\n\
         assert int(x[0, 1]) == 1\n\
         assert int(x[1, 0]) == 160\n\
         assert int(x[159, 159]) == 25599",
        "replaced deep v2 B-tree file",
    );
}

#[test]
fn test_resize_then_write_appended_v4_btree2_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_v4_btree2.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_btree2_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("btree_v2", &[12, 8]).unwrap();
        let chunk: Vec<i32> = (64..80).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("btree_v2", &[8, 0], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("btree_v2").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals.len(), 96);
        assert_eq!(&vals[..64], &(0..64).collect::<Vec<_>>());
        assert_eq!(&vals[64..68], &[64, 65, 66, 67]);
        assert_eq!(&vals[72..76], &[68, 69, 70, 71]);
        assert_eq!(&vals[80..84], &[72, 73, 74, 75]);
        assert_eq!(&vals[88..92], &[76, 77, 78, 79]);
        for idx in (68..72).chain(76..80).chain(84..88).chain(92..96) {
            assert_eq!(vals[idx], 0);
        }
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "btree_v2", "appended v2 B-tree file");
    assert_h5py_script(
        &path,
        "x = f['btree_v2']\n\
         assert x.shape == (12, 8)\n\
         assert x.maxshape == (None, None)\n\
         assert x.chunks == (4, 4)\n\
         assert x.dtype.kind == 'i'\n\
         assert x.dtype.itemsize == 4\n\
         assert list(x[:8, :].reshape(-1)) == list(range(64))\n\
         assert list(x[8:, 0:4].reshape(-1)) == list(range(64, 80))\n\
         assert list(x[8:, 4:8].reshape(-1)) == [0] * 16",
        "appended v2 B-tree file",
    );
}

#[test]
fn test_resize_then_write_appended_v4_extensible_array_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_v4_extensible_array.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[100]).unwrap();
        let chunk: Vec<f64> = (80..100).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[80], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let expected: Vec<f64> = (0..100).map(|value| value as f64).collect();
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "extensible_array", "appended extensible-array file");
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (100,)\n\
         assert x.maxshape == (None,)\n\
         assert x.chunks == (20,)\n\
         assert x.dtype.kind == 'f'\n\
         assert x.dtype.itemsize == 8\n\
         assert list(x[:]) == [float(i) for i in range(100)]",
        "appended extensible-array file",
    );
}

#[test]
fn test_resize_then_write_non_next_v4_extensible_array_data_block_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("non_next_v4_extensible_array_data_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[120]).unwrap();
        let chunk: Vec<f64> = (1000..1020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[100], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(
            &vals[..80],
            &(0..80).map(|value| value as f64).collect::<Vec<_>>()
        );
        assert_eq!(&vals[80..100], &[0.0; 20]);
        assert_eq!(
            &vals[100..120],
            &(1000..1020).map(|value| value as f64).collect::<Vec<_>>()
        );
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "non-next extensible-array data-block file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (120,)\n\
         assert x.maxshape == (None,)\n\
         assert x.chunks == (20,)\n\
         assert x.dtype.kind == 'f'\n\
         assert x.dtype.itemsize == 8\n\
         assert list(x[:80]) == [float(i) for i in range(80)]\n\
         assert list(x[80:100]) == [0.0] * 20\n\
         assert list(x[100:120]) == [float(i) for i in range(1000, 1020)]",
        "non-next extensible-array data-block file",
    );
}

#[test]
fn test_write_chunk_replaces_appended_v4_extensible_array_data_block_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("replace_appended_v4_extensible_array_data_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[120]).unwrap();
        for chunk_start in [80, 100] {
            let chunk: Vec<f64> = (chunk_start..chunk_start + 20)
                .map(|value| value as f64)
                .collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    chunk.as_ptr() as *const u8,
                    chunk.len() * std::mem::size_of::<f64>(),
                )
            };
            mf.write_chunk("extensible_array", &[chunk_start as u64], bytes)
                .unwrap();
        }
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<f64> = (2000..2020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[100], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<f64> = (0..120).map(|value| value as f64).collect();
        expected[100..120]
            .copy_from_slice(&(2000..2020).map(|value| value as f64).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "replaced appended extensible-array file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (120,)\n\
         assert x.maxshape == (None,)\n\
         assert x.chunks == (20,)\n\
         assert x.dtype.kind == 'f'\n\
         assert x.dtype.itemsize == 8\n\
         assert list(x[:100]) == [float(i) for i in range(100)]\n\
         assert list(x[100:120]) == [float(i) for i in range(2000, 2020)]",
        "replaced appended extensible-array file",
    );
}

#[test]
fn test_write_chunk_replaces_later_v4_extensible_array_index_data_block_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("replace_later_v4_extensible_array_data_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[220]).unwrap();
        for chunk_start in (80..220).step_by(20) {
            let chunk: Vec<f64> = (chunk_start..chunk_start + 20)
                .map(|value| value as f64)
                .collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    chunk.as_ptr() as *const u8,
                    chunk.len() * std::mem::size_of::<f64>(),
                )
            };
            mf.write_chunk("extensible_array", &[chunk_start as u64], bytes)
                .unwrap();
        }
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<f64> = (3000..3020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[180], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<f64> = (0..220).map(|value| value as f64).collect();
        expected[180..200]
            .copy_from_slice(&(3000..3020).map(|value| value as f64).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "replaced later extensible-array data-block file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (220,)\n\
         assert list(x[:180]) == [float(i) for i in range(180)]\n\
         assert list(x[180:200]) == [float(i) for i in range(3000, 3020)]\n\
         assert list(x[200:220]) == [float(i) for i in range(200, 220)]",
        "replaced later extensible-array data-block file",
    );
}

#[test]
fn test_resize_then_write_v4_extensible_array_into_super_block() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_v4_extensible_array_super_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[4_900]).unwrap();
        for chunk_start in (80..4_900).step_by(20) {
            let chunk: Vec<f64> = (chunk_start..chunk_start + 20)
                .map(|value| value as f64)
                .collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    chunk.as_ptr() as *const u8,
                    chunk.len() * std::mem::size_of::<f64>(),
                )
            };
            mf.write_chunk("extensible_array", &[chunk_start as u64], bytes)
                .unwrap();
        }
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let expected: Vec<f64> = (0..4_900).map(|value| value as f64).collect();
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "super-block extensible-array append file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (4900,)\n\
         assert x.maxshape == (None,)\n\
         assert x.chunks == (20,)\n\
         assert x.dtype.kind == 'f'\n\
         assert x.dtype.itemsize == 8\n\
         assert x[0:5].tolist() == [float(i) for i in range(5)]\n\
         assert x[78:83].tolist() == [float(i) for i in range(78, 83)]\n\
         assert x[4880:4900].tolist() == [float(i) for i in range(4880, 4900)]",
        "super-block extensible-array append file",
    );
}

#[test]
fn test_resize_then_write_sparse_v4_extensible_array_super_block_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse_v4_extensible_array_super_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[4_920]).unwrap();
        let chunk: Vec<f64> = (9_000..9_020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[4_900], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(
            &vals[..80],
            &(0..80).map(|value| value as f64).collect::<Vec<_>>()
        );
        assert!(vals[80..4_900].iter().all(|&value| value == 0.0));
        assert_eq!(
            &vals[4_900..4_920],
            &(9_000..9_020).map(|value| value as f64).collect::<Vec<_>>()
        );
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "sparse super-block extensible-array file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array'][:]\n\
         assert len(x) == 4920\n\
         assert list(x[:3]) == [0.0, 1.0, 2.0]\n\
         assert (x[80:4900] == 0.0).all()\n\
         assert list(x[4900:4920]) == [float(v) for v in range(9000, 9020)]",
        "sparse super-block extensible-array file",
    );
}

#[test]
fn test_write_chunk_replaces_paged_v4_extensible_array_super_block_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join("replace_paged_v4_extensible_array_super_block.h5");
    std::fs::copy("tests/data/hdf5_ref/v4_extensible_array_chunks.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        mf.resize_dataset("extensible_array", &[4_900]).unwrap();
        for chunk_start in (80..4_900).step_by(20) {
            let chunk: Vec<f64> = (chunk_start..chunk_start + 20)
                .map(|value| value as f64)
                .collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    chunk.as_ptr() as *const u8,
                    chunk.len() * std::mem::size_of::<f64>(),
                )
            };
            mf.write_chunk("extensible_array", &[chunk_start as u64], bytes)
                .unwrap();
        }
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<f64> = (9_000..9_020).map(|value| value as f64).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f64>(),
            )
        };
        mf.write_chunk("extensible_array", &[4_880], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("extensible_array").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<f64> = (0..4_900).map(|value| value as f64).collect();
        expected[4_880..4_900]
            .copy_from_slice(&(9_000..9_020).map(|value| value as f64).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(
        &path,
        "extensible_array",
        "replaced paged extensible-array super-block file",
    );
    assert_h5py_script(
        &path,
        "x = f['extensible_array']\n\
         assert x.shape == (4900,)\n\
         assert abs(float(x[4879]) - 4879.0) < 1e-9\n\
         assert list(x[4880:4900]) == [float(v) for v in range(9000, 9020)]",
        "replaced paged extensible-array super-block file",
    );
}

#[test]
fn test_write_chunk_replaces_filtered_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_filtered_chunk.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[20])
            .chunk(&[5])
            .shuffle()
            .deflate(4)
            .write::<i32>(&(0..20).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<i32> = (1000..1005).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<i32>(),
            )
        };
        mf.write_chunk("data", &[5], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("data").unwrap();
        let mut vals = vec![0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<i32> = (0..20).collect();
        expected[5..10].copy_from_slice(&(1000..1005).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "data", "replaced shuffle-deflate chunk file");
    assert_h5py_script(
        &path,
        "x = f['data']\n\
         assert x.shape == (20,)\n\
         assert x.chunks == (5,)\n\
         assert x.compression == 'gzip'\n\
         assert x.compression_opts == 4\n\
         assert x.shuffle\n\
         assert x.dtype.kind == 'i'\n\
         assert x.dtype.itemsize == 4\n\
         assert list(x[:]) == list(range(5)) + list(range(1000, 1005)) + list(range(10, 20))",
        "replaced shuffle-deflate chunk file",
    );
}

#[test]
fn test_write_chunk_replaces_fletcher32_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_fletcher32_chunk.h5");
    std::fs::copy("tests/data/hdf5_ref/layouts_and_filters.h5", &path).unwrap();

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let chunk: Vec<f32> = (1000..1025).map(|value| value as f32).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                chunk.as_ptr() as *const u8,
                chunk.len() * std::mem::size_of::<f32>(),
            )
        };
        mf.write_chunk("chunked_fletcher", &[25], bytes).unwrap();
    }

    {
        let f = File::open(&path).unwrap();
        let ds = f.dataset("chunked_fletcher").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        let mut expected: Vec<f32> = (0..100).map(|value| value as f32).collect();
        expected[25..50]
            .copy_from_slice(&(1000..1025).map(|value| value as f32).collect::<Vec<_>>());
        assert_eq!(vals, expected);
    }

    assert_eoa_matches_file_len(&path);
    assert_h5dump_dataset_read(&path, "chunked_fletcher", "replaced fletcher32 chunk file");
    assert_h5py_script(
        &path,
        "x = f['chunked_fletcher']\n\
         assert x.shape == (100,)\n\
         assert x.chunks == (25,)\n\
         assert x.fletcher32 is True\n\
         assert list(x[:25]) == [float(i) for i in range(25)]\n\
         assert list(x[25:50]) == [float(i) for i in range(1000, 1025)]\n\
         assert list(x[50:]) == [float(i) for i in range(50, 100)]",
        "replaced fletcher32 chunk file",
    );
}

#[test]
fn test_resize_non_chunked_fails() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_nonchunked.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("contiguous")
            .write::<f64>(&[1.0, 2.0, 3.0])
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        let result = mf.resize_dataset("contiguous", &[5]);
        assert!(result.is_err());
    }
}

#[test]
fn test_resize_wrong_ndims_fails() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_wrongdims.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("data")
            .shape(&[10])
            .chunk(&[5])
            .resizable()
            .write::<i32>(&(0..10).collect::<Vec<_>>())
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mut mf = MutableFile::open_rw(&path).unwrap();
        // Try 2D resize on 1D dataset
        let result = mf.resize_dataset("data", &[5, 2]);
        assert!(result.is_err());
    }
}

#[test]
fn test_mutable_file_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mutable_read.h5");

    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("values")
            .write::<f32>(&[1.0, 2.0, 3.0])
            .unwrap();
        wf.flush().unwrap();
    }

    {
        let mf = MutableFile::open_rw(&path).unwrap();
        let mut names = Vec::new();
        mf.visit_member_names(|name| {
            names.push(name.to_string());
            Ok(())
        })
        .unwrap();
        assert!(names.contains(&"values".to_string()));

        let ds = mf.dataset("values").unwrap();
        let mut vals = vec![0.0; ds.size().unwrap() as usize];
        dataset_read_into(&ds, &mut vals).unwrap();
        assert_eq!(vals, vec![1.0, 2.0, 3.0]);
    }
}
