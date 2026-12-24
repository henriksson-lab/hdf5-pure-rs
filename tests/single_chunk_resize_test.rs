use std::fs;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::engine::writer::{DatasetSpec, DtypeSpec, FillValueSpec, HdfFileWriter};
use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile, WritableFile};

fn assert_h5py_values(path: &Path, shape: &str, values: &str) {
    let output = Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import h5py, sys\n\
             with h5py.File(sys.argv[1]) as f:\n    \
             for name in ('raw', 'filtered'):\n        \
             assert f[name].shape == {shape}\n        \
             assert f[name].id.get_num_chunks() == 1\n        \
             assert f[name][:].ravel().tolist() == {values}"
        ))
        .arg(path)
        .output();
    if let Ok(output) = output {
        assert!(
            output.status.success(),
            "h5py rejected a resized single-chunk layout: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn single_chunk_resize_rejects_growth_past_physical_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single_chunk_capacity.h5");
    {
        let mut file = WritableFile::create(&path).unwrap();
        file.new_dataset_builder("data")
            .shape(&[4])
            .chunk(&[4])
            .write::<i32>(&[1, 2, 3, 4])
            .unwrap();
        file.flush().unwrap();
    }
    let dataset = File::open(&path).unwrap().dataset("data").unwrap();
    let info = dataset.info().unwrap();
    assert_eq!(
        info.layout.chunk_index_type,
        Some(ChunkIndexType::SingleChunk)
    );
    // libhdf5 stores maximum = current dimensions when none are given
    // (H5S_set_extent_simple), so growth is refused by the maximum check
    // (H5S_set_extent, H5S.c:1775-1780) before the single-chunk capacity.
    assert_eq!(info.dataspace.max_dims, Some(vec![4]));
    // Open datasets keep the file open (read-only); libhdf5 refuses a
    // read-write open of a file that is open read-only.
    drop(dataset);

    let original = fs::read(&path).unwrap();
    let mut file = MutableFile::open_rw(&path).unwrap();
    let err = file.resize_dataset("data", &[5]).unwrap_err();
    assert!(err.to_string().contains("exceeds max"), "{err}");
    assert_eq!(fs::read(&path).unwrap(), original);
}

#[test]
fn single_chunk_shrink_clears_discarded_elements() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single_chunk_resize.h5");
    let data: Vec<u8> = (1..=12i32).flat_map(i32::to_le_bytes).collect();
    let fill = (-7i32).to_le_bytes();
    let shape = [3, 4];

    let mut writer = HdfFileWriter::new(fs::File::create(&path).unwrap());
    writer.begin().unwrap();
    writer.create_root_group().unwrap();
    for (name, compression) in [("raw", None), ("filtered", Some(3))] {
        writer
            .create_chunked_dataset_with_filters_and_fill(
                "/",
                &DatasetSpec {
                    name,
                    shape: &shape,
                    max_shape: Some(&shape),
                    dtype: DtypeSpec::I32,
                    data: &data,
                },
                &shape,
                compression,
                compression.is_some(),
                compression.is_some(),
                Some(FillValueSpec::with_value(1, 2, &fill)),
            )
            .unwrap();
    }
    writer.finalize().unwrap();
    drop(writer);

    let names = ["raw", "filtered"];
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in names {
            assert_eq!(
                file.dataset(name)
                    .unwrap()
                    .info()
                    .unwrap()
                    .layout
                    .chunk_index_type,
                Some(ChunkIndexType::SingleChunk)
            );
            file.resize_dataset(name, &[3, 2]).unwrap();
            let dataset = file.dataset(name).unwrap();
            let mut out = [0i32; 6];
            dataset.read_into(&mut out).unwrap();
            assert_eq!(out, [1, 2, 5, 6, 9, 10]);

            file.resize_dataset(name, &[2, 4]).unwrap();
            assert_eq!(
                file.dataset(name).unwrap().read::<i32>().unwrap(),
                [1, 2, -7, -7, 5, 6, -7, -7]
            );
            file.resize_dataset(name, &[3, 4]).unwrap();
        }
    }
    assert_h5py_values(
        &path,
        "(3, 4)",
        "[1, 2, -7, -7, 5, 6, -7, -7, -7, -7, -7, -7]",
    );

    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for name in names {
            file.resize_dataset(name, &[0, 4]).unwrap();
            assert_eq!(file.dataset(name).unwrap().num_chunks().unwrap(), 0);
            file.resize_dataset(name, &[3, 4]).unwrap();
        }
    }
    let file = File::open(&path).unwrap();
    for name in names {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.num_chunks().unwrap(), 1);
        assert_eq!(dataset.read::<i32>().unwrap(), [-7; 12]);
    }
    assert_h5py_values(&path, "(3, 4)", "[-7] * 12");
}
