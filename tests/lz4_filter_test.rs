#![cfg(feature = "lz4")]

use hdf5_pure_rust::filters::{apply_pipeline_reverse, apply_pipeline_reverse_with_mask_into};
use hdf5_pure_rust::File;

#[test]
fn decodes_framed_blocks_and_legacy_lz4_payloads() {
    let first = [7; 64];
    let second = [2, 3, 5, 7, 11];
    let compressed = lz4_flex::block::compress(&first);
    let mut framed = Vec::new();
    framed.extend_from_slice(&69_u64.to_be_bytes());
    framed.extend_from_slice(&64_u32.to_be_bytes());
    framed.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
    framed.extend_from_slice(&compressed);
    framed.extend_from_slice(&5_u32.to_be_bytes());
    framed.extend_from_slice(&second);

    let mut decoded = Vec::new();
    hdf5_pure_rust::filters::lz4::decompress_into(&framed, None, &mut decoded).unwrap();
    assert_eq!(decoded, [first.as_slice(), second.as_slice()].concat());

    for data in [compressed, lz4_flex::block::compress_prepend_size(&first)] {
        hdf5_pure_rust::filters::lz4::decompress_into(&data, Some(first.len()), &mut decoded)
            .unwrap();
        assert_eq!(decoded, first);
    }
}

#[test]
fn reads_native_lz4_blocks_and_checksum_pipeline() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("lz4.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import hdf5plugin
import numpy as np

values = np.concatenate((np.zeros(64, dtype='u1'), np.arange(86, dtype='u1')))
with h5py.File(sys.argv[1], 'w') as f:
    space = h5py.h5s.create_simple(values.shape)
    for name in (b'lz4', b'fletcher_lz4'):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk(values.shape)
        if name == b'fletcher_lz4':
            dcpl.set_fletcher32()
        dcpl.set_filter(32004, h5py.h5z.FLAG_OPTIONAL, (64,))
        d = h5py.Dataset(h5py.h5d.create(f.id, name, h5py.h5t.STD_U8LE, space, dcpl=dcpl))
        d[:] = values
        mask, raw = d.id.read_direct_chunk((0,))
        assert mask == 0
        assert int.from_bytes(raw[8:12], 'big') == 64
        first_length = int.from_bytes(raw[12:16], 'big')
        assert first_length < 64
        assert int.from_bytes(raw[16 + first_length:20 + first_length], 'big') == 64
with h5py.File(sys.argv[1], 'r') as f:
    for d in f.values():
        np.testing.assert_array_equal(d[:], values)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if ["h5py", "hdf5plugin", "numpy"]
            .iter()
            .any(|module| stderr.contains(&format!("No module named '{module}'")))
        {
            return;
        }
        panic!("native LZ4 fixture creation failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    let image = std::fs::read(&path).unwrap();
    let expected = [vec![0; 64], (0..86).collect()].concat();
    for name in ["lz4", "fletcher_lz4"] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<u8>().unwrap(), expected);
        let mut selected = [0; 18];
        dataset.read_slice_into(60..78, &mut selected).unwrap();
        assert_eq!(selected, expected[60..78]);

        let chunk = dataset.chunk_info(0).unwrap();
        let start = usize::try_from(chunk.addr).unwrap();
        let end = start + usize::try_from(chunk.size).unwrap();
        let pipeline = dataset.info().unwrap().filter_pipeline.unwrap();
        let raw = &image[start..end];
        assert_eq!(apply_pipeline_reverse(raw, &pipeline, 1).unwrap(), expected);
        let mut decoded = Vec::new();
        apply_pipeline_reverse_with_mask_into(raw, &pipeline, 1, 0, &mut decoded).unwrap();
        assert_eq!(decoded, expected);
    }
}
