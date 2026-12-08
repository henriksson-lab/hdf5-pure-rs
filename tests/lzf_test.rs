use hdf5_pure_rust::filters::{
    apply_pipeline_reverse, apply_pipeline_reverse_with_mask_expected,
    apply_pipeline_reverse_with_mask_expected_into, apply_pipeline_reverse_with_mask_into,
};
use hdf5_pure_rust::format::messages::filter_pipeline::{FilterDesc, FilterPipelineMessage};
use hdf5_pure_rust::File;

#[test]
fn lzf_metadata_free_and_legacy_size_decode_via_both_pipeline_paths() {
    let compressed = [4, b'H', b'e', b'l', b'l', b'o'];
    for client_data in [vec![], vec![5]] {
        let pipeline = FilterPipelineMessage {
            version: 2,
            filters: vec![FilterDesc {
                id: 32000,
                name: Some("lzf".into()),
                flags: 1,
                client_data,
            }],
        };
        assert_eq!(
            apply_pipeline_reverse(&compressed, &pipeline, 1).unwrap(),
            b"Hello",
        );
        let mut output = vec![255; 32];
        apply_pipeline_reverse_with_mask_into(&compressed, &pipeline, 1, 0, &mut output).unwrap();
        assert_eq!(output, b"Hello");
    }
}

#[test]
fn reads_stock_h5py_lzf_with_and_without_a_prior_checksum() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("lzf.h5");
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "w") as f:
    space = h5py.h5s.create_simple((512,))
    for name in (b"lzf", b"fletcher_lzf"):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((256,))
        if name == b"fletcher_lzf":
            dcpl.set_fletcher32()
        dcpl.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_OPTIONAL)
        d = h5py.Dataset(h5py.h5d.create(f.id, name, h5py.h5t.STD_I32LE, space, dcpl=dcpl))
        d[:256] = np.full(256, 17, dtype="<i4")
        d[256:] = np.full(256, 41, dtype="<i4")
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
        panic!("h5py LZF fixture creation failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    let image = std::fs::read(&path).unwrap();
    for name in ["lzf", "fletcher_lzf"] {
        let data = file.dataset(name).unwrap();
        let pipeline = data.info().unwrap().filter_pipeline.unwrap();
        let lzf = pipeline.filters.last().unwrap();
        assert_eq!(lzf.id, 32000);
        assert_eq!(lzf.client_data[2], 1024);
        assert_eq!(
            data.read::<i32>().unwrap(),
            [vec![17; 256], vec![41; 256]].concat(),
        );

        let mut selected = [0; 8];
        data.read_slice_into(252..260, &mut selected).unwrap();
        assert_eq!(selected, [17, 17, 17, 17, 41, 41, 41, 41]);

        let chunk = data.chunk_info(0).unwrap();
        assert_eq!(chunk.filter_mask, 0);
        let start = usize::try_from(chunk.addr).unwrap();
        let end = start + usize::try_from(chunk.size).unwrap();
        let stored = &image[start..end];
        let expected = [17_i32.to_le_bytes(); 256].concat();
        assert_eq!(
            apply_pipeline_reverse_with_mask_expected(
                stored,
                &pipeline,
                4,
                chunk.filter_mask,
                1024
            )
            .unwrap(),
            expected,
        );
        let mut output = Vec::new();
        apply_pipeline_reverse_with_mask_expected_into(
            stored,
            &pipeline,
            4,
            chunk.filter_mask,
            1024,
            &mut output,
        )
        .unwrap();
        assert_eq!(output, expected);
    }
}
