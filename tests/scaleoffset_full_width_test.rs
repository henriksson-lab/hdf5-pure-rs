use std::process::Command;

use hdf5_pure_rust::filters::scaleoffset::{decompress_into, scaleoffset_compress_into};
use hdf5_pure_rust::File;

#[test]
fn read_reference_integer_scaleoffset_full_width_and_signed_auto() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaleoffset_full_width.h5");
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys
import h5py
import numpy as np

cases = [
    ('full_little', h5py.h5t.STD_U16LE, 16, False, [1, 40000, 65535, 0]),
    ('full_big', h5py.h5t.STD_I16BE, 16, False, [1, -30000, 32767, 0]),
    ('with_checksum', h5py.h5t.STD_U16LE, 16, True, [1, 40000, 65535, 0]),
    ('negative_auto', h5py.h5t.STD_I16LE, 0xffffffff, False, [-21, -19, -22, -20]),
]
with h5py.File(sys.argv[1], 'w') as f:
    for name, dtype, factor, checksum, expected in cases:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((4,))
        if checksum:
            dcpl.set_fletcher32()
        dcpl.set_filter(h5py.h5z.FILTER_SCALEOFFSET, h5py.h5z.FLAG_OPTIONAL,
                        (h5py.h5z.SO_INT, factor))
        d = h5py.Dataset(h5py.h5d.create(f.id, name.encode(), dtype,
                                        h5py.h5s.create_simple((4,)), dcpl=dcpl))
        d[:] = np.array(expected, dtype=np.int32)
        f.flush()
        mask, raw = d.id.read_direct_chunk((0,))
        assert mask == 0, name
        if factor == 16:
            assert len(raw) == (12 if checksum else 8), name
        assert d[:].tolist() == expected, name
"#,
        )
        .arg(&path)
        .output();
    let Ok(output) = output else {
        return;
    };
    assert!(
        output.status.success(),
        "could not produce reference ScaleOffset data: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file = File::open(&path).unwrap();
    for name in ["full_little", "with_checksum"] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<u16>().unwrap(), [1, 40000, 65535, 0]);
    }
    let big = file.dataset("full_big").unwrap();
    assert_eq!(big.read::<i16>().unwrap(), [1, -30000, 32767, 0]);
    let auto = file.dataset("negative_auto").unwrap();
    assert_eq!(auto.read::<i16>().unwrap(), [-21, -19, -22, -20]);
}

#[test]
fn automatic_full_width_scaleoffset_reads_native_and_older_rust_byte_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaleoffset_auto_full_width.h5");
    let output = Command::new("python3")
        .args([
            "-c",
            r#"import h5py, sys

with h5py.File(sys.argv[1], "w") as f:
    for order in ("<", ">"):
        d = f.create_dataset(order, data=[1, 65535, 0, 12345], dtype=order + "u2",
                             chunks=(4,), scaleoffset=0)
        f.flush()
        mask, raw = d.id.read_direct_chunk((0,))
        assert mask == 0
        assert raw[:5] == bytes([16, 0, 0, 0, 8])
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
        return;
    }
    assert!(output.status.success(), "{stderr}");

    let values = [1_u16, 65535, 0, 12345];
    let native: Vec<_> = values.into_iter().flat_map(u16::to_ne_bytes).collect();
    let file = File::open(&path).unwrap();
    for order in ["<", ">"] {
        let data = file.dataset(order).unwrap();
        assert_eq!(data.read::<u16>().unwrap(), values);

        let filters = data.filters().unwrap();
        let params = &filters[0].client_data;
        let input: Vec<_> = values
            .into_iter()
            .flat_map(|value| {
                if order == "<" {
                    value.to_le_bytes()
                } else {
                    value.to_be_bytes()
                }
            })
            .collect();
        let mut encoded = Vec::new();
        scaleoffset_compress_into(&input, params, &mut encoded).unwrap();
        assert_eq!(&encoded[..5], &[16, 0, 0, 0, 8]);
        assert_eq!(&encoded[21..], native);

        let mut decoded = Vec::new();
        decompress_into(&encoded, params, &mut decoded).unwrap();
        assert_eq!(decoded, input);

        encoded[4] = 2;
        encoded[21..].copy_from_slice(&input);
        decoded.clear();
        decompress_into(&encoded, params, &mut decoded).unwrap();
        assert_eq!(decoded, input);
    }
}
