use std::path::Path;

use hdf5_pure_rust::filters::scaleoffset::scaleoffset_compress_into;
use hdf5_pure_rust::File;

fn run_h5py(script: &str, paths: &[&Path]) -> Option<Vec<u8>> {
    let output = std::process::Command::new("python3")
        .args(["-c", script])
        .args(paths)
        .output()
        .unwrap();
    if output.status.success() {
        return Some(output.stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
        return None;
    }
    panic!("h5py scale-offset test failed: {stderr}");
}

#[test]
fn reads_f32_scaleoffset_bitwise_like_libhdf5() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("scaleoffset-f32.h5");
    let Some(expected) = run_h5py(
        r#"import sys
import h5py
import numpy as np

values = np.random.default_rng(42).uniform(-100, 100, 300).astype("<f4")
with h5py.File(sys.argv[1], "w") as f:
    f.create_dataset("le", data=values, dtype="<f4", chunks=(300,), scaleoffset=2)
    f.create_dataset("be", data=values, dtype=">f4", chunks=(300,), scaleoffset=3)
with h5py.File(sys.argv[1], "r") as f:
    for name in ("le", "be"):
        sys.stdout.buffer.write(f[name][:].astype("<f4").tobytes())
"#,
        &[&path],
    ) else {
        return;
    };

    let file = File::open(&path).unwrap();
    for (name, expected) in ["le", "be"].into_iter().zip(expected.chunks_exact(1200)) {
        let actual = file.dataset(name).unwrap().read::<f32>().unwrap();
        let actual: Vec<u8> = actual.into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(actual, expected, "{name}");
    }
    assert_eq!(expected.len(), 2400);
}

#[test]
fn compression_rounds_f32_scaleoffset_deltas_like_libhdf5() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("compress-scaleoffset-f32.h5");
    let Some(expected) = run_h5py(
        r#"import sys
import h5py

with h5py.File(sys.argv[1], "w") as f:
    f.create_dataset("data", data=[1000.0007, 1000.00116, -777], dtype="<f4",
                     chunks=(3,), scaleoffset=3, fillvalue=-777)
with h5py.File(sys.argv[1], "r") as f:
    sys.stdout.buffer.write(f["data"][:].astype("<f4").tobytes())
"#,
        &[&path],
    ) else {
        return;
    };
    let file = File::open(&path).unwrap();
    let filters = file.dataset("data").unwrap().filters().unwrap();
    drop(file);
    let input: Vec<u8> = [1000.0007_f32, 1000.00116_f32, -777.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut encoded = Vec::new();
    scaleoffset_compress_into(&input, &filters[0].client_data, &mut encoded).unwrap();
    let payload = root.path().join("compressed-chunk.bin");
    std::fs::write(&payload, encoded).unwrap();

    let actual = run_h5py(
        r#"import sys
import h5py

with h5py.File(sys.argv[1], "r+") as f:
    with open(sys.argv[2], "rb") as payload:
        f["data"].id.write_direct_chunk((0,), payload.read())
with h5py.File(sys.argv[1], "r") as f:
    sys.stdout.buffer.write(f["data"][:].astype("<f4").tobytes())
"#,
        &[&path, &payload],
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn f64_scaleoffset_retains_small_deltas_and_decodes_in_libhdf5() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("compress-scaleoffset-f64.h5");
    let le_payload = root.path().join("le-chunk.bin");
    let be_payload = root.path().join("be-chunk.bin");
    let Some(_) = run_h5py(
        r#"import sys
import h5py

with h5py.File(sys.argv[1], "w") as f:
    for order in ("<", ">"):
        f.create_dataset(order, data=[1e15, 1e15 + 0.125, -777], dtype=order + "f8",
                         chunks=(3,), scaleoffset=1, fillvalue=-777)
"#,
        &[&path],
    ) else {
        return;
    };

    let values = [1e15_f64, 1e15_f64 + 0.125, -777.0];
    {
        let file = File::open(&path).unwrap();
        for (name, payload) in [("<", &le_payload), (">", &be_payload)] {
            let input: Vec<_> = values
                .into_iter()
                .flat_map(|value| {
                    if name == "<" {
                        value.to_le_bytes()
                    } else {
                        value.to_be_bytes()
                    }
                })
                .collect();
            let filters = file.dataset(name).unwrap().filters().unwrap();
            let mut encoded = Vec::new();
            scaleoffset_compress_into(&input, &filters[0].client_data, &mut encoded).unwrap();
            std::fs::write(payload, encoded).unwrap();
        }
    }
    let actual = run_h5py(
        r#"import sys
import h5py

with h5py.File(sys.argv[1], "r+") as f:
    for order, path in zip(("<", ">"), sys.argv[2:]):
        with open(path, "rb") as payload:
            f[order].id.write_direct_chunk((0,), payload.read())
with h5py.File(sys.argv[1], "r") as f:
    for order in ("<", ">"):
        sys.stdout.buffer.write(f[order][:].astype("<f8").tobytes())
"#,
        &[&path, &le_payload, &be_payload],
    )
    .unwrap();
    let expected: Vec<_> = values.into_iter().flat_map(f64::to_le_bytes).collect();
    assert_eq!(actual, expected.repeat(2));
}
