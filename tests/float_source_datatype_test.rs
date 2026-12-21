use hdf5_pure_rust::File;
use std::process::Command;

#[test]
fn typed_reads_decode_native_binary16_and_extended_float_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("float_sources.h5");
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py
import numpy as np

path = pathlib.Path(sys.argv[1])
base = [0.0, -0.0, 1.25, -2.0, np.inf, -np.inf, np.nan, -np.nan]
half = np.array(base + [2.0**-24, -(2.0**-24), 65504.0], dtype="f2")
wide = np.array(base + [
    np.finfo(np.longdouble).smallest_subnormal, -np.finfo(np.longdouble).smallest_subnormal,
    np.ldexp(np.longdouble(1), -1074), -np.ldexp(np.longdouble(1), -1074),
    np.ldexp(np.longdouble(1), -149), -np.ldexp(np.longdouble(1), -149),
], dtype=np.longdouble)
edge_f64 = np.array([
    1 + 2.0**-24, 1 + 3 * 2.0**-24, -1 - 2.0**-24,
    2.0**-150, 3 * 2.0**-150, 2.0**-126 - 2.0**-150,
], dtype="f8")
edge_wide = np.concatenate((edge_f64, np.array([
    1 + np.ldexp(np.longdouble(1), -53),
    1 + np.ldexp(np.longdouble(3), -53),
    -1 - np.ldexp(np.longdouble(1), -53),
    np.ldexp(np.longdouble(1), -1075),
    np.ldexp(np.longdouble(3), -1075),
    np.ldexp(np.longdouble(1), -1022) - np.ldexp(np.longdouble(1), -1075),
], dtype=np.longdouble)))
precise = np.array([
    np.ldexp(np.longdouble(1), 53) + 1,
    -(np.ldexp(np.longdouble(1), 53) + 1),
    np.ldexp(np.longdouble(1), 62) + np.longdouble("0.5"),
    -np.ldexp(np.longdouble(1), 63),
    np.ldexp(np.longdouble(1), 63) - 1,
], dtype=np.longdouble)

names = []
with h5py.File(path, "w") as f:
    for label, data in [("half", half), ("extended", wide),
                        ("edge_f64", edge_f64), ("edge_wide", edge_wide)]:
        for order, suffix in [("<", "le"), (">", "be")]:
            name = label + "_" + suffix
            dtype = data.dtype.newbyteorder(order)
            f.create_dataset(name, data=data.astype(dtype))
            f.attrs.create(name, data.astype(dtype))
            f.attrs.create(name + "_scalar", np.array(-2.0, dtype=dtype))
            names.append(name)
    for order, suffix in [("<", "le"), (">", "be")]:
        name = "precise_" + suffix
        f.create_dataset(name, data=precise.astype(precise.dtype.newbyteorder(order)))

    custom = h5py.h5t.IEEE_F32LE.copy()
    custom.set_ebias(126)
    bias = h5py.Dataset(h5py.h5d.create(
        f.id, b"biased", custom, h5py.h5s.create_simple((3,))))
    bias[:] = np.array([2, -4, 7], dtype="f8")
    names.append("biased")
    for template, order, suffix in [(h5py.h5t.IEEE_F32LE, "<", "le"),
                                    (h5py.h5t.IEEE_F32BE, ">", "be")]:
        name = "bias_edge_" + suffix
        custom = template.copy()
        custom.set_ebias(128)
        dataset = h5py.h5d.create(f.id, name.encode(), custom, h5py.h5s.create_simple((3,)))
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([1, 3, 7], dtype=order + "u4"),
                      mtype=custom)
        names.append(name)

with h5py.File(path, "r") as f:
    for name in names:
        for width in (4, 8):
            expected = f[name].astype(f"f{width}")[:]
            (path.parent / f"{name}.{width}").write_bytes(expected.astype(f"<f{width}").tobytes())
    assert f["half_le"].astype("<f8")[8] == 2.0**-24
    assert f["biased"].astype("<f8")[:].tolist() == [2.0, -4.0, 7.0]
    for name in ("precise_le", "precise_be"):
        expected = f[name].astype("<i8")[:]
        if np.finfo(np.longdouble).nmant >= 63:
            assert expected.tolist() == [2**53 + 1, -(2**53 + 1), 2**62, -2**63, 2**63 - 1]
        (path.parent / f"{name}.i8").write_bytes(expected.tobytes())
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py float-source fixture failed: {stderr}");
    }

    let file = File::open(path).unwrap();
    for name in ["precise_le", "precise_be"] {
        let expected = std::fs::read(dir.path().join(format!("{name}.i8"))).unwrap();
        let expected: Vec<_> = expected
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<i64>().unwrap(), expected, "{name}");
        let mut output = [0; 3];
        dataset.read_slice_into(0..3, &mut output).unwrap();
        assert_eq!(output, expected[..3], "{name}");
    }

    for name in [
        "half_le",
        "half_be",
        "extended_le",
        "extended_be",
        "edge_f64_le",
        "edge_f64_be",
        "edge_wide_le",
        "edge_wide_be",
        "biased",
        "bias_edge_le",
        "bias_edge_be",
    ] {
        let dataset = file.dataset(name).unwrap();
        let expected_f64 = std::fs::read(dir.path().join(format!("{name}.8"))).unwrap();
        let expected_f64: Vec<_> = expected_f64
            .chunks_exact(8)
            .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        // libhdf5's soft float converter (used for byte-swapped f64 -> f32)
        // rounds ties upward and drops subnormal carries; we deliberately
        // narrow big-endian IEEE data like a native cast instead, so expect
        // the little-endian (hard-conversion) result for it.
        let f32_source = if name == "edge_f64_be" {
            "edge_f64_le"
        } else {
            name
        };
        let expected_f32 = std::fs::read(dir.path().join(format!("{f32_source}.4"))).unwrap();
        let expected_f32: Vec<_> = expected_f32
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();

        assert_float64(&dataset.read::<f64>().unwrap(), &expected_f64, name);
        let mut f64_into = vec![-5.0; expected_f64.len()];
        dataset.read_into(&mut f64_into).unwrap();
        assert_float64(&f64_into, &expected_f64, name);

        let actual_f32 = dataset.read::<f32>().unwrap();
        assert_eq!(actual_f32.len(), expected_f32.len(), "{name}");
        for (&actual, &expected) in actual_f32.iter().zip(&expected_f32) {
            if expected.is_nan() {
                assert!(
                    actual.is_nan() && actual.is_sign_negative() == expected.is_sign_negative()
                );
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits(), "{name}");
            }
        }
        assert_eq!(dataset.read_cell::<f64>(&[2]).unwrap(), expected_f64[2]);
        let finite_range = 2..4.min(expected_f64.len());
        let expected_i32: Vec<_> = expected_f64[finite_range.clone()]
            .iter()
            .map(|&value| value as i32)
            .collect();
        assert_eq!(
            dataset.read_slice::<i32, _>(finite_range).unwrap(),
            expected_i32
        );

        if !name.starts_with("bias") {
            let attr = file.attr(name).unwrap();
            assert_float64(&attr.read::<f64>().unwrap(), &expected_f64, name);
            assert_eq!(
                file.attr(&format!("{name}_scalar"))
                    .unwrap()
                    .read_scalar::<f64>()
                    .unwrap(),
                -2.0
            );
        }
    }
}

fn assert_float64(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (&actual, &expected) in actual.iter().zip(expected) {
        if expected.is_nan() {
            assert!(
                actual.is_nan() && actual.is_sign_negative() == expected.is_sign_negative(),
                "{context}"
            );
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{context}");
        }
    }
}
