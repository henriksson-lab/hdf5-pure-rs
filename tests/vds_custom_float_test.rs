use hdf5_pure_rust::File;

#[test]
fn vds_converts_float_layouts_in_both_directions() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
source = root / "source.h5"
target = root / "target.h5"
bounds = ("v110", "v110")
custom = h5py.h5t.IEEE_F32LE.copy()
custom.set_ebias(126)
custom_be = h5py.h5t.IEEE_F32BE.copy()
custom_be.set_ebias(126)
padded = custom_be.copy()
padded.set_fields(26, 18, 8, 0, 18)
padded.set_precision(27)
padded.set_offset(2)
padded.set_fields(28, 20, 8, 2, 18)
padded.set_pad(h5py.h5t.PAD_ONE, h5py.h5t.PAD_ONE)
extended_source = h5py.h5t.IEEE_F64LE.copy()
extended_source.set_ebias(100)
extended_target = h5py.h5t.IEEE_F64BE.copy()
extended_target.set_ebias(101)
custom_values = np.array([2, -4, 7], dtype="<f8")
edge_values = np.array([2**-148, 2**-149, -2**-151, -0.0, 2**129, -2**129,
                       1.5 * 2**-148, 2**-125 - 2**-149, 1 + 2**-24],
                       dtype="<f8")

with h5py.File(source, "w", libver=bounds) as f:
    space = h5py.h5s.create_simple((3,))
    ds = h5py.h5d.create(f.id, b"custom", custom, space)
    ds.write(h5py.h5s.ALL, h5py.h5s.ALL, custom_values)
    f.create_dataset("float", data=custom_values)
    f.create_dataset("integer", data=np.array([2, -4, 7], dtype=">i8"))
    f.create_dataset("edge", data=edge_values)
    ds = h5py.h5d.create(f.id, b"extended", extended_source, space)
    encoded = np.array([(1500 << 52) | 3, (1500 << 52) | (1 << 63), 100 << 52], dtype="<u8")
    ds.write(h5py.h5s.ALL, h5py.h5s.ALL, encoded, mtype=extended_source)

def vds(f, name, source_dataset, datatype, size=3):
    space = h5py.h5s.create_simple((size,))
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_virtual(space, str(source).encode(), source_dataset, space)
    h5py.h5d.create(f.id, name, datatype, space, dcpl=dcpl)

with h5py.File(target, "w", libver=bounds) as f:
    vds(f, b"standard", b"/custom", h5py.h5t.IEEE_F32LE)
    vds(f, b"integer", b"/custom", h5py.h5t.STD_I32LE)
    vds(f, b"from_float", b"/float", custom_be)
    vds(f, b"from_integer", b"/integer", custom_be)
    vds(f, b"same_layout", b"/custom", custom)
    vds(f, b"same_layout_reordered", b"/custom", custom_be)
    vds(f, b"edge", b"/edge", custom_be, len(edge_values))
    vds(f, b"padded", b"/float", padded)
    vds(f, b"extended", b"/extended", extended_target)

def native_raw(dataset, datatype, dtype):
    output = np.empty(dataset.shape, dtype=dtype)
    dataset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, output, mtype=datatype)
    return output.tobytes()

expected = np.array([0x3f800000, 0xc0000000, 0x40600000], dtype=">u4")
edge_expected = np.array([1, 1, 0x80000000, 0x80000000, 0x7f800000, 0xff800000,
                          1, 0x00400000, 0x3f000001],
                         dtype=">u4")
with h5py.File(target, "r") as f:
    for name in ["standard", "integer", "from_float", "from_integer", "same_layout",
                 "same_layout_reordered"]:
        assert f[name][:].tolist() == [2, -4, 7], (name, f[name][:])
    for name in ["from_float", "from_integer", "same_layout_reordered"]:
        assert native_raw(f[name], custom_be, ">u4") == expected.tobytes(), name
    assert native_raw(f["same_layout"], custom, "<u4") == expected.astype("<u4").tobytes()
    assert native_raw(f["padded"], padded, ">u4") == np.array(
        [0xe7f00003, 0xf8000003, 0xe80c0003], dtype=">u4").tobytes()
    assert native_raw(f["extended"], extended_target, ">u8") == np.array(
        [(1501 << 52) | 3, (1501 << 52) | (1 << 63), 101 << 52], dtype=">u8").tobytes()
    assert native_raw(f["edge"], custom_be, ">u4") == edge_expected.tobytes(), (
        native_raw(f["edge"], custom_be, ">u4").hex(), edge_expected.tobytes().hex()
    )
"#,
        ])
        .arg(root.path())
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py custom VDS float fixture failed: {stderr}");
    }

    let file = File::open(root.path().join("target.h5")).unwrap();
    let standard = file.dataset("standard").unwrap();
    assert_eq!(standard.read::<f32>().unwrap(), [2.0, -4.0, 7.0]);
    assert_eq!(standard.read_slice::<f32, _>(1..3).unwrap(), [-4.0, 7.0]);
    assert_eq!(
        file.dataset("integer").unwrap().read::<i32>().unwrap(),
        [2, -4, 7]
    );
    let expected = [0x3f80_0000u32, 0xc000_0000, 0x4060_0000];
    for name in ["from_float", "from_integer", "same_layout_reordered"] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.read::<f64>().unwrap(), [2.0, -4.0, 7.0], "{name}");
        assert_eq!(
            dataset.read_raw().unwrap(),
            expected.map(u32::to_be_bytes).concat(),
            "{name}"
        );
    }
    let exact = file.dataset("same_layout").unwrap();
    assert_eq!(exact.read::<f64>().unwrap(), [2.0, -4.0, 7.0]);
    assert_eq!(
        exact.read_raw().unwrap(),
        expected.map(u32::to_le_bytes).concat()
    );
    let edge = file.dataset("edge").unwrap();
    let expected = [
        1u32,
        1,
        0x8000_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        1,
        0x0040_0000,
        0x3f00_0001,
    ];
    assert_eq!(
        edge.read_raw().unwrap(),
        expected.map(u32::to_be_bytes).concat()
    );
    let values = edge.read::<f64>().unwrap();
    assert_eq!(values[0..2], [2f64.powi(-148); 2]);
    assert_eq!(
        [values[2], values[3]].map(f64::to_bits),
        [(-0.0f64).to_bits(); 2]
    );
    assert_eq!(values[4..6], [f64::INFINITY, f64::NEG_INFINITY]);
    let padded = file.dataset("padded").unwrap();
    assert_eq!(padded.read::<f64>().unwrap(), [2.0, -4.0, 7.0]);
    assert_eq!(
        padded.read_raw().unwrap(),
        [0xe7f0_0003u32, 0xf800_0003, 0xe80c_0003]
            .map(u32::to_be_bytes)
            .concat()
    );
    let extended = file.dataset("extended").unwrap();
    assert_eq!(
        extended.read_raw().unwrap(),
        [
            (1501u64 << 52) | 3,
            (1501u64 << 52) | (1 << 63),
            101u64 << 52
        ]
        .map(u64::to_be_bytes)
        .concat()
    );
}
