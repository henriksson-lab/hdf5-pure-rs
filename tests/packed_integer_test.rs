use hdf5_pure_rust::File;

#[test]
fn packed_integer_layout_matches_libhdf5_for_typed_reads_and_vds() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("packed-integers.h5");
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py as h
import numpy as np

def packed(standard, precision, offset):
    ty = standard.copy()
    ty.set_precision(precision)
    ty.set_offset(offset)
    ty.set_pad(h.h5t.PAD_ONE, h.h5t.PAD_ONE)
    return ty

with h.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    space = h.h5s.create_simple((3,))
    scalar = h.h5s.create(h.h5s.SCALAR)
    le = packed(h.h5t.STD_I16LE, 10, 3)
    be = packed(h.h5t.STD_I16BE, 10, 3)
    vals = np.array([3, -2, 511], dtype=np.int16)
    for name, ty in [(b"le", le), (b"be", be)]:
        d = h.h5d.create(f.id, name, ty, space)
        d.write(h.h5s.ALL, h.h5s.ALL, vals, mtype=h.h5t.NATIVE_INT16)
        a = h.h5a.create(f.id, name, ty, space)
        a.write(vals, mtype=h.h5t.NATIVE_INT16)
    one = np.array(-2, dtype=np.int16)
    d = h.h5d.create(f.id, b"scalar", be, scalar)
    d.write(h.h5s.ALL, h.h5s.ALL, one, mtype=h.h5t.NATIVE_INT16)
    a = h.h5a.create(f.id, b"scalar", be, scalar)
    a.write(one, mtype=h.h5t.NATIVE_INT16)
    d = h.h5d.create(f.id, b"unsigned", packed(h.h5t.STD_U16LE, 11, 2), space)
    d.write(h.h5s.ALL, h.h5s.ALL, np.array([0, 1024, 2047], dtype=np.uint16),
            mtype=h.h5t.NATIVE_UINT16)
    d = h.h5d.create(f.id, b"floats", h.h5t.IEEE_F64LE, space)
    d.write(h.h5s.ALL, h.h5s.ALL, np.array([3.25, -2.5, 160.75]),
            mtype=h.h5t.NATIVE_DOUBLE)

    destinations = [
        (b"widen", b"/be", h.h5t.STD_I32LE),
        (b"as_float", b"/be", h.h5t.IEEE_F64LE),
        (b"repacked", b"/le", packed(h.h5t.STD_I16BE, 10, 4)),
        (b"narrow", b"/le", packed(h.h5t.STD_I16BE, 9, 4)),
        (b"float_packed", b"/floats", packed(h.h5t.STD_I16BE, 9, 4)),
    ]
    for name, src, dest in destinations:
        dcpl = h.h5p.create(h.h5p.DATASET_CREATE)
        dcpl.set_virtual(space, b".", src, space)
        h.h5d.create(f.id, name, dest, space, dcpl=dcpl)

with h.File(sys.argv[1]) as f:
    for name in ("le", "be", "widen", "repacked"):
        vals = np.empty(3, dtype=np.int32)
        f[name].id.read(h.h5s.ALL, h.h5s.ALL, vals)
        assert vals.tolist() == [3, -2, 511]
    for name in ("repacked", "narrow", "float_packed"):
        data = f[name].id
        words = np.empty(3, dtype=">u2")
        data.read(h.h5s.ALL, h.h5s.ALL, words, mtype=data.get_type())
        sys.stdout.buffer.write(words.tobytes())
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py packed integer fixture failed: {stderr}");
    }

    let file = File::open(&path).unwrap();
    for name in ["le", "be"] {
        let data = file.dataset(name).unwrap();
        assert_eq!(data.read::<i16>().unwrap(), [3, -2, 511]);
        assert_eq!(data.read::<f64>().unwrap(), [3.0, -2.0, 511.0]);
        let mut into = [0; 2];
        data.read_slice_into(1..3, &mut into).unwrap();
        assert_eq!(into, [-2_i32, 511]);
        let attr = file.attr(name).unwrap();
        assert_eq!(attr.read::<i16>().unwrap(), [3, -2, 511]);
        let mut into = [0; 3];
        attr.read_into(&mut into).unwrap();
        assert_eq!(into, [3_i16, -2, 511]);
    }
    assert_eq!(
        file.dataset("scalar")
            .unwrap()
            .read_scalar::<i16>()
            .unwrap(),
        -2
    );
    assert_eq!(
        file.attr("scalar").unwrap().read_scalar::<i16>().unwrap(),
        -2
    );
    assert_eq!(
        file.dataset("unsigned").unwrap().read::<u16>().unwrap(),
        [0, 1024, 2047],
    );
    assert_eq!(
        file.dataset("widen").unwrap().read::<i32>().unwrap(),
        [3, -2, 511]
    );
    assert_eq!(
        file.dataset("as_float").unwrap().read::<f64>().unwrap(),
        [3.0, -2.0, 511.0],
    );
    assert_eq!(output.stdout.len(), 18);
    for (name, expected) in ["repacked", "narrow", "float_packed"]
        .into_iter()
        .zip(output.stdout.chunks_exact(6))
    {
        let data = file.dataset(name).unwrap();
        assert_eq!(data.read_raw().unwrap(), expected, "{name}");
    }
    assert_eq!(
        file.dataset("repacked").unwrap().read::<i16>().unwrap(),
        [3, -2, 511],
    );
    assert_eq!(
        file.dataset("float_packed").unwrap().read::<i16>().unwrap(),
        [3, -2, 160],
    );
}
