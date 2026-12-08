use std::process::Command;

use hdf5_pure_rust::{File, HyperslabDim, Selection, SliceInfo};

#[test]
fn selected_reads_skip_unselected_filters_and_preserve_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("filtered_chunk_selection.h5");
    let generated = Command::new("python3")
        .args([
            "-c",
            r#"
import ctypes, sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t
from pathlib import Path

lib = ctypes.CDLL(h5p.__file__)
register = lib.H5Zregister
register.argtypes = [ctypes.c_void_p]
register.restype = ctypes.c_int
set_opts = lib.H5Pset_chunk_opts
set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_opts.restype = ctypes.c_int

callback = ctypes.CFUNCTYPE(
    ctypes.c_size_t, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p,
    ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p
)
filter_calls = []
@callback
def identity(flags, _, __, size, ___, ____):
    filter_calls.append(flags)
    return size

class Filter(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int), ("id", ctypes.c_int),
        ("encoder", ctypes.c_uint), ("decoder", ctypes.c_uint),
        ("name", ctypes.c_char_p), ("can_apply", ctypes.c_void_p),
        ("set_local", ctypes.c_void_p), ("filter", callback),
    ]

filter_id = 40000
assert register(ctypes.byref(Filter(1, filter_id, 1, 1, b"identity", None, None, identity))) == 0

with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    for name, dims, chunks in [
        ("line", (37,), (16,)),
        ("strided", (69,), (16,)),
        ("matrix", (9, 17), (4, 8)),
    ]:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk(chunks)
        dcpl.set_filter(filter_id, 0)
        dcpl.set_fill_value(np.array(-11, dtype=">i2"))
        assert set_opts(dcpl.id, 2) == 0
        data = h5py.Dataset(h5d.create(f.id, name.encode(), h5t.STD_I16BE,
                                      h5s.create_simple(dims), dcpl=dcpl))
        if name == "line":
            data[:16] = np.arange(16, dtype=">i2")
            data[32:] = np.arange(1032, 1037, dtype=">i2")
        elif name == "strided":
            data[16:32] = np.arange(16, 32, dtype=">i2")
            data[64:] = np.arange(1064, 1069, dtype=">i2")
        else:
            data[:4, :8] = np.arange(32, dtype=">i2").reshape((4, 8))
            data[8, 16] = 1111

with h5py.File(sys.argv[1], "r") as f:
    line = f["line"]
    strided = f["strided"]
    matrix = f["matrix"]
    for data in (line, strided, matrix):
        assert data.id.get_num_chunks() == 2
    before = len(filter_calls)
    np.testing.assert_array_equal(line[20:], [-11] * 12 + list(range(1032, 1037)))
    expected = np.full((5, 9), -11)
    expected[4, 8] = 1111
    np.testing.assert_array_equal(matrix[4:9, 8:17], expected)
    np.testing.assert_array_equal(strided[4:69:32], [-11, -11, 1068])
    points = strided.id.get_space()
    points.select_elements([(68,), (4,), (64,), (68,)])
    point_values = np.empty(4, dtype="<i4")
    strided.id.read(h5s.create_simple((4,)), points, point_values)
    np.testing.assert_array_equal(point_values, [1068, -11, 1064, 1068])
    blocks = matrix.id.get_space()
    blocks.select_hyperslab((4, 12), (3, 2), stride=(2, 3), block=(1, 2))
    block_values = np.empty(12, dtype="<i4")
    matrix.id.read(h5s.create_simple((12,)), blocks, block_values)
    np.testing.assert_array_equal(block_values, [-11] * 11 + [1111])
    assert len(filter_calls) == before
    assert line[1] == 1
    assert matrix[0, 1] == 1
    assert len(filter_calls) == before + 2

legacy_path = Path(sys.argv[1]).with_name("legacy.h5")
with h5py.File(legacy_path, "w", libver="earliest") as f:
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk((16,))
    dcpl.set_filter(filter_id, 0)
    dcpl.set_fill_value(np.array(-11, dtype=">i2"))
    data = h5py.Dataset(h5d.create(f.id, b"legacy", h5t.STD_I16BE,
                                  h5s.create_simple((37,)), dcpl=dcpl))
    data[:16] = np.arange(16, dtype=">i2")
    data.id.write_direct_chunk((32,), np.arange(1032, 1048, dtype=">i2").tobytes(),
                               filter_mask=1)
with h5py.File(legacy_path, "r") as f:
    data = f["legacy"]
    assert data.id.get_chunk_info_by_coord((32,)).filter_mask == 1
    before = len(filter_calls)
    points = data.id.get_space()
    points.select_elements([(36,), (17,), (32,), (36,)])
    selected = np.empty(4, dtype="<i4")
    data.id.read(h5s.create_simple((4,)), points, selected)
    np.testing.assert_array_equal(selected, [1036, -11, 1032, 1036])
    assert len(filter_calls) == before

vds_path = Path(sys.argv[1]).with_name("virtual.h5")
with h5py.File(vds_path, "w", libver=("v110", "v110")) as f:
    source = h5py.VirtualSource(sys.argv[1], "line", shape=(37,))
    layout = h5py.VirtualLayout(shape=(21,), dtype="<i4")
    layout[:17] = source[20:]
    layout[18:] = source[32:35]
    f.create_virtual_dataset("selected", layout, fillvalue=-99)
    source = h5py.VirtualSource(sys.argv[1], "strided", shape=(69,))
    layout = h5py.VirtualLayout(shape=(3,), dtype="<i4")
    layout[:] = source[4:69:32]
    f.create_virtual_dataset("strided", layout)
    source = h5py.VirtualSource(sys.argv[1], "line", shape=(37,))
    layout = h5py.VirtualLayout(shape=(37,), dtype="<i4")
    layout[:] = source
    f.create_virtual_dataset("all", layout)

with h5py.File(vds_path, "r") as f:
    before = len(filter_calls)
    np.testing.assert_array_equal(f["selected"][:],
                                  [-11] * 12 + list(range(1032, 1037)) + [-99, 1032, 1033, 1034])
    np.testing.assert_array_equal(f["strided"][:], [-11, -11, 1068])
    assert len(filter_calls) == before
    assert f["all"][1] == 1
    assert len(filter_calls) == before + 1
"#,
        ])
        .arg(&path)
        .output()
        .expect("run h5py fixture generator");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let file = File::open(&path).unwrap();
    let line = file.dataset("line").unwrap();
    let expected = [-11; 12]
        .into_iter()
        .chain(1032..1037)
        .collect::<Vec<i32>>();
    assert_eq!(line.read_slice::<i32, _>(20..37).unwrap(), expected);
    let mut line_out = [0i16; 17];
    line.read_slice_into(20..37, &mut line_out).unwrap();
    assert_eq!(line_out.map(i32::from).as_slice(), expected);
    assert!(line.read_slice::<i16, _>(0..2).is_err());
    let mut unsupported = [19i16; 2];
    assert!(line.read_slice_into(0..2, &mut unsupported).is_err());
    assert_eq!(unsupported, [19; 2]);
    let slab = Selection::Hyperslab(vec![HyperslabDim::new(0, 1, 2, 1)]);
    let error = line.read_slice_into(slab, &mut unsupported).unwrap_err();
    assert!(matches!(error, hdf5_pure_rust::Error::Unsupported(_)));
    assert_eq!(unsupported, [19; 2]);

    let matrix = file.dataset("matrix").unwrap();
    let mut expected = vec![-11; 45];
    expected[44] = 1111;
    assert_eq!(
        matrix.read_slice::<i16, _>((4..9, 8..17)).unwrap(),
        expected
    );
    let mut matrix_out = [0i32; 45];
    matrix
        .read_slice_into((4..9, 8..17), &mut matrix_out)
        .unwrap();
    let expected = expected.into_iter().map(i32::from).collect::<Vec<_>>();
    assert_eq!(matrix_out.as_slice(), expected);

    let strided = file.dataset("strided").unwrap();
    let slice = Selection::Slice(vec![SliceInfo::with_step(4, 69, 32)]);
    let mut slice_out = [0i16; 3];
    assert_eq!(
        strided.read_slice::<i32, _>(slice.clone()).unwrap(),
        [-11, -11, 1068]
    );
    strided.read_slice_into(slice, &mut slice_out).unwrap();
    assert_eq!(slice_out, [-11, -11, 1068]);

    let points = Selection::Points(vec![vec![68], vec![4], vec![64], vec![68]]);
    assert_eq!(
        strided.read_slice::<i32, _>(points.clone()).unwrap(),
        [1068, -11, 1064, 1068]
    );
    let mut points_out = [0i16; 4];
    strided.read_slice_into(points, &mut points_out).unwrap();
    assert_eq!(points_out, [1068, -11, 1064, 1068]);
    assert_eq!(strided.read_cell::<i32>(&[68]).unwrap(), 1068);
    let mut unchanged = [19i16; 2];
    let selected_filter = Selection::Points(vec![vec![68], vec![16]]);
    assert!(strided
        .read_slice_into(selected_filter, &mut unchanged)
        .is_err());
    assert_eq!(unchanged, [19; 2]);

    let blocks = Selection::Hyperslab(vec![
        HyperslabDim::new(4, 2, 3, 1),
        HyperslabDim::new(12, 3, 2, 2),
    ]);
    let mut block_out = [0i16; 12];
    let mut block_expected = [-11; 12];
    block_expected[11] = 1111;
    assert_eq!(
        matrix.read_slice::<i32, _>(blocks.clone()).unwrap(),
        block_expected
    );
    matrix.read_slice_into(blocks, &mut block_out).unwrap();
    assert_eq!(block_out.map(i32::from), block_expected);

    let legacy = File::open(dir.path().join("legacy.h5")).unwrap();
    let dataset = legacy.dataset("legacy").unwrap();
    let points = Selection::Points(vec![vec![36], vec![17], vec![32], vec![36]]);
    assert_eq!(
        dataset.read_slice::<i32, _>(points).unwrap(),
        [1036, -11, 1032, 1036]
    );

    let virtual_file = File::open(dir.path().join("virtual.h5")).unwrap();
    let selected = virtual_file.dataset("selected").unwrap();
    let expected = [-11; 12]
        .into_iter()
        .chain(1032..1037)
        .chain([-99, 1032, 1033, 1034])
        .collect::<Vec<i32>>();
    assert_eq!(selected.read::<i32>().unwrap(), expected);
    let mut output = [0i16; 21];
    selected.read_into(&mut output).unwrap();
    assert_eq!(output.map(i32::from).as_slice(), expected);
    assert_eq!(
        virtual_file
            .dataset("strided")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [-11, -11, 1068]
    );
    let mut output = [19i32; 37];
    let all = virtual_file.dataset("all").unwrap();
    assert!(all.read_into(&mut output).is_err());
    assert_eq!(output, [19; 37]);
    let expected = [-11; 12]
        .into_iter()
        .chain(1032..1037)
        .collect::<Vec<i32>>();
    assert_eq!(all.read_slice::<i32, _>(20..37).unwrap(), expected);
}
