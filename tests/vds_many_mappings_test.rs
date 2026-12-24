//! Virtual datasets with many mappings, selection reads intersected per
//! mapping, partial reads of large sources, and same-file source reuse.

use hdf5_pure_rust::hl::selection::{HyperslabDim, Selection};
use hdf5_pure_rust::File;
use std::path::{Path, PathBuf};
use std::process::Command;

const ROWS: u64 = 400;
const MAPPED_ROWS: u64 = 395;
const COLS: u64 = 24;
const FILL: i32 = -1;
const HUGE_LEN: u64 = 300_000_000;
const HUGE_STEP: u64 = 50_000_000;

const GENERATOR: &str = r#"
import sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t

ROWS, MAPPED, COLS = 400, 395, 24
HUGE_LEN, HUGE_STEP = 300_000_000, 50_000_000

def regular(shape, start, stride, count, block):
    space = h5s.create_simple(shape)
    space.select_hyperslab(start, count, stride, block)
    return space

with h5py.File(sys.argv[1], "w", libver="latest") as f:
    layout = h5py.VirtualLayout(shape=(ROWS, COLS), dtype="<i4")
    for i in range(MAPPED):
        data = np.arange(COLS, dtype="<i4") + i * 1000
        if i % 3 == 0:
            f.create_dataset(f"rows/{i}", data=data)
        elif i % 3 == 1:
            f.create_dataset(f"rows/{i}", data=data, chunks=(5,))
        else:
            f.create_dataset(f"rows/{i}", data=data, chunks=(7,), compression="gzip")
        layout[i, :] = h5py.VirtualSource(".", f"rows/{i}", shape=(COLS,))
    f.create_virtual_dataset("many", layout, fillvalue=-1)

    f.create_dataset("line", data=np.arange(100_000, dtype="<i4"))
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(-1, dtype="<i4"))
    for k in range(10):
        dcpl.set_virtual(
            regular((30, 40), (k, 0), (10, 4), (3, 10), (1, 2)), b".", b"line",
            regular((100_000,), (k * 1000,), (7,), (60,), (1,)))
    h5d.create(f.id, b"strided", h5t.STD_I32LE, h5s.create_simple((30, 40)), dcpl=dcpl).close()

    huge = f.create_dataset("huge", shape=(HUGE_LEN,), dtype="<f8")
    huge[::HUGE_STEP] = np.arange(HUGE_LEN // HUGE_STEP, dtype="<f8") + 0.25
    layout = h5py.VirtualLayout(shape=(HUGE_LEN // HUGE_STEP,), dtype="<f8")
    layout[:] = h5py.VirtualSource(".", "huge", shape=(HUGE_LEN,))[::HUGE_STEP]
    f.create_virtual_dataset("huge_vds", layout, fillvalue=-1)

with h5py.File(sys.argv[1], "r") as f:
    many = f["many"][...]
    assert many[7, 5] == 7005 and many[MAPPED, 0] == -1
    strided = f["strided"][...]
    assert strided[0, 0] == 0 and strided[0, 1] == 7 and strided[1, 0] == 1000
    assert strided[0, 2] == -1
    assert f["huge_vds"][...].tolist() == [0.25, 1.25, 2.25, 3.25, 4.25, 5.25]
"#;

fn generate_fixture(dir: &Path) -> PathBuf {
    let path = dir.join("vds_many_mappings.h5");
    let generated = Command::new("python3")
        .arg("-c")
        .arg(GENERATOR)
        .arg(&path)
        .output()
        .expect("run h5py VDS fixture generator");
    assert!(
        generated.status.success(),
        "h5py VDS fixture generation failed: {}",
        String::from_utf8_lossy(&generated.stderr)
    );
    path
}

fn many_value(row: u64, col: u64) -> i32 {
    if row < MAPPED_ROWS {
        (row * 1000 + col) as i32
    } else {
        FILL
    }
}

fn expected_many() -> Vec<i32> {
    (0..ROWS)
        .flat_map(|row| (0..COLS).map(move |col| many_value(row, col)))
        .collect()
}

fn expected_strided() -> Vec<i32> {
    let mut expected = vec![FILL; 30 * 40];
    for k in 0..10u64 {
        let mut ordinal = 0u64;
        for row in [k, k + 10, k + 20] {
            for block in 0..10u64 {
                for col in [block * 4, block * 4 + 1] {
                    expected[(row * 40 + col) as usize] = (k * 1000 + 7 * ordinal) as i32;
                    ordinal += 1;
                }
            }
        }
    }
    expected
}

#[test]
fn many_mapping_virtual_dataset_reads_match_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = generate_fixture(dir.path());
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("many").unwrap();
    let expected = expected_many();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);

    let rows = dataset.read_slice::<i32, _>((10..390, 3..20)).unwrap();
    let want = (10..390)
        .flat_map(|row| (3..20).map(move |col| many_value(row, col)))
        .collect::<Vec<_>>();
    assert_eq!(rows, want);

    // Strided rows and blocked columns, crossing into unmapped rows.
    let selection = Selection::Hyperslab(vec![
        HyperslabDim::new(1, 7, 57, 2),
        HyperslabDim::new(2, 5, 4, 3),
    ]);
    let shape = [ROWS, COLS];
    let mut values = vec![0; 57 * 2 * 4 * 3];
    dataset
        .read_selection_into(&shape, &selection, &mut values)
        .unwrap();
    let mut want = Vec::new();
    for row in (0..57).flat_map(|block| [1 + block * 7, 2 + block * 7]) {
        for col in (0..4).flat_map(|block| (0..3).map(move |offset| 2 + block * 5 + offset)) {
            want.push(many_value(row, col));
        }
    }
    assert_eq!(values, want);

    // Point requests keep their order and duplicates; unmapped points fill.
    let points = vec![
        vec![394, 23],
        vec![0, 0],
        vec![397, 1],
        vec![200, 13],
        vec![0, 0],
        vec![5, 9],
    ];
    let mut values = vec![0; points.len()];
    dataset
        .read_selection_into(&shape, &Selection::Points(points.clone()), &mut values)
        .unwrap();
    let want = points
        .iter()
        .map(|point| many_value(point[0], point[1]))
        .collect::<Vec<_>>();
    assert_eq!(values, want);

    // Many points inside one row exercise per-mapping enumeration.
    let points = (0..COLS)
        .rev()
        .flat_map(|col| [vec![6, col], vec![7, col]])
        .collect::<Vec<_>>();
    let mut values = vec![0; points.len()];
    dataset
        .read_selection_into(&shape, &Selection::Points(points.clone()), &mut values)
        .unwrap();
    let want = points
        .iter()
        .map(|point| many_value(point[0], point[1]))
        .collect::<Vec<_>>();
    assert_eq!(values, want);
}

#[test]
fn strided_mappings_from_one_source_match_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = generate_fixture(dir.path());
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("strided").unwrap();
    let expected = expected_strided();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);

    let slice = dataset.read_slice::<i32, _>((5..27, 3..38)).unwrap();
    let want = (5..27)
        .flat_map(|row| (3..38).map(move |col| (row, col)))
        .map(|(row, col)| expected[row * 40 + col])
        .collect::<Vec<_>>();
    assert_eq!(slice, want);

    let points = vec![
        vec![29, 37],
        vec![0, 1],
        vec![13, 2],
        vec![13, 4],
        vec![0, 1],
    ];
    let mut values = vec![0; points.len()];
    dataset
        .read_selection_into(&[30, 40], &Selection::Points(points.clone()), &mut values)
        .unwrap();
    let want = points
        .iter()
        .map(|point| expected[(point[0] * 40 + point[1]) as usize])
        .collect::<Vec<_>>();
    assert_eq!(values, want);
}

#[test]
fn virtual_dataset_reads_only_selected_elements_of_huge_source() {
    let dir = tempfile::tempdir().unwrap();
    let path = generate_fixture(dir.path());
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("huge_vds").unwrap();
    let want = (0..HUGE_LEN / HUGE_STEP)
        .map(|index| index as f64 + 0.25)
        .collect::<Vec<_>>();
    // The source holds 2.4 GB; reading it whole would need that much memory.
    assert_eq!(dataset.read::<f64>().unwrap(), want);
    assert_eq!(dataset.read_raw().unwrap().len(), want.len() * 8);
}

#[cfg(unix)]
#[test]
fn same_file_sources_reuse_the_open_virtual_dataset_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = generate_fixture(dir.path());
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("many").unwrap();
    // "." names the file holding the virtual dataset, so its sources are read
    // through the already open file rather than by reopening the path.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected_many());
    assert_eq!(
        dataset.read_slice::<i32, _>((100..102, 0..2)).unwrap(),
        [100_000, 100_001, 101_000, 101_001]
    );
}

const LOOP_GENERATOR: &str = r#"
import sys, h5py, numpy as np
from h5py import h5d, h5p, h5s, h5t

def virtual(f, name, shape, maxshape, sources):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(-1, dtype="<f8"))
    for vspace, source_name, sspace in sources:
        dcpl.set_virtual(vspace, b".", source_name, sspace)
    h5d.create(f.id, name, h5t.IEEE_F64LE, h5s.create_simple(shape, maxshape), dcpl=dcpl).close()

def column(index):
    space = h5s.create_simple((10, 3), (10, h5s.UNLIMITED))
    space.select_hyperslab((0, index), (1, 1), block=(10, 1))
    return space

with h5py.File(sys.argv[1], "w", libver="latest") as f:
    virtual(f, b"self", (4,), (4,), [(h5s.create_simple((4,)), b"self", h5s.create_simple((4,)))])
    virtual(f, b"a", (4,), (4,), [(h5s.create_simple((4,)), b"b", h5s.create_simple((4,)))])
    virtual(f, b"b", (4,), (4,), [(h5s.create_simple((4,)), b"a", h5s.create_simple((4,)))])
    for index in range(3):
        f[f"s{index}"] = np.arange(10, dtype="<f8") + 10 * index
    virtual(f, b"columns", (10, 3), (10, h5s.UNLIMITED),
            [(column(index), f"s{index}".encode(), h5s.create_simple((10,))) for index in range(3)])

with h5py.File(sys.argv[1], "r") as f:
    assert f["columns"].shape == (10, 3)
    assert f["columns"][...].tolist() == [[r, 10 + r, 20 + r] for r in range(10)]
"#;

#[test]
fn virtual_dataset_source_loops_fail_and_rank_mismatched_sources_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vds_loops.h5");
    let generated = Command::new("python3")
        .arg("-c")
        .arg(LOOP_GENERATOR)
        .arg(&path)
        .output()
        .expect("run h5py VDS fixture generator");
    assert!(
        generated.status.success(),
        "h5py VDS fixture generation failed: {}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let file = File::open(&path).unwrap();
    // Reusing the open file for "." sources must not turn a mapping loop
    // into unbounded recursion.
    for name in ["self", "a", "b"] {
        let dataset = file.dataset(name).unwrap();
        assert!(dataset.read::<f64>().is_err(), "{name}");
        assert!(dataset.read_slice::<f64, _>(1..3).is_err(), "{name}");
    }

    let dataset = file.dataset("columns").unwrap();
    let mut shape = Vec::new();
    dataset.shape_into(&mut shape).unwrap();
    assert_eq!(shape, [10, 3]);
    let want = (0..10)
        .flat_map(|row| (0..3).map(move |col| (row + 10 * col) as f64))
        .collect::<Vec<_>>();
    assert_eq!(dataset.read::<f64>().unwrap(), want);
}
