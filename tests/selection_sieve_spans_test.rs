//! Regression tests for sieved contiguous selection reads and span-tree
//! hyperslab set operations.

use std::collections::BTreeSet;
use std::process::Command;

use hdf5_pure_rust::hl::selection::{HyperslabDim, Selection};
use hdf5_pure_rust::File;

const SHAPES: [&[u64]; 3] = [&[20_011], &[97, 131], &[13, 17, 19]];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

fn random_hyperslab(rng: &mut Lcg, shape: &[u64]) -> Vec<HyperslabDim> {
    shape
        .iter()
        .map(|&extent| {
            let block = 1 + rng.next((extent / 4).max(1));
            let stride = block + rng.next((extent / 3).max(1));
            let start = rng.next(extent - block + 1);
            let count = 1 + rng.next((extent - start - block) / stride + 1);
            HyperslabDim::new(start, stride, count, block)
        })
        .collect()
}

fn format_hyperslab(dims: &[HyperslabDim]) -> String {
    dims.iter()
        .map(|d| format!("{},{},{},{}", d.start, d.stride, d.count, d.block))
        .collect::<Vec<_>>()
        .join(";")
}

enum Case {
    Points(Vec<Vec<u64>>),
    Hyperslab(Vec<HyperslabDim>),
    Combine(&'static str, Vec<HyperslabDim>, Vec<HyperslabDim>),
}

impl Case {
    fn spec(&self) -> String {
        match self {
            Case::Points(points) => format!(
                "points|{}",
                points
                    .iter()
                    .map(|p| p.iter().map(u64::to_string).collect::<Vec<_>>().join(","))
                    .collect::<Vec<_>>()
                    .join(";")
            ),
            Case::Hyperslab(dims) => format!("hyper|{}", format_hyperslab(dims)),
            Case::Combine(op, a, b) => {
                format!("{op}|{}|{}", format_hyperslab(a), format_hyperslab(b))
            }
        }
    }

    fn selection(&self, shape: &[u64]) -> Selection {
        match self {
            Case::Points(points) => Selection::Points(points.clone()),
            Case::Hyperslab(dims) => Selection::Hyperslab(dims.clone()),
            Case::Combine(op, a, b) => {
                let a = Selection::Hyperslab(a.clone());
                let b = Selection::Hyperslab(b.clone());
                match *op {
                    "or" => a.combine_or(&b, shape),
                    "and" => a.combine_and(&b, shape),
                    "xor" => a.combine_xor(&b, shape),
                    "andnot" => a.combine_and_not(&b, shape),
                    _ => unreachable!(),
                }
                .unwrap()
            }
        }
    }
}

fn build_cases(shape: &[u64], rng: &mut Lcg) -> Vec<Case> {
    let mut cases = Vec::new();
    for npoints in [1usize, 37, 3000] {
        let mut points: Vec<Vec<u64>> = (0..npoints)
            .map(|_| shape.iter().map(|&extent| rng.next(extent)).collect())
            .collect();
        // Unsorted, with duplicates.
        for i in 0..npoints.min(5) {
            points.push(points[i * 7 % npoints].clone());
        }
        cases.push(Case::Points(points));
    }
    for _ in 0..2 {
        cases.push(Case::Hyperslab(random_hyperslab(rng, shape)));
    }
    for op in ["or", "and", "xor", "andnot"] {
        for _ in 0..2 {
            let a = random_hyperslab(rng, shape);
            let b = random_hyperslab(rng, shape);
            cases.push(Case::Combine(op, a, b));
        }
    }
    cases
}

const H5PY_SCRIPT: &str = r#"import sys
import h5py
import numpy as np

path, spec_path, out_path = sys.argv[1:4]
shapes = [(20011,), (97, 131), (13, 17, 19)]
with h5py.File(path, "w") as f:
    for rank, shape in enumerate(shapes, 1):
        n = int(np.prod(shape))
        f.create_dataset(f"f8_{rank}", data=(np.arange(n) * 1.25 + 0.1).reshape(shape))
        f.create_dataset(f"i4_{rank}", data=(np.arange(n) * 7 - 1000).astype(">i4").reshape(shape))
ops = {"or": h5py.h5s.SELECT_OR, "and": h5py.h5s.SELECT_AND,
       "xor": h5py.h5s.SELECT_XOR, "andnot": h5py.h5s.SELECT_NOTB}

def hyper(space, text, op):
    dims = [tuple(map(int, d.split(","))) for d in text.split(";")]
    space.select_hyperslab(tuple(d[0] for d in dims), tuple(d[2] for d in dims),
                           tuple(d[1] for d in dims), tuple(d[3] for d in dims), op=op)

with h5py.File(path, "r") as f, open(spec_path) as specs, open(out_path, "w") as out:
    for line in specs:
        name, kind, *rest = line.rstrip("\n").split("|")
        ds = f[name]
        space = ds.id.get_space()
        if kind == "points":
            pts = [tuple(map(int, p.split(","))) for p in rest[0].split(";")]
            space.select_elements(np.array(pts, dtype=np.uint64))
        elif kind == "hyper":
            hyper(space, rest[0], h5py.h5s.SELECT_SET)
        else:
            hyper(space, rest[0], h5py.h5s.SELECT_SET)
            hyper(space, rest[1], ops[kind])
        n = space.get_select_npoints()
        values = []
        for dtype in ("<f8", "<f4", "<i8"):
            buf = np.empty(n, dtype=dtype)
            if n:
                ds.id.read(h5py.h5s.create_simple((n,)), space, buf)
            values.append(",".join(repr(float(v)) for v in buf))
        out.write("|".join(values) + "\n")
"#;

fn parse_values(text: &str) -> Vec<f64> {
    if text.is_empty() {
        Vec::new()
    } else {
        text.split(',').map(|v| v.parse().unwrap()).collect()
    }
}

#[test]
fn contiguous_point_hyperslab_and_combined_reads_match_h5py() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sieve_spans.h5");
    let spec_path = dir.path().join("specs.txt");
    let out_path = dir.path().join("expected.txt");

    let mut rng = Lcg(0x5eed);
    let mut specs = String::new();
    let mut plan = Vec::new();
    for (index, shape) in SHAPES.iter().enumerate() {
        let rank = index + 1;
        for case in build_cases(shape, &mut rng) {
            for prefix in ["f8", "i4"] {
                let name = format!("{prefix}_{rank}");
                specs.push_str(&format!("{name}|{}\n", case.spec()));
                plan.push((name, shape.to_vec(), case.selection(shape)));
            }
        }
    }
    std::fs::write(&spec_path, specs).unwrap();

    let fixture = Command::new("python3")
        .args(["-c", H5PY_SCRIPT])
        .arg(&path)
        .arg(&spec_path)
        .arg(&out_path)
        .output()
        .unwrap();
    if !fixture.status.success() {
        let stderr = String::from_utf8_lossy(&fixture.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py selection fixture failed: {stderr}");
    }
    let expected = std::fs::read_to_string(&out_path).unwrap();
    let file = File::open(&path).unwrap();
    let mut span_cases = 0;
    for ((name, shape, selection), line) in plan.iter().zip(expected.lines()) {
        let columns: Vec<&str> = line.split('|').collect();
        let dataset = file.dataset(name).unwrap();
        if matches!(selection, Selection::Spans(_)) {
            span_cases += 1;
        }
        if matches!(selection, Selection::None) {
            assert!(columns[0].is_empty(), "{name}: empty combination");
            continue;
        }
        let as_f64 = dataset.read_slice::<f64, _>(selection.clone()).unwrap();
        assert_eq!(as_f64, parse_values(columns[0]), "{name} f64 {selection:?}");
        let mut as_f32 = vec![0f32; as_f64.len()];
        dataset
            .read_selection_into(shape, selection, &mut as_f32)
            .unwrap();
        let as_f32: Vec<f64> = as_f32.into_iter().map(f64::from).collect();
        assert_eq!(as_f32, parse_values(columns[1]), "{name} f32 {selection:?}");
        if name.starts_with("i4") {
            let as_i64: Vec<f64> = dataset
                .read_slice::<i64, _>(selection.clone())
                .unwrap()
                .into_iter()
                .map(|v| v as f64)
                .collect();
            assert_eq!(as_i64, parse_values(columns[2]), "{name} i64 {selection:?}");
        }
    }
    assert!(span_cases > 0);
}

fn point_set(selection: &Selection, shape: &[u64]) -> BTreeSet<Vec<u64>> {
    let mut points = BTreeSet::new();
    selection
        .visit_points(shape, |point| {
            points.insert(point.to_vec());
            Ok(())
        })
        .unwrap();
    points
}

fn visited(selection: &Selection, shape: &[u64]) -> Vec<Vec<u64>> {
    let mut points = Vec::new();
    selection
        .visit_points(shape, |point| {
            points.push(point.to_vec());
            Ok(())
        })
        .unwrap();
    points
}

#[test]
fn hyperslab_set_operations_match_point_sets() {
    let mut rng = Lcg(42);
    for shape in [&[61u64][..], &[9, 23], &[5, 7, 11]] {
        for _ in 0..40 {
            let a = Selection::Hyperslab(random_hyperslab(&mut rng, shape));
            let b = match rng.next(3) {
                0 => a.clone(),
                1 => Selection::All,
                _ => Selection::Hyperslab(random_hyperslab(&mut rng, shape)),
            };
            let pa = point_set(&a, shape);
            let pb = point_set(&b, shape);
            let checks: [(Selection, BTreeSet<Vec<u64>>); 4] = [
                (
                    a.combine_or(&b, shape).unwrap(),
                    pa.union(&pb).cloned().collect(),
                ),
                (
                    a.combine_and(&b, shape).unwrap(),
                    pa.intersection(&pb).cloned().collect(),
                ),
                (
                    a.combine_xor(&b, shape).unwrap(),
                    pa.symmetric_difference(&pb).cloned().collect(),
                ),
                (
                    a.combine_and_not(&b, shape).unwrap(),
                    pa.difference(&pb).cloned().collect(),
                ),
            ];
            for (combined, expected) in checks {
                let expected: Vec<Vec<u64>> = expected.into_iter().collect();
                if expected.is_empty() {
                    assert_eq!(combined, Selection::None);
                    continue;
                }
                // Row-major order, as explicit points would give.
                assert_eq!(visited(&combined, shape), expected);
                assert_eq!(combined.selected_count(shape), Some(expected.len() as u64));
                let iterated: Vec<Vec<u64>> = combined.select_iter_init(shape).unwrap().collect();
                assert_eq!(iterated, expected);
                let mut encoded = Vec::new();
                combined.encode1_into(&mut encoded).unwrap();
                assert_eq!(Selection::select_deserialize(&encoded).unwrap(), combined);
                let mut block_points = 0u64;
                combined
                    .visit_hyperslab_blocks(shape, |start, end| {
                        block_points += start
                            .iter()
                            .zip(end)
                            .map(|(s, e)| e - s + 1)
                            .product::<u64>();
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(block_points, expected.len() as u64);
            }
        }
    }
}

#[test]
fn large_hyperslab_unions_stay_block_sized() {
    let shape = [3000u64, 3000];
    let a = Selection::Hyperslab(vec![
        HyperslabDim::new(0, 1, 1, 2000),
        HyperslabDim::new(0, 1, 1, 600),
    ]);
    let b = Selection::Hyperslab(vec![
        HyperslabDim::new(500, 1, 1, 2000),
        HyperslabDim::new(300, 1, 1, 600),
    ]);
    // Each operand has 1.2M points, above the old 1M materialization cap.
    let union = a.combine_or(&b, &shape).unwrap();
    let Selection::Spans(spans) = &union else {
        panic!("expected a span-tree union, got {union:?}");
    };
    assert_eq!(spans.nelem(), 2 * 1_200_000 - 1500 * 300);
    assert_eq!(union.selected_count(&shape), Some(spans.nelem()));
    assert_eq!(union.hyperslab_block_count(&shape), Some(3));
    let intersection = a.combine_and(&b, &shape).unwrap();
    assert_eq!(intersection.selected_count(&shape), Some(1500 * 300));
    let difference = union.combine_and_not(&intersection, &shape).unwrap();
    assert_eq!(
        difference.selected_count(&shape),
        Some(spans.nelem() - 1500 * 300)
    );
    let back = difference.combine_or(&intersection, &shape).unwrap();
    assert_eq!(back, union);
    let shifted = union.select_offset(&[1, 100]).unwrap();
    let mut start = Vec::new();
    let mut end = Vec::new();
    assert!(shifted.bounds_into(&shape, &mut start, &mut end));
    assert_eq!((start, end), (vec![1, 100], vec![2500, 999]));
}
