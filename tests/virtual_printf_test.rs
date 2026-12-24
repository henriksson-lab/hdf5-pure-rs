use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::{DatasetAccess, File, VdsMissingSourcePolicy, VdsView};

fn reference_fixture(dir: &Path, script: &str) -> bool {
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .current_dir(dir)
        .env_remove("HDF5_VDS_PREFIX")
        .output();
    let Ok(output) = output else {
        return false;
    };
    assert!(
        output.status.success(),
        "could not produce reference VDS data: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[test]
fn printf_source_file_pattern_can_include_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vds.h5");
    if !reference_fixture(
        dir.path(),
        r#"
import os
from pathlib import Path
import h5py
import numpy as np

base = Path.cwd()
parts = base / 'parts'
parts.mkdir()
for i in range(3):
    with h5py.File(parts / f'block-{i}.h5', 'w') as f:
        f['values'] = np.arange(i * 10, i * 10 + 4, dtype='<i4')

with h5py.File(base / 'vds.h5', 'w', libver=('v110', 'v110')) as f:
    for name, pattern in [('relative', 'parts/block-%b.h5'),
                          ('absolute', parts / 'block-%b.h5')]:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1, dtype='<i4'))
        virtual = h5py.h5s.create_simple((0,), (h5py.h5s.UNLIMITED,))
        virtual.select_hyperslab(start=(0,), stride=(4,),
                                 count=(h5py.h5s.UNLIMITED,), block=(4,))
        dcpl.set_virtual(virtual, os.fsencode(pattern), b'/values',
                         h5py.h5s.create_simple((4,)))
        h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((0,), (h5py.h5s.UNLIMITED,)),
                        dcpl=dcpl)

with h5py.File(base / 'vds.h5') as f:
    expected = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]
    for name in ('relative', 'absolute'):
        assert f[name].shape == (12,), name
        assert f[name][:].tolist() == expected, name
"#,
    ) {
        return;
    }

    let file = File::open(&path).unwrap();
    let first_missing = DatasetAccess::new().with_virtual_view(VdsView::FirstMissing);
    for name in ["relative", "absolute"] {
        let dataset = file.dataset(name).unwrap();
        let expected = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23];
        assert_eq!(dataset.shape().unwrap(), [12]);
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        assert_eq!(dataset.shape_with_access(&first_missing).unwrap(), [12]);
        assert_eq!(
            dataset.read_with_access::<i32>(&first_missing).unwrap(),
            expected
        );
    }
}

#[test]
fn printf_first_missing_clips_each_series_at_its_missing_block_start() {
    let dir = tempfile::tempdir().unwrap();
    if !reference_fixture(
        dir.path(),
        r#"
import h5py
import numpy as np

for prefix, objects in [
    ('row_a', [(0, [10, 11]), (1, [20, 21]), (2, [30, 31])]),
    ('row_b', [(0, [50, 51]), (2, [60, 61])]),
    ('column', [(0, [10, 11]), (1, [20, 21])]),
]:
    for index, values in objects:
        with h5py.File(f'{prefix}-{index}.h5', 'w') as f:
            f['values'] = np.asarray(values, dtype='<i4')

unlim = h5py.h5s.UNLIMITED
with h5py.File('vds.h5', 'w', libver=('v110', 'v110')) as f:
    for name, dims, max_dims, series in [
        ('same_axis', (2, 0), (2, unlim), [
            ((0, 0), (1, 3), (1, unlim), (1, 2), 'row_a'),
            ((1, 0), (1, 7), (1, unlim), (1, 2), 'row_b'),
        ]),
        ('different_axes', (5, 2), (unlim, unlim), [
            ((0, 0), (2, 1), (unlim, 1), (2, 1), 'column'),
            ((4, 1), (1, 3), (1, unlim), (1, 2), 'row_b'),
        ]),
    ]:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1, dtype='<i4'))
        for start, stride, count, block, prefix in series:
            virtual = h5py.h5s.create_simple(dims, max_dims)
            virtual.select_hyperslab(start=start, stride=stride, count=count, block=block)
            dcpl.set_virtual(virtual, f'{prefix}-%b.h5'.encode(), b'/values',
                             h5py.h5s.create_simple((2,)))
        h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple(dims, max_dims), dcpl=dcpl)

with h5py.File('vds.h5') as f:
    access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
    access.set_virtual_view(h5py.h5d.VDS_FIRST_MISSING)
    same = h5py.Dataset(h5py.h5d.open(f.id, b'same_axis', access))
    assert same.shape == (2, 7)
    assert same[:].tolist() == [[10, 11, -1, 20, 21, -1, 30], [50, 51, -1, -1, -1, -1, -1]]
    different = h5py.Dataset(h5py.h5d.open(f.id, b'different_axes', access))
    assert different.shape == (5, 4)
    assert different[:].tolist() == [[10, -1, -1, -1], [11, -1, -1, -1],
                                    [20, -1, -1, -1], [21, -1, -1, -1], [-1, 50, 51, -1]]
"#,
    ) {
        return;
    }

    let file = File::open(dir.path().join("vds.h5")).unwrap();
    let access = DatasetAccess::new().with_virtual_view(VdsView::FirstMissing);
    for (name, shape, expected) in [
        (
            "same_axis",
            [2, 7],
            &[10, 11, -1, 20, 21, -1, 30, 50, 51, -1, -1, -1, -1, -1][..],
        ),
        (
            "different_axes",
            [5, 4],
            &[
                10, -1, -1, -1, 11, -1, -1, -1, 20, -1, -1, -1, 21, -1, -1, -1, -1, 50, 51, -1,
            ][..],
        ),
    ] {
        let dataset = file.dataset(name).unwrap();
        assert_eq!(dataset.shape_with_access(&access).unwrap(), shape);
        assert_eq!(dataset.read_with_access::<i32>(&access).unwrap(), expected);
    }
}

#[test]
fn printf_file_blocks_require_the_mapped_dataset() {
    let dir = tempfile::tempdir().unwrap();
    if !reference_fixture(
        dir.path(),
        r#"
from pathlib import Path
import h5py
import numpy as np

root = Path.cwd()
bounds = ('v110', 'v110')
u = h5py.h5s.UNLIMITED
for series, blocks in [
    ('sparse', [(0, 'data'), (2, 'data')]),
    ('trailing', [(0, 'data'), (1, 'data'), (2, 'other')]),
    ('leading', [(0, None), (1, 'data')]),
]:
    for index, name in blocks:
        with h5py.File(root / f'{series}-{index}.h5', 'w', libver=bounds) as f:
            if name is None:
                f.create_group('data')
            else:
                values = np.arange(index * 10 + 1, index * 10 + 7, dtype='<i4').reshape(2, 3)
                f.create_dataset(name, data=values)

with h5py.File('vds.h5', 'w', libver=bounds) as f:
    for series in ['sparse', 'trailing', 'leading']:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1, dtype='<i4'))
        virtual = h5py.h5s.create_simple((2, 0), (2, u))
        virtual.select_hyperslab(start=(0, 1), stride=(1, 5), count=(1, u), block=(2, 3))
        dcpl.set_virtual(virtual, str(root / f'{series}-%b.h5').encode(), b'/data',
                         h5py.h5s.create_simple((2, 3)))
        h5py.h5d.create(f.id, series.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((2, 0), (2, u)), dcpl=dcpl)

last = {
    'sparse': [[-1, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, 21, 22, 23],
               [-1, 4, 5, 6, -1, -1, -1, -1, -1, -1, -1, 24, 25, 26]],
    'trailing': [[-1, 1, 2, 3, -1, -1, 11, 12, 13],
                 [-1, 4, 5, 6, -1, -1, 14, 15, 16]],
    'leading': [[-1, -1, -1, -1, -1, -1, 11, 12, 13],
                [-1, -1, -1, -1, -1, -1, 14, 15, 16]],
}
first = {
    'sparse': [[-1, 1, 2, 3, -1, -1], [-1, 4, 5, 6, -1, -1]],
    'trailing': [row + [-1, -1] for row in last['trailing']],
    'leading': [[], []],
}
for view, expected in [(h5py.h5d.VDS_LAST_AVAILABLE, last), (h5py.h5d.VDS_FIRST_MISSING, first)]:
    with h5py.File('vds.h5', 'r') as f:
        access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        access.set_virtual_view(view)
        if view == h5py.h5d.VDS_LAST_AVAILABLE:
            access.set_virtual_printf_gap(1)
        for series, values in expected.items():
            dataset = h5py.Dataset(h5py.h5d.open(f.id, series.encode(), access))
            assert dataset.shape == (2, len(values[0])), (series, dataset.shape)
            actual = dataset[:] if values[0] else np.empty((2, 0), dtype='<i4')
            assert actual.tolist() == values, (series, actual.tolist())
            (root / f'{series}-{view}.raw').write_bytes(actual.astype('<i4').tobytes())
            dataset.id.close()
"#,
    ) {
        return;
    }

    let file = File::open(dir.path().join("vds.h5")).unwrap();
    for (view, raw_view, widths) in [
        (VdsView::LastAvailable, 1, [14, 9, 9]),
        (VdsView::FirstMissing, 0, [6, 11, 0]),
    ] {
        // The h5py reference uses a printf gap of 1 for the last-available view.
        let gap = u64::from(view == VdsView::LastAvailable);
        let access = DatasetAccess::new()
            .with_virtual_view(view)
            .with_virtual_printf_gap(gap)
            .with_virtual_missing_source_policy(VdsMissingSourcePolicy::Fill);
        for (series, width) in ["sparse", "trailing", "leading"].into_iter().zip(widths) {
            let dataset = file.dataset(series).unwrap();
            assert_eq!(
                dataset.shape_with_access(&access).unwrap(),
                [2, width],
                "{series}"
            );
            assert_eq!(
                dataset.read_raw_with_access(&access).unwrap(),
                std::fs::read(dir.path().join(format!("{series}-{raw_view}.raw"))).unwrap(),
                "{series}"
            );
        }
    }
    let trailing = file.dataset("trailing").unwrap();
    assert_eq!(trailing.shape().unwrap(), [2, 9]);
    assert_eq!(
        trailing.read_slice::<i32, _>((.., 6..9)).unwrap(),
        [11, 12, 13, 14, 15, 16]
    );
}
