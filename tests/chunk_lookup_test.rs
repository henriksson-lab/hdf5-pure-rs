//! Selections find their chunks through the chunk index; for every type of
//! index they have to agree with a read of the whole dataset.

use hdf5_pure_rust::File;

const DIMS: [usize; 2] = [120, 30];

fn check_file(name: &str, expected_datasets: usize) {
    let file = File::open(format!("tests/data/hdf5_ref/{name}")).unwrap();
    let names = file.group("/").unwrap().member_names().unwrap();
    assert_eq!(names.len(), expected_datasets);
    for name in names {
        let dataset = file.dataset(&name).unwrap();
        let whole = dataset.read::<i32>().unwrap();
        assert_eq!(whole.len(), DIMS[0] * DIMS[1]);
        // The files have their row-major index as values, or -5 where nothing was written
        for (index, &value) in whole.iter().enumerate() {
            let unwritten = name.ends_with("_sparse") && value == -5;
            assert!(value == index as i32 || unwritten, "{name} at {index}");
        }

        let mut state = 1u64;
        let mut random = |limit: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % limit
        };
        for round in 0..150 {
            // Both a few chunks, looked up one by one, and most of them
            let longest = if round % 3 == 0 { DIMS } else { [6, 12] };
            let start = [random(DIMS[0]), random(DIMS[1])];
            let end = [0, 1].map(|dim| (start[dim] + 1 + random(longest[dim])).min(DIMS[dim]));
            let expected: Vec<i32> = (start[0]..end[0])
                .flat_map(|row| &whole[row * DIMS[1] + start[1]..row * DIMS[1] + end[1]])
                .copied()
                .collect();
            let selection = (start[0]..end[0], start[1]..end[1]);
            let read = dataset.read_slice::<i32, _>(selection.clone()).unwrap();
            assert_eq!(read, expected, "{name} {selection:?}");
        }
    }
}

#[test]
fn selections_agree_with_whole_reads_for_v4_chunk_indexes() {
    check_file("chunk_lookup_index_types.h5", 13);
}

#[test]
fn selections_agree_with_whole_reads_for_v1_btrees() {
    check_file("chunk_lookup_btree_v1.h5", 4);
}
