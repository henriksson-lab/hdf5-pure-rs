use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use hdf5_pure_rust::{Error, File};

fn check_visits(visit: impl FnOnce() + Send + 'static) {
    let (done, wait) = channel();
    let worker = std::thread::spawn(move || {
        visit();
        done.send(()).unwrap();
    });
    match wait.recv_timeout(Duration::from_secs(10)) {
        Ok(()) | Err(RecvTimeoutError::Disconnected) => worker.join().unwrap(),
        Err(RecvTimeoutError::Timeout) => panic!("same-file metadata reads did not finish"),
    }
}

#[test]
fn group_visitors_can_resolve_members_from_the_same_file() {
    check_visits(|| {
        for (fixture, path) in [
            ("group_old.h5", "/"),
            ("groups_and_links.h5", "/a"),
            ("dense_group_cases.h5", "/creation_order_tracked"),
        ] {
            let file = File::open(format!("tests/data/hdf5_ref/{fixture}")).unwrap();
            let group = file.group(path).unwrap();
            let names = group.member_names().unwrap();
            assert!(!names.is_empty());

            let mut observed = Vec::new();
            group
                .visit_member_names(|name| {
                    assert!(group.link_exists(name)?);
                    observed.push(name.to_owned());
                    Ok(())
                })
                .unwrap();
            assert_eq!(observed, names, "{fixture}");

            let mut calls = 0;
            let error = group
                .visit_members(|name, _| {
                    assert!(group.link_exists(name)?);
                    calls += 1;
                    Err(Error::Other("stop visiting".into()))
                })
                .unwrap_err();
            assert_eq!(calls, 1);
            assert!(matches!(error, Error::Other(message) if message == "stop visiting"));

            group
                .with_linkval(&names[0], |_| {
                    assert!(group.link_exists(&names[0])?);
                    Ok(())
                })
                .unwrap();
        }
    });
}

#[test]
fn chunk_visitors_can_read_metadata_from_the_same_dataset() {
    check_visits(|| {
        for (fixture, name) in [
            ("v1_btree_3d_chunks", "btree_v1_3d"),
            ("v4_fixed_array_chunks", "fixed_array"),
            ("v4_extensible_array_chunks", "extensible_array"),
            ("v4_btree2_chunks", "btree_v2"),
            ("v4_implicit_2d_edge_chunks", "implicit_2d_edge"),
            (
                "filtered_single_chunk_filter_mask",
                "filtered_single_chunk_filter_mask",
            ),
        ] {
            let file = File::open(format!("tests/data/hdf5_ref/{fixture}.h5")).unwrap();
            let dataset = file.dataset(name).unwrap();
            let mut calls = 0;
            dataset
                .visit_chunk_infos(|offset, _, _, _| {
                    let shape = dataset.shape()?;
                    assert_eq!(shape.len(), offset.len());
                    assert!(offset.iter().zip(shape).all(|(&index, dim)| index < dim));
                    calls += 1;
                    Ok(())
                })
                .unwrap();
            assert!(calls > 0, "{fixture}");
            assert_eq!(calls, dataset.num_chunks().unwrap());
        }
    });
}
