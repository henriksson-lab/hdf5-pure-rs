//! Regressions for the file-level audit (audit 4): file locking and the
//! open-file table, file-space defaults, FCPL/FAPL/plist validation, library
//! version bounds, file size, superblock-extension properties, group creation
//! properties, drop-finalization, close degrees and empty member names.

use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_pure_rust::engine::writer::{CompoundFieldSpec, DtypeSpec};
use hdf5_pure_rust::hl::plist::file_access::FileAccess;
use hdf5_pure_rust::hl::plist::file_create::FileCreate;
use hdf5_pure_rust::{
    DataTransfer, File, FileCloseDegree, FileSpaceStrategy, LibverBound, LinkAccess, MutableFile,
    ObjectCopy, ObjectCreate, SharedMessageIndex, WritableFile,
};

const H5_INSTALL: &str = "/data/henriksson/github/claude/hdf5-pure-rust/hdf5-target/install";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/hdf5_ref")
        .join(name)
}

fn write_small_file(path: &Path) {
    let mut wf = WritableFile::create(path).unwrap();
    wf.new_dataset_builder("x")
        .shape(&[4])
        .write(&[1i32, 2, 3, 4])
        .unwrap();
    wf.close().unwrap();
}

fn read_x(file: &File) -> Vec<i32> {
    file.dataset("x").unwrap().read::<i32>().unwrap()
}

fn h5dump(path: &Path, env: &[(&str, &str)]) -> Option<std::process::Output> {
    let bin = Path::new(H5_INSTALL).join("bin/h5dump");
    if !bin.exists() {
        return None;
    }
    let mut cmd = Command::new(bin);
    cmd.env("LD_LIBRARY_PATH", Path::new(H5_INSTALL).join("lib"))
        .arg("-H")
        .arg(path);
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().ok()
}

fn h5py(script: &str, path: &Path) -> Option<String> {
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named") {
            return None;
        }
        panic!("h5py script failed: {stderr}");
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

// ---------------------------------------------------------------- #3 locking

#[test]
fn create_refuses_truncating_a_file_open_in_this_process() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("open.h5");
    write_small_file(&path);

    let reader = File::open(&path).unwrap();
    let err = File::create(&path).err().expect("truncate of open file");
    assert!(
        err.to_string().contains("already open"),
        "unexpected error: {err}"
    );
    assert!(WritableFile::create(&path).is_err());
    assert!(File::create_excl(&path).is_err());
    // Contents are untouched.
    assert_eq!(read_x(&reader), [1, 2, 3, 4]);
    drop(reader);

    // Once closed the file can be recreated.
    File::create(&path).unwrap();
}

#[test]
fn read_write_open_refused_while_open_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ro.h5");
    write_small_file(&path);

    let reader = File::open(&path).unwrap();
    let err = MutableFile::open_rw(&path)
        .err()
        .expect("rdwr after rdonly");
    assert!(
        err.to_string().contains("already open for read-only"),
        "{err}"
    );
    assert!(File::open_rw(&path).is_err());
    // A second read-only open shares the file (H5F_sfile semantics).
    let second = File::open(&path).unwrap();
    assert_eq!(read_x(&second), [1, 2, 3, 4]);
    drop((reader, second));

    // Read-only opens while open read-write share it, as in libhdf5.
    let writer = MutableFile::open_rw(&path).unwrap();
    let second_writer = MutableFile::open_rw(&path).unwrap();
    let reader = File::open(&path).unwrap();
    assert_eq!(read_x(&reader), [1, 2, 3, 4]);
    drop((writer, second_writer, reader));
}

#[test]
fn locked_file_is_refused_unless_locking_is_disabled() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("locked.h5");
    write_small_file(&path);

    // A separate open file description stands in for another process.
    let other = std::fs::File::open(&path).unwrap();
    other.try_lock().unwrap();

    let err = File::open(&path).err().expect("open of locked file");
    assert!(err.to_string().contains("unable to lock the file"), "{err}");
    assert!(WritableFile::create(&path).is_err());
    // The refused create did not truncate the file.
    other.unlock().unwrap();
    other.try_lock_shared().unwrap();
    assert!(MutableFile::open_rw(&path).is_err());
    {
        let file = File::open(&path).unwrap();
        assert_eq!(read_x(&file), [1, 2, 3, 4]);
    }
    other.unlock().unwrap();
    other.try_lock().unwrap();

    let mut fapl = FileAccess::default();
    fapl.set_file_locking(false, false);
    let mut builder = File::with_options();
    builder.set_fapl(&fapl).unwrap();
    let file = builder.open(&path).unwrap();
    assert_eq!(read_x(&file), [1, 2, 3, 4]);
    assert_eq!(file.access_plist().file_locking(), (false, false));
    drop(file);
    other.unlock().unwrap();
}

#[test]
fn locks_interoperate_with_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interop.h5");
    write_small_file(&path);

    let writer = MutableFile::open_rw(&path).unwrap();
    let Some(out) = h5dump(&path, &[]) else {
        return;
    };
    assert!(!out.status.success(), "h5dump opened a write-locked file");
    let out = h5dump(&path, &[("HDF5_USE_FILE_LOCKING", "FALSE")]).unwrap();
    assert!(out.status.success(), "h5dump with locking disabled failed");
    drop(writer);

    // Shared read locks coexist.
    let reader = File::open(&path).unwrap();
    let out = h5dump(&path, &[]).unwrap();
    assert!(out.status.success(), "h5dump refused a read-locked file");
    drop(reader);
}

// ------------------------------------------------------------ #4 file space

#[test]
fn file_space_default_is_fsm_aggr_and_aggregate_is_persisted() {
    assert_eq!(
        FileCreate::default().file_space(),
        (FileSpaceStrategy::FreeSpaceManager, false, 1)
    );
    let dir = tempfile::tempdir().unwrap();

    let default_path = dir.path().join("default.h5");
    write_small_file(&default_path);
    let file = File::open(&default_path).unwrap();
    assert_eq!(
        file.create_plist().file_space(),
        (FileSpaceStrategy::FreeSpaceManager, false, 1)
    );
    drop(file);

    let aggr_path = dir.path().join("aggr.h5");
    let mut builder = File::with_options();
    builder
        .fcpl()
        .set_file_space(FileSpaceStrategy::Aggregate, false, 1);
    drop(builder.create(&aggr_path).unwrap());
    let file = File::open(&aggr_path).unwrap();
    assert_eq!(
        file.create_plist().file_space(),
        (FileSpaceStrategy::Aggregate, false, 1)
    );
    drop(file);

    let script = "import h5py,sys\n\
        for p in sys.argv[1:]:\n    f=h5py.File(p,'r'); print(f.id.get_create_plist().get_file_space_strategy()[0])";
    if let Some(out) = h5py(script, &aggr_path) {
        assert_eq!(out, "2", "libhdf5 must see H5F_FSPACE_STRATEGY_AGGR");
    }
    if let Some(out) = h5py(script, &default_path) {
        assert_eq!(out, "0", "libhdf5 must see H5F_FSPACE_STRATEGY_FSM_AGGR");
    }
}

// --------------------------------------------------------- #5 / #6 FCPL

#[test]
fn page_size_below_512_is_refused() {
    let mut fcpl = FileCreate::default();
    assert!(!fcpl.set_file_space_page_size(100));
    assert!(!fcpl.set_file_space_page_size(511));
    assert_eq!(fcpl.file_space_page_size(), 4096);
    assert!(fcpl.set_file_space_page_size(512));
    assert_eq!(fcpl.file_space_page_size(), 512);

    let dir = tempfile::tempdir().unwrap();
    let result = WritableFile::create_with_options(
        dir.path().join("page100.h5"),
        0,
        2,
        8,
        8,
        FileSpaceStrategy::Page,
        false,
        1,
        100,
    );
    assert!(result.is_err());
}

#[test]
fn fcpl_setters_apply_libhdf5_checks() {
    let mut fcpl = FileCreate::default();
    assert!(!fcpl.set_shared_mesg_nindexes(usize::MAX));
    assert!(!fcpl.set_shared_mesg_nindexes(9));
    assert_eq!(fcpl.shared_mesg_nindexes(), 0);
    assert!(fcpl.set_shared_mesg_nindexes(8));
    assert_eq!(fcpl.shared_mesg_nindexes(), 8);

    let bad_flags = SharedMessageIndex {
        message_type_flags: 0xffff,
        minimum_message_size: 0,
    };
    assert!(!fcpl.set_shared_mesg_index(0, bad_flags));
    let good = SharedMessageIndex {
        message_type_flags: FileCreate::SHARED_MESG_ALL_FLAG,
        minimum_message_size: 10,
    };
    assert!(fcpl.set_shared_mesg_index(0, good));

    assert!(!fcpl.set_shared_mesg_phase_change(10, 9000));
    assert!(!fcpl.set_shared_mesg_phase_change(10, 12));
    assert!(!fcpl.set_shared_mesg_phase_change(6000, 10));
    assert_eq!(fcpl.shared_mesg_phase_change(), (50, 40));
    assert!(fcpl.set_shared_mesg_phase_change(0, 1));
    assert_eq!(fcpl.shared_mesg_phase_change(), (0, 0));

    // sym_k: zero leaves a value unchanged; 2*ik >= 65536 is refused.
    assert!(fcpl.set_sym_k(0, 0));
    assert_eq!(fcpl.sym_k(), (16, 4));
    assert!(fcpl.set_sym_k(20, 0));
    assert_eq!(fcpl.sym_k(), (20, 4));
    assert!(!fcpl.set_sym_k(32768, 8));
    assert_eq!(fcpl.sym_k(), (20, 4));

    assert!(!fcpl.set_istore_k(0));
    assert!(!fcpl.set_istore_k(32768));
    assert_eq!(fcpl.istore_k(), 32);
    assert!(fcpl.set_istore_k(32767));
}

// ------------------------------------------------------------ #7 libver

#[test]
fn libver_bounds_are_validated_and_honoured_at_create() {
    let mut fapl = FileAccess::default();
    assert!(!fapl.set_libver_bounds(LibverBound::Latest, LibverBound::Earliest));
    assert!(!fapl.set_libver_bounds(LibverBound::Earliest, LibverBound::Earliest));
    assert!(!fapl.set_libver_bounds(LibverBound::V114, LibverBound::V110));
    assert_eq!(
        fapl.libver_bounds(),
        (LibverBound::Earliest, LibverBound::Latest)
    );
    assert!(fapl.set_libver_bounds(LibverBound::V200, LibverBound::Latest));
    assert!(fapl.set_libver_bounds(LibverBound::Earliest, LibverBound::V18));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18.h5");
    let mut builder = File::with_options();
    builder.set_fapl(&fapl).unwrap();
    let file = builder.create(&path).unwrap();
    assert_eq!(file.superblock().version, 2);
    drop(file);
    if let Some(out) = h5dump(&path, &[]) {
        assert!(out.status.success());
    }

    // The 1.10-format file-space message is out of bounds for V18.
    let mut builder = File::with_options();
    builder.set_fapl(&fapl).unwrap();
    builder
        .fcpl()
        .set_file_space(FileSpaceStrategy::Page, false, 1);
    assert!(builder.create(dir.path().join("v18_page.h5")).is_err());

    // Chunked datasets need layout v4 (1.10), refused under V18.
    let mut wf = WritableFile::create_with_access(dir.path().join("v18_chunk.h5"), &fapl).unwrap();
    let chunked = wf
        .new_dataset_builder("c")
        .shape(&[8])
        .chunk(&[4])
        .write(&[0i32; 8]);
    assert!(chunked.is_err());
    wf.new_dataset_builder("x")
        .shape(&[4])
        .write(&[1i32, 2, 3, 4])
        .unwrap();
    let file = wf.close().unwrap();
    assert_eq!(file.superblock().version, 2);
    assert_eq!(read_x(&file), [1, 2, 3, 4]);

    // A low bound of V110 or later forces superblock v3.
    let mut fapl = FileAccess::default();
    assert!(fapl.set_libver_bounds(LibverBound::V110, LibverBound::Latest));
    let wf = WritableFile::create_with_access(dir.path().join("v110.h5"), &fapl).unwrap();
    assert_eq!(wf.close().unwrap().superblock().version, 3);
}

// --------------------------------------------------------- #8 file size

#[test]
fn file_size_includes_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub.h5");
    let mut wf = WritableFile::create_with_userblock(&path, 512).unwrap();
    wf.new_dataset_builder("x")
        .shape(&[4])
        .write(&[1i32, 2, 3, 4])
        .unwrap();
    let file = wf.close().unwrap();
    let on_disk = std::fs::metadata(&path).unwrap().len();
    assert_eq!(file.userblock(), 512);
    assert_eq!(file.file_size().unwrap(), on_disk);
    assert_eq!(file.size(), on_disk);
}

// ---------------------------------------- #9 superblock-extension K / info

#[test]
fn create_plist_reads_btree_k_and_info_reports_extension_sizes() {
    // Written by libhdf5 2.4.0 with istore_k=64, sym_k=(20,8), two SOHM list
    // indexes (max list 30), libver latest. libhdf5 reports super_ext=115,
    // sohm hdr=68, msgs index_size=1036, filesize=390.
    let file = File::open(fixture("audit4_file_btree_k_sohm.h5")).unwrap();
    let fcpl = file.create_plist();
    assert_eq!(fcpl.istore_k(), 64);
    assert_eq!(fcpl.sym_k(), (20, 8));
    assert_eq!(fcpl.shared_mesg_nindexes(), 2);
    let info = file.info().unwrap();
    assert_eq!(info.superblock.extension_size, 115);
    assert_eq!(info.shared_messages.header_size, 68);
    assert_eq!(info.shared_messages.message_info_size, 1036);
    assert_eq!(file.file_size().unwrap(), 390);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.h5");
    write_small_file(&path);
    let info = File::open(&path).unwrap().info().unwrap();
    assert_eq!(info.superblock.extension_size, 0);
    assert_eq!(info.shared_messages.header_size, 0);
}

// ---------------------------------------------------- #10 group plist

#[test]
fn group_create_plist_reads_group_messages() {
    // libhdf5 2.4.0 reports (H5Gget_create_plist):
    //   tracked: link_order=3 attr_order=3 link_phase=(8,6) est=(4,8) attr_phase=(8,6) track_times=1
    //   custom:  link_order=1 attr_order=0 link_phase=(20,10) est=(12,30) attr_phase=(5,3) track_times=0
    //   plain:   defaults
    let file = File::open(fixture("audit4_file_gcpl.h5")).unwrap();
    let tracked = file.group("tracked").unwrap().create_plist().unwrap();
    assert_eq!(tracked.link_creation_order(), 3);
    assert_eq!(tracked.attr_creation_order(), 3);
    assert_eq!(tracked.link_phase_change(), (8, 6));
    assert_eq!(tracked.est_link_info(), (4, 8));
    assert!(tracked.obj_track_times());

    let custom = file.group("custom").unwrap().create_plist().unwrap();
    assert_eq!(custom.link_creation_order(), 1);
    assert_eq!(custom.attr_creation_order(), 0);
    assert_eq!(custom.link_phase_change(), (20, 10));
    assert_eq!(custom.est_link_info(), (12, 30));
    assert_eq!(custom.attr_phase_change(), (5, 3));
    assert!(!custom.obj_track_times());

    let plain = file.group("plain").unwrap().create_plist().unwrap();
    assert_eq!(plain, ObjectCreate::default());
}

// ------------------------------------------------ #11 drop finalizes

#[test]
fn dropped_writable_file_is_finalized() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dropped.h5");
    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("x")
            .shape(&[4])
            .write(&[1i32, 2, 3, 4])
            .unwrap();
        let mut group = wf.create_group("g").unwrap();
        group
            .new_dataset_builder("y")
            .shape(&[2])
            .write(&[5u8, 6])
            .unwrap();
    }
    let file = File::open(&path).unwrap();
    assert_eq!(read_x(&file), [1, 2, 3, 4]);
    assert_eq!(file.dataset("g/y").unwrap().read::<u8>().unwrap(), [5, 6]);

    // flush followed by drop finalizes once more without damage.
    drop(file);
    let path = dir.path().join("flushed.h5");
    {
        let mut wf = WritableFile::create(&path).unwrap();
        wf.new_dataset_builder("x")
            .shape(&[4])
            .write(&[1i32, 2, 3, 4])
            .unwrap();
        wf.flush().unwrap();
    }
    assert_eq!(read_x(&File::open(&path).unwrap()), [1, 2, 3, 4]);
}

// ---------------------------------------------- #12 close degree

fn open_with_degree(path: &Path, degree: FileCloseDegree) -> File {
    let mut fapl = FileAccess::default();
    fapl.set_fclose_degree(degree);
    let mut builder = File::with_options();
    builder.set_fapl(&fapl).unwrap();
    builder.open(path).unwrap()
}

#[test]
fn close_degree_semi_and_strong() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("degree.h5");
    write_small_file(&path);

    let file = open_with_degree(&path, FileCloseDegree::Semi);
    let ds = file.dataset("x").unwrap();
    let err = file.close().expect_err("semi close with open dataset");
    assert!(err.to_string().contains("objects still open"), "{err}");
    drop(ds);
    let file = open_with_degree(&path, FileCloseDegree::Semi);
    file.close().unwrap();

    let file = open_with_degree(&path, FileCloseDegree::Strong);
    let ds = file.dataset("x").unwrap();
    file.close().unwrap();
    assert!(
        ds.read::<i32>().is_err(),
        "dataset readable after strong close"
    );
    // The file is really closed: it is no longer in the open-file table.
    File::create(&path).unwrap();
    drop(ds);
    write_small_file(&path);

    let file = open_with_degree(&path, FileCloseDegree::Weak);
    let ds = file.dataset("x").unwrap();
    file.close().unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), [1, 2, 3, 4]);
}

// ---------------------------------------- #13 empty member names

#[test]
fn empty_compound_and_enum_member_names_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut wf = WritableFile::create(dir.path().join("names.h5")).unwrap();
    let compound = DtypeSpec::Compound {
        size: 4,
        fields: vec![CompoundFieldSpec {
            name: String::new(),
            offset: 0,
            dtype: DtypeSpec::I32,
        }],
    };
    let err = wf
        .new_dataset_builder("c")
        .shape(&[1])
        .write_raw_with_dtype(compound, &[0u8; 4])
        .expect_err("empty compound member name");
    assert!(err.to_string().contains("no name"), "{err}");

    let enumeration = DtypeSpec::Enum {
        base: Box::new(DtypeSpec::U8),
        members: vec![(String::new(), 0)],
    };
    assert!(wf
        .new_dataset_builder("e")
        .shape(&[1])
        .write_raw_with_dtype(enumeration, &[0u8])
        .is_err());
}

// ---------------------------------------- #14 plist validations

#[test]
fn property_list_defaults_and_validation() {
    let mut lapl = LinkAccess::default();
    assert_eq!(lapl.nlinks(), 16);
    assert!(!lapl.set_nlinks(0));
    assert_eq!(lapl.nlinks(), 16);
    assert!(lapl.set_nlinks(3));

    let mut dxpl = DataTransfer::default();
    assert_eq!(dxpl.buffer().0, 1024 * 1024);
    assert!(!dxpl.set_buffer(0));
    assert!(!dxpl.set_btree_ratios(-1.0, 2.0, 7.0));
    assert_eq!(dxpl.btree_ratios(), (0.1, 0.5, 0.9));
    assert!(dxpl.set_btree_ratios(0.0, 1.0, 0.5));
    assert!(!dxpl.set_hyper_vector_size(0));
    assert_eq!(dxpl.hyper_vector_size(), 1024);

    let mut ocpypl = ObjectCopy::default();
    assert!(!ocpypl.set_copy_object(0xffff_ffff));
    assert!(ocpypl.set_copy_object(ObjectCopy::COPY_ALL));

    let mut fapl = FileAccess::default();
    assert!(!fapl.set_cache(0, 521, 1024, 7.5));
    assert!(!fapl.set_cache(0, 521, 1024, f64::NAN));
    assert_eq!(fapl.cache().3, 0.75);

    let mut ocpl = ObjectCreate::default();
    assert!(!ocpl.set_attr_phase_change(5, 100));
    assert!(!ocpl.set_attr_phase_change(70000, 1));
    assert_eq!(ocpl.attr_phase_change(), (8, 6));
    assert!(!ocpl.set_link_phase_change(70000, 1));
    assert!(!ocpl.set_est_link_info(70000, 70000));
    assert!(!ocpl.set_attr_creation_order(2));
    assert!(ocpl.set_attr_creation_order(3));
    assert!(!ocpl.set_link_creation_order(2));
    assert!(ocpl.set_link_creation_order(1));
}
