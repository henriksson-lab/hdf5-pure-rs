# Upstream sync tracking: 62701c4 → 0419178bd24

Plan: [upstream_sync_plan.md](upstream_sync_plan.md). Status: `todo` / `ported` /
`merged-into <sha>` / `N/A`. The rust commit column is filled by `scripts/upstream-sync-mark.py --fill-commits`
from the `Upstream:` lines of hdf5-pure-rust commit messages. Status/note are set with
`scripts/upstream-sync-mark.py < sha|status|note lines`. Each later sync appends a
section with `scripts/upstream-sync-table.py --range BASE..TARGET --append`.

## Range 62701c4c7977 → e31c05781f

| upstream | date | title | batch | status | note | rust commit |
|---|---|---|---|---|---|---|
| f010df9fe6 | 2026-04-13 | Make JAR dep paths modifiable (#6331) | - | N/A | no src/: CMakeInstallation.cmake, CMakeLists.txt, docs, java, release_docs | |
| 53ef614d9e | 2026-04-20 | chore: fix typo in H5pubconf.h.in (#6368) | - | N/A | build config header | |
| 877fb52e33 | 2026-04-21 | ci: update h5py (#6369) | - | N/A | no src/: .github | |
| d7f7e81567 | 2026-04-26 | To match the values in Table 1 to those of the original pdf. (#6381) | - | N/A | no src/: docs | |
| c478c6e35f | 2026-04-26 | Pin BLOSC2 git fetch to versioned tag (#6380) | - | N/A | no src/: config | |
| f858615b70 | 2026-04-28 | Revert "Pin BLOSC2 git fetch to versioned tag (#6380)" (#6384) | - | N/A | no src/: config | |
| d926e3cbd0 | 2026-04-29 | Various fixes to handling of chunk buffers (#6184) | B2 | ported | already present: every chunk read passes expected_len and filters::validate_expected_len enforces exact unfiltered size; buffer-size bookkeeping (H5Z_pipeline buf_size, deflate buf_size, chunk copy bkg) N/A with Vec | a54c8ce |
| 4606f0e770 | 2026-04-30 | Address problem links (#6387) | - | N/A | no src/: .github, docs | |
| 4fbe22a896 | 2026-05-01 | ci: remove EOL OS versions from workflows (#6388) | - | N/A | no src/: .github | |
| 6e6273e573 | 2026-05-02 | Bump the github-actions group with 13 updates (#6393) | - | N/A | no src/: .github | |
| 86bdc78365 | 2026-05-06 | ✨[Feature] Digital Signature Verification for HDF5 Plugins (#6198) | B9 | ported | engine/plugin_signature.rs behind the off-by-default `plugin-signatures` feature (rsa + sha2 crates); H5PL__open verifies when enabled; h5sign tool and CMake/CI not ported; tests/plugin_signature_test.rs signs with the openssl CLI | 8cfc332 |
| b33b9bff3f | 2026-05-06 | ci: skip signed-plugins workflow for doc-only changes (#6398) | - | N/A | no src/: .github | |
| efe6bd838b | 2026-05-07 | Add HDF5 filter plugins testing badge (#6397) | - | N/A | no src/: README.md | |
| 72b352bd7f | 2026-05-08 | fix: zlib-ng build error on mingw (#6402) | B3 | N/A | zlib-ng build fix on mingw | |
| 7acc58fc86 | 2026-05-12 | CMake: Preserve _GNU_SOURCE in CMAKE_REQUIRED_DEFINITIONS for MinGW/Cygwin (#6396) | - | N/A | no src/: config | |
| 96750d6eda | 2026-05-14 | CI: remove redundant macOS brew installs for ninja and curl (#6406) | - | N/A | no src/: .github | |
| cbb2075175 | 2026-05-18 | test(swmr): remove test directory before creating a new one (#6404) | - | N/A | no src/: test | |
| 013e9cc90c | 2026-05-19 | config/HDF5UseZLIB.cmake: resolve ALIASED_TARGET before re-aliasing (#6408) | - | N/A | no src/: config | |
| 853451a3a7 | 2026-05-22 | HL: Fix prefix-match bugs in H5TB field lookup and H5DS/H5IM CLASS checks (#6371) | - | N/A | no src/: hl, release_docs | |
| 00af022f1e | 2026-05-26 | Change h5repack low library bound to H5F_LIBVER_V18 (#6352) | - | N/A | no src/: release_docs, tools | |
| 3fa6ed6e9d | 2026-05-28 | Validate VL datatype type during decode and check file pointer in H5T_set_loc (#6395) | B1 | ported | already present: VL type check in datatype.rs + H5O__dtype_decode_helper; H5T_set_loc has no file ptr | 8c221ab |
| eea5be1df4 | 2026-05-28 | Add flag -Mnovect for compiling test/dt_arith.c  (#6415) | - | N/A | no src/: .github | |
| 29638af033 | 2026-05-29 | ci(openbsd): update version from 7.8 to 7.9 (#6417) | - | N/A | no src/: .github | |
| 8a2fb792ef | 2026-05-31 | tf.F90: Comment fix only, remove incorrect names (#6420) | - | N/A | no src/: fortran | |
| 322d9366d8 | 2026-06-01 | fix(H5Zdeflate): suppress C4267 warning by casting nbytes to uLong for compressBound (#6411) | B3 | N/A | MSVC C4267 warning cast in deflate | |
| e4c16e9fca | 2026-06-02 | Fortran: simplify H5config_f.inc.cmake to use #cmakedefine directly (#6423) | - | N/A | Fortran/build config | |
| 58b87ef4ae | 2026-06-03 | Test sec2 metadata block size for all libver bounds (#6427) | - | N/A | no src/: tools | |
| 71b4aba68d | 2026-06-03 | Bump the github-actions group with 12 updates (#6429) | - | N/A | no src/: .github | |
| a957dd480d | 2026-06-03 | Improve HDF5_BUILD_PARALLEL_TOOLS docs and MFU not-found message (#6428) | - | N/A | no src/: CMakeBuildOptions.cmake, config, docs | |
| a3892b08aa | 2026-06-04 | ☀️  Fix memory safety vulnerabilities in high-level and VFD code (#6140) | B1 | N/A | stdio fclose order: RAII in Rust; native VOL asserts only | |
| f3e380ce17 | 2026-06-04 | Add per-area review checklist action and restructure CODEOWNERS (#6418) | - | N/A | no src/: .github | |
| e124c36c55 | 2026-06-05 | Allow reading of files with chunk dimensions encoded using more bytes than necessary | B2 | ported | DataLayoutMessage::chunk_enc_bytes_per_dim + validate_chunk_encoding_width (only too-narrow rejected) on dataset open; Rust never had the old exact-width rule | a54c8ce |
| 4891139ebd | 2026-06-08 | Updated h5dump --xml (#6394) | - | N/A | public header docs | |
| 64036c6d03 | 2026-06-09 | CI: use pull_request_target so review-checklist runs on fork PRs (#6435) | - | N/A | no src/: .github | |
| 65fc219bc9 | 2026-06-11 | review-checklist: enforce one load-balanced reviewer and fix checklist display (#6439) | - | N/A | no src/: .github | |
| 55d179733c | 2026-06-12 | Fix HTTP 403 errors in ROS3 VFD for object keys that need URI encoding (#6441) | B10 | N/A | S3 request URI encoding in H5FDros3_s3comms.c; ROS3 driver I/O unsupported | 7689efd |
| 41ea347fb9 | 2026-06-12 | review-checklist: show non-CODEOWNER reviewer when no area owner is assigned (#6446) | - | N/A | no src/: .github | |
| 90077ae8da | 2026-06-13 | Fix issues with MSVC and OneAPI CI due to VS 18 2026 (#6438) | - | N/A | no src/: .github | |
| c30dae6682 | 2026-06-15 | CI: fix template injection in workflow_dispatch run: blocks (#6447) | - | N/A | no src/: .github | |
| 9197e60b6d | 2026-06-15 | Specify Java version 21 for Windows Intel CTest workflows. (#6457) | - | N/A | no src/: .github | |
| ee75bdd5d4 | 2026-06-16 | Merge GITHUB_TOKEN/GITHUB_ACTOR into the single env block at the top of each step, removing the trailing duplicate block in test-maven-packages.yml (#6459) | - | N/A | no src/: .github | |
| ec33e7573c | 2026-06-16 | CI: fix reviewer workflows for already-reviewed and draft PRs (#6453) | - | N/A | no src/: .github | |
| 4d3559c5b1 | 2026-06-17 | CI: fix buildBody sign-off and add non-CODEOWNER reviewer tests (#6461) | - | N/A | no src/: .github | |
| bf873cf59a | 2026-06-17 | Exclude www.doxygen.org/index.html from checking in linkchecker workflow (#6460) | - | N/A | no src/: .github | |
| c7296baf96 | 2026-06-17 | Fixes for issues: #6448, #6449, #6444 (#6455) | - | N/A | no src/: docs | |
| 2c674737e5 | 2026-06-19 | Fix stack buffer overflows in h5repack parse_filter (fixes #6433) (#6434) | - | N/A | no src/: tools | |
| 6047aa5633 | 2026-06-19 | docs: fix for issue #6443 (#6464) | - | N/A | no src/: docs | |
| a7eeb4fa9b | 2026-06-19 | Add stale PR  policy with assignee alerts. (#6463) | - | N/A | no src/: .github | |
| daa1daf640 | 2026-06-19 | CI: fix reviewer-coordination edge cases — draft transitions, unrelated CODEOWNERS, explicit removals (#6465) | - | N/A | no src/: .github | |
| 5cce874897 | 2026-06-19 | Include pull requests in release progress tracking (#6468) | - | N/A | no src/: .github | |
| 0dca46f524 | 2026-06-19 | Fix linkchecker failures (#6471) | - | N/A | no src/: .github | |
| 2265cf5bdc | 2026-06-19 | CI: prune CODEOWNERS avalanche on non-draft PR open (#6474) | - | N/A | no src/: .github | |
| e251b341d8 | 2026-06-19 | CI: base draft PR staleness on real activity, not pr.updated_at (#6472) | - | N/A | no src/: .github | |
| a9ececb61d | 2026-06-22 | Add flag -tp=x86-64-v3 to CMAKE C, Fortran, and CXX flags (#6475) | - | N/A | no src/: .github | |
| 0f1dfcc08e | 2026-06-23 | fix(review-checklist): re-request dismissed reviewer on fixup push (#6479) | - | N/A | no src/: .github | |
| 884ce02101 | 2026-06-23 | ci: replace actions/stale with bot-aware mark-stale script (#6477) | - | N/A | no src/: .github | |
| b1227f798e | 2026-06-23 | Add function description for H5F_shared_vector_read (#6481) | - | N/A | doc comment | |
| a32ec38b6f | 2026-06-25 | Muffle unused parameter warnings. (#6482) | B5 | N/A | unused-parameter warning muffles | 4289d37 |
| ee8507bdb9 | 2026-06-26 | Fix for issue #6365 (#6469) | - | N/A | no src/: docs | |
| 2b0fd612f2 | 2026-06-26 | Fix some undefined behavior from casting in dt_arith.c (#6456) | - | N/A | no src/: test | |
| 7858034164 | 2026-06-29 | ci(review-checklist): fix three CODEOWNERS reviewer-avalanche bugs (#6485) | - | N/A | no src/: .github | |
| 8f2c548743 | 2026-06-30 | Fix runExecute.cmake: restore ERROR_APPEND and fix zero-or-more mask patterns (#6484) | - | N/A | no src/: .github, HDF5Examples, config | |
| d6ca9dce8a | 2026-07-01 | ci(hdfeos5): run HDF-EOS5 test on daily schedule instead of PRs (#6495) (#6496) | - | N/A | no src/: .github | |
| cab98811c6 | 2026-07-01 | h5repack: fix silent loss of a declared cd_nelmts for UD filters (#6466) | - | N/A | no src/: release_docs, tools | |
| 9d5d995bec | 2026-07-02 | build(deps): bump the github-actions group with 21 updates (#6500) | - | N/A | no src/: .github | |
| f44ad7d57e | 2026-07-04 | Address these zizmor githu-advanced-secureity alerts in workflows: (#6502) | - | N/A | no src/: .github | |
| b58ab3cc1f | 2026-07-06 | Fix bad reads of nested cmpd/vlen types in JNI (#6413) | - | N/A | no src/: java | |
| 4883ee1ad8 | 2026-07-08 | Improve performance of h5trav interfaces for links to objects (#6400) | - | N/A | no src/: release_docs, tools | |
| cb1e18cbc4 | 2026-07-08 | Fix for issue #6430: add decription for H5Tencode/H5Tdecode to Appendix. (#6510) | - | N/A | no src/: docs | |
| 464824974d | 2026-07-08 | CI: allow safe fork-PR checkout in review-checklist workflow (#6512) | - | N/A | no src/: .github | |
| c081ea17a7 | 2026-07-09 | CI: restrict review-checklist workflows to HDFGroup/hdf5 only (#6515) | - | N/A | no src/: .github | |
| 1ac8f8ddf5 | 2026-07-09 | Fix for issue #6392 (#6516) | - | N/A | no src/: docs | |
| d9d1c88e65 | 2026-07-13 | CI: skip draft-pr-policy checkout on issue-only comments (#6519) | - | N/A | no src/: .github | |
| 50465b5f6a | 2026-07-13 | review-checklist: exempt a just-requested reviewer from avalanche pruning (#6524) | - | N/A | no src/: .github | |
| 90916b69f3 | 2026-07-13 | Fix for issue #6360 (#6520) | - | N/A | no src/: docs | |
| 2f4ac20aa7 | 2026-07-13 | Update outdated runner image version string in release binaries; pin images to match binaries  (#6523) | - | N/A | no src/: .github | |
| 1325d30b21 | 2026-07-14 | ROS3 VFD block cache feature (#6478) | B10 | ported | FileAccess::set_fapl_ros3_block_caching / fapl_ros3_block_caching with upstream defaults and block-size clamp; the ROS3 block cache itself is driver I/O, which the Rust backend does not support | 7689efd |
| 20f0b9564b | 2026-07-14 | reject SOHM list message count exceeding list_max (#6499) | B1 | N/A | Rust reader never decodes SOHM list (SMLI) nodes | |
| 6f70e3d276 | 2026-07-15 | validate free space section type during sinfo decode (#6476) | B1 | N/A | no on-disk FSSE section-info decoder in Rust | |
| 679a7c61ac | 2026-07-15 | Fix macos-26 workflow failure;  update nvhpc version to 26.5 (#6530) | - | N/A | no src/: .github | |
| 1fc781961d | 2026-07-16 | Add change-request and manually-added-CODEOWNER lines to review checklist (#6528) | - | N/A | no src/: .github | |
| 64c1d15db9 | 2026-07-17 | Fix for issue #6416 (#6533) | - | N/A | no src/: docs | |
| 01b7084924 | 2026-07-17 | Avoid converting fill value from memory to file type when reading vlen data from a nonexistent chunk (#6529) | B2 | ported | already matches new behavior (Rust returns fill values for unwritten vlen chunks, read-only); regression test tests/upstream_sync_test.rs::vlen_fill_value_for_unwritten_chunks | a54c8ce |
| abbb48b9cb | 2026-07-17 | Harden selection decoding (#6525) | B1 | ported | already present: VDS selection decoder rejects rank 0/>max and bounds-checks every read; region refs keep raw bytes; no on-disk selection serializer (writer has no VDS/region selections) | 8c221ab |
| c509b0a084 | 2026-07-17 | Install the hdf5.tag file to the html directory (#6535) | - | N/A | no src/: docs | |
| 92b098e061 | 2026-07-17 | UpUpdate VS version number in binary name msi-vs2026_cl-binary. (#6536) | - | N/A | no src/: .github | |
| f8844a64c6 | 2026-07-20 | Fixes for issue #6391: (#6538) | - | N/A | no src/: docs | |
| 4d666721f4 | 2026-07-20 | Fix INSTALL_CMAKE_DIR for GNU_DIRS and enable by default on Linux. (#6410) | - | N/A | no src/: HDF5Examples, config, docs | |
| bc8f3cb38f | 2026-07-20 | Add a missing H5D__chunk_unlock() call in the failure case (#6526) | B2 | N/A | missing chunk unlock on error paths; Rust chunk buffers are scoped | |
| 5bcbe6c6d8 | 2026-07-20 | Add release-progress badges: Next/Latest Release, Medium/Low priority (#6537) | - | N/A | no src/: .github, README.md, release_docs | |
| f868f8dee3 | 2026-07-21 | Publish hdf5.tag alongside the Doxygen HTML documentation (#6542) | - | N/A | no src/: .github, docs | |
| bafc55cfb0 | 2026-07-21 | Enable error printing for internal data filters (#6539) | B3 | N/A | error-stack pausing and user-callback context around internal filters; Rust filter errors are Result values with no error stack | |
| 9eaec3e81a | 2026-07-21 | Fix JNI datatype ID leak in h5str_detect_vlen_str() (#6522) | - | N/A | no src/: java, release_docs | |
| 8a48c7ced8 | 2026-07-21 | Fix NULL pointer access when H5A_operator2_t is NULL (#6541) | B5 | N/A | NULL H5A_operator2_t check; Rust iteration callbacks are closures and cannot be null | 4289d37 |
| 33eac87eea | 2026-07-21 | Correct miscellaneous mistakes (#6540) | - | N/A | no src/: java, release_docs | |
| 400de1dc95 | 2026-07-21 | pre-size chunk buffer to avoid realloc fragmentation; fix nbit/scaleoffset no-op return values (#6389) | B2 | N/A | buffer pre-sizing and nbytes-vs-buf_size return values are C buffer-capacity bookkeeping; Rust filters return exact-length Vecs | |
| 1da455e53a | 2026-07-21 | Various improvement in documentation and a decoding function (#6383) | B1 | ported | superblock v0/v1 + v2/v3 address checks vs stored EOF (format/superblock.rs); onion/VM/H5Ppublic hunks are comments | 8c221ab |
| 4b1ffa68a8 | 2026-07-21 | Updated develop branch version number to 2.3.0 (#6548) | B5 | N/A | H5_VERS_MINOR bump; H5get_libversion reports the crate version, not libhdf5's | 4289d37 |
| a70cf36a45 | 2026-07-23 | One more fix related to issue #6391 - version 1 shared message encoding. (#6557) | - | N/A | no src/: docs | |
| 3340ba53d3 | 2026-07-24 | Update timeline to add 2x (#6563) | - | N/A | no src/: release_docs | |
| aa9df72cc2 | 2026-07-27 | Add Fortran ABI check and auto-detect the release baseline (#6550) | - | N/A | no src/: .github | |
| 2888f82e83 | 2026-07-29 | Add release page for 2.2.0 (#6578) | - | N/A | no src/: docs | |
| 68a0a4b136 | 2026-07-30 | Fix minor doxygen issue on 2.x information page (#6582) | - | N/A | no src/: docs | |
| a8161b7dc6 | 2026-07-30 | Stabilize nvhpc CI: force Open MPI off UCX to avoid flaky UCP worker failures (#6554) | - | N/A | no src/: .github | |
| 4fd1bd4545 | 2026-08-04 | build(deps): bump the github-actions group with 17 updates (#6588) | - | N/A | no src/: .github | |
| 3fb5b6b715 | 2026-08-04 | Add temporary fix in ROS3 VFD CI workflow for vcpkg issue (#6590) | - | N/A | no src/: .github | |
| 61fbe139e8 | 2026-08-04 | Solaris: only pass SunPro -erroff to SunPro compilers (#6570) | - | N/A | no src/: config | |
| fe17c9b1cd | 2026-08-04 | Harden S3 publish workflows against zizmor findings (#6543) | - | N/A | no src/: .github | |
| 00af100181 | 2026-08-04 | Harden scheduled/downstream build workflows against zizmor findings (#6544) | - | N/A | no src/: .github | |
| 3131956eb0 | 2026-08-04 | Harden workflow checkout credential hygiene + permissions (#6545) | - | N/A | no src/: .github | |
| f9ba955fb3 | 2026-08-04 | Harden Maven/Java workflows against zizmor findings (#6546) | - | N/A | no src/: .github | |
| 399bc724dc | 2026-08-04 | Clean pre-release entries from CHANGELOG.md and update HISTORY-2.X.md. (#6591) | - | N/A | no src/: release_docs | |
| b6a9b4820e | 2026-08-04 | Add documentation for H5S_BLOCK to RM entries for H5Dread and H5Dwrite (#6587) | - | N/A | public header docs | |
| 972020e69f | 2026-08-05 | Document the Metadata Cache Image block and header message (#6595) | - | N/A | no src/: docs | |
| a5827a6106 | 2026-08-05 | Pin Java toolchain to the JDK found by find_package(Java) (#6561) | - | N/A | no src/: CMakeLists.txt | |
| 7b37aac674 | 2026-08-05 | review-checklist: make avalanche pruning prefer the already-settled reviewer (#6596) | - | N/A | no src/: .github | |
| 3cd70e2bc5 | 2026-08-06 | Fix version handling in installed .cmake file to accept newer minor versions (#6593) | - | N/A | no src/: CMakeInstallation.cmake, config, release_docs | |
| d006fb8d3a | 2026-08-06 | CMake Fortran float128 check simplification / correction (#6584) | - | N/A | no src/: config, tools | |
| 57128d33b2 | 2026-08-07 | Fix h5ls issue with quoting when displaying integer data as ASCII characters (#6553) | - | N/A | no src/: release_docs, tools | |
| eeba6ab8a5 | 2026-08-11 | Minor correction to H5Tget_super failure checks in JNI helpers (#6599) | - | N/A | no src/: java | |
| e4b6a96472 | 2026-08-13 | Remove abort on infinite loop during library close (#6532) | B7 | N/A | removes debug abort() on infinite close loop in H5_term_library; Rust H5_term_library has no close loop | 4133448 |
| 18de4b4a1b | 2026-08-14 | Fix for issue #6483: fix undefined and inconsistent dimension indexing the format spec. (#6604) | - | N/A | no src/: docs | |
| 9dc6cd2f1f | 2026-08-14 | Check size returned from MPI_Type_size_x in MPI I/O VFD before using it (#6608) | B10 | N/A | MPI I/O VFD; MPI is intentionally unsupported | 7689efd |
| f8f0379c7c | 2026-08-14 | Fix value returned by H5Pget_fapl_ros3_block_caching() (#6602) | B10 | ported | getter returns the stored parameters (or the defaults), the fixed behaviour | 7689efd |
| 393410babb | 2026-08-19 | Fix issue #6605: (#6615) | - | N/A | no src/: docs | |
| baf2733277 | 2026-08-19 | cmake remove noop policies (#6586) | - | N/A | no src/: CMakeLists.txt | |
| 767ac04b21 | 2026-08-19 | Fix standalone example build issues (#6598) | - | N/A | no src/: HDF5Examples, release_docs | |
| f934da4bfe | 2026-08-20 | Fix memory leaks and ID reference counting in H5E code (#6607) | B7 | N/A | full error stack leak/ID refcount fix; Rust ErrorStack is an unbounded Vec of owned entries, so push never drops an entry and holds no ID refs | 4133448 |
| 51b92ccee5 | 2026-08-20 | Create tag with publish (#6606) | - | N/A | no src/: .github | |
| b816e1b699 | 2026-08-25 | Fix for issue #6336: (#6634) | - | N/A | no src/: docs | |
| d8ec63966c | 2026-08-25 | Fix segfault in ph5_f90_filtered_writes_no_sel example: swap inverted mem_space_id (#6633) | - | N/A | no src/: HDF5Examples | |
| 6f427d993d | 2026-08-28 | ci: update h5py installation to use hdf5@develop-2 (#6650) | - | N/A | no src/: .github | |
| b7b85e7abf | 2026-08-28 | Fix CVE-2026-19025 (Reject chunked datasets with mismatched chunk/dspace rank at open time) (#6508) | B1 | ported | DataLayoutMessage::validate_chunk_rank_against_dataspace, called from dataset parse_info (the open_oh path) | 8c221ab |
| 109e670e73 | 2026-09-01 | Fix h5open_f failing to re-initialize the Fortran interface (#6642) (#6649) | - | N/A | no src/: fortran, release_docs | |
| 9b77f784f7 | 2026-09-01 | Add parallel example for HDF5 on an MPI_Comm_split sub-communicator (#6646) | - | N/A | no src/: HDF5Examples | |
| 780f6e40de | 2026-09-01 | Skip runner spin-up for draft-pr-policy comments unless already stale (#6631) | - | N/A | no src/: .github | |
| 80b691787b | 2026-09-02 | build(deps): bump the github-actions group with 11 updates (#6656) | - | N/A | no src/: .github | |
| 44426bfc7d | 2026-09-02 | Fix MSVC Debug CRT asserts (#6635) | - | N/A | no src/: tools | |
| 9515219a32 | 2026-09-04 | Review automation: fix comment-only reviewer drop and draft-stale thrash (#6658) | - | N/A | no src/: .github | |
| 4ee8adc29c | 2026-09-04 | Fix REST VOL CI: HSDS now requires Python >= 3.11 (#6662) | - | N/A | no src/: .github | |
| 355f67ac37 | 2026-09-11 | Close datatype IDs derived from memory type in the JNI translation helpers (#6594) | - | N/A | no src/: java, release_docs | |
| 10f1af5528 | 2026-09-12 | check object header message size after decoding its header (#6589) | B1 | ported | already present: object_header/msg.rs checks payload end from data_start (after message header) for v1 and v2 | 8c221ab |
| 7489f285be | 2026-09-12 | Fix clang-format-fix.yml: give EndBug/add-and-commit its own push token (#6669) | - | N/A | no src/: .github | |
| 1d946c7028 | 2026-09-15 | Implement internally concurrent multithreading for chunk dataset I/O reads (#6645) | B8 | ported | engine::threading::H5TSset_internal_threads, DatasetAccess/DataTransfer io_threads, Dataset::chunk_may_use_threading + chunk_read_threaded/chunk_thread_read (hl/dataset/chunk_read.rs); full chunked reads use the selected-chunk path when threads are on; tests/internal_threads_test.rs | 643e991 |
| 31d9d3c322 | 2026-09-15 | Fix release-progress badges to read native issue-level Priority field (#6668) | - | N/A | no src/: .github, README.md, release_docs | |
| 46323c29b8 | 2026-09-15 | review-checklist: ping assignee(s) and label PRs once fully signed off (#6672) | - | N/A | no src/: .github | |
| 13ee717432 | 2026-09-18 | Increase characters for Priority. (#6676) | - | N/A | no src/: .github | |
| 74728d39d3 | 2026-09-22 | Delay allocating chunk buffer until threaded section during threaded chunk reads (#6674) | B8 | ported | each worker allocates its chunk buffer itself (one reused Vec per worker) | 643e991 |
| ae8919a117 | 2026-09-23 | Changes blank issue template to non-security issue (#6678) | - | N/A | no src/: .github | |
| b3291056e0 | 2026-09-23 | Fix enum ASCII claim and compound Name copy-paste error in format spec (#6610) (#6680) | - | N/A | no src/: docs | |
| 3e023fa22d | 2026-09-23 | Fix Group/Link Info Status wording and undocumented defaults (#6616) (#6681) | - | N/A | no src/: docs | |
| 32022649cc | 2026-09-24 | Fix various issues in package configuration file (#6617) | - | N/A | build settings | |
| 2854a25fb9 | 2026-09-25 | Fix compiler warning on passing uninitialized var as const ref (#6636) | B2 | N/A | compiler warning (uninitialized const ref) | |
| 328344eac1 | 2026-09-25 | Minor fix to comment in H5Dchunk.c (#6687) | - | N/A | comment | |
| 530da2cef6 | 2026-09-25 | Fix deadlock in ROS3 VFD on Windows (#6654) | B10 | N/A | Windows ROS3 curl deadlock; ROS3 driver I/O unsupported | 7689efd |
| 7e10fb0131 | 2026-09-25 | Add note about change to checked languages in package configuration file (#6689) | - | N/A | no src/: release_docs | |
| a3cf1ea82c | 2026-09-25 | Fix CVE issues related to Nbit/Fletcher32 decode paths (#6497) | B3 | ported | already present: nbit rejects short/mismatched cd_values, zero size, size overflow, and bounds every parameter and stream read via slices; fletcher32 rejects short input | 041f62f |
| 33f5120a82 | 2026-09-29 | Update VS version for Windows ARM64 builds (#6688) | - | N/A | no src/: .github | |
| 0761c9ee2b | 2026-10-01 | Mask h5ls tintascii test reference output (#6682) | - | N/A | no src/: tools | |
| 6fd5deec90 | 2026-10-01 | Fix the page buffer's metadata reservation and page-count accounting (#6686) | B6 | N/A | raw/meta page-count accounting; engine/page_buffer.rs keeps one untyped page pool and sect_small_merge never evicts page-buffer entries | 69f0e97 |
| cf75680f44 | 2026-10-01 | Enable zlib and szip in CI jobs that were building without them (#6696) | - | N/A | no src/: .github | |
| d3a1945695 | 2026-10-02 | build(deps): bump the github-actions group with 10 updates (#6713) | - | N/A | no src/: .github | |
| 91fc37c332 | 2026-10-03 | Fix NULL pointer dereferences in H5HL_protect and H5HL_unprotect (#6377) | B1 | N/A | NULL-pointer/cache-pin guard in H5HL_unprotect; Rust local heap has no pinned raw pointers | |
| e82c1d38f9 | 2026-10-03 | Puts back an entry PR #6377 accidentally overwrote. (#6715) | - | N/A | no src/: release_docs | |
| 17a229f095 | 2026-10-05 | Harden h5repack (#6670) | - | N/A | no src/: tools | |
| 9a03597aa6 | 2026-09-29 | Report wrapper library types correctly in build settings | - | N/A | build settings | |
| cda2018347 | 2026-10-06 | Fix leaked identifiers in H5DSattach_scale() (#6640) | - | N/A | hl/H5DS + build settings | |
| 975d7d895b | 2026-10-06 | Document that direct chunk writes must supply an entire chunk (#6692) | - | N/A | public header docs | |
| 0b4cb453b2 | 2026-10-06 | Fix silent failures in REST VOL CI (#6712) | - | N/A | no src/: .github | |
| cfcd7fe742 | 2026-10-07 | Fix CVEs related to vlen binary output and malformed fill values in h5dump (#6507) | B1 | N/A | Rust keeps fill values as raw bytes of the dataset type; no fill-type conversion path where the source type can be missing | |
| 856fc07e7a | 2026-10-07 | Temporarily disable running Windows MSVC-Release workflow on windows-11-arm. (#6720) | - | N/A | no src/: .github | |
| 8117f4c75f | 2026-10-08 | reject malformed external link data in H5L__extern_traverse (#6708) | B1 | ported | already present: unpack_external_link_value checks size<=2, NUL terminator, missing object path at link-message decode | 8c221ab |
| d0be928f5a | 2026-10-08 | Fix inaccurate comments in the skip list code (#6716) | - | N/A | comments in H5SL.c | |
| 5933130b61 | 2026-10-09 | Fix StackOverflow when calling `H5Gget_info` (#6685) | B1 | ported | expected-level check in both v1 group B-tree traversals (format/btree_v1.rs, hl/group.rs); chunk B-tree already had it | 8c221ab |
| 4ab9223de4 | 2026-10-12 | ci: update NVHPC version to 26.9 (#6726) | - | N/A | no src/: .github | |
| c8f58d6f8b | 2026-10-13 | ci: fix clang-format auto-fix workflow failing to push (#6729) | - | N/A | no src/: .github | |
| 89490d928e | 2026-10-15 | ci: update AOCC to 5.2.0 and OpenMPI to 5.0.11 (#6730) | - | N/A | no src/: .github | |
| ab5df5526c | 2026-10-15 | Separate internal threading from API thread safety (#6675) | B8 | N/A | separates internal threading from the global API lock; Rust has no API lock, workers only take the file reader lock | 643e991 |
| 183c895ba1 | 2026-10-20 | Document that static library may need the threads library (#6752) | - | N/A | no src/: release_docs | |
| 7e2c2967e7 | 2026-10-20 | Fixes heap buffer over-read in scale-offset decode (#6718) | B3 | ported | full-precision payload length checked before the output allocation (filters/scaleoffset.rs); other bounds already present | 041f62f |
| 07129ce4eb | 2026-10-21 | Validate metadata cache load sizes before allocation (#6506) | B1 | ported | explicit undefined-address and addr+size overflow errors in continuation decode (object_header/chunk.rs, engine H5O__cont_decode*); load-size-vs-EOA check already effectively present: reader bounds allocations by file size | 8c221ab |
| 761c5e8726 | 2026-10-21 | Detect filtered chunk size overflow with small size of sizes (#6518) | B2 | ported | already present: writer append_encoded_size rejects a filtered single-chunk size that does not fit sizeof_size; layout v5 not written by Rust | a54c8ce |
| d3f4586b45 | 2026-10-21 | Implement thread-safe filters (#6710) | B8 | ported | filters run concurrently on workers; all Rust filters are built in and thread-safe, there is no user filter registration, so no H5Z_FEAT_FILTER_THREADSAFE flag is needed | 643e991 |
| cdb13c4de9 | 2026-10-21 | Bound filter header reads to the stored chunk length (#6585) | B3 | ported | fletcher32 now rejects a chunk of exactly 4 bytes; scale-offset reads already bounded by the stored chunk slice; szip has no Rust decoder | 041f62f |
| fdacdf2244 | 2026-10-21 | Skip dsets missing-filter test for non-default-compatible VFDs (#6763) | - | N/A | no src/: test | |
| d42a2383dc | 2026-10-21 | Do not push an error when a driver has no info block (#6652) | B7 | already present | FileAccess::driver_info returns None with no error for drivers without an info block | 4133448 |
| 9b909de955 | 2026-10-22 | Fix write-path integer overflow in scale-offset filter (#6517) | B3 | ported | already present: Rust scale-offset encoder computes max-min deltas in 128-bit unsigned arithmetic, no overflow | 041f62f |
| 93b877bb70 | 2026-10-22 | Stop exporting the built-in filter class structs (#6764) | B3 | N/A | built-in filter class structs made static with H5Z__<filter>_register(); symbol linkage only, Rust filter registry unaffected | |
| 7e805b015d | 2026-10-22 | Review automation: fix reviewer removal in the checklist and stale labels coming back (#6755) | - | N/A | no src/: .github | |
| 3d0c9ab086 | 2026-10-22 | Update OpenBSD CI to 8.0 and vmactions/openbsd-vm v1.4.9 (#6766) | - | N/A | no src/: .github | |
| 4330843236 | 2026-10-22 | Fix HL Fortran MPI_Fortran_INCLUDE_DIRS (#6732) | - | N/A | no src/: hl | |
| bc2d879847 | 2026-10-22 | Fix H5Pmodify_filter writing past the pipeline for a filter not in it (#6693) | B3 | N/A | H5Z_modify index bound; Rust H5Pmodify_filter replaces the encoded pipeline, no per-filter index lookup | |
| d38e22391e | 2026-10-23 | Fix h5ls byte-order-dependent expected outputs on big-endian hosts (#6778) | - | N/A | no src/: tools | |
| 819a261cee | 2026-10-23 | Fix ROS3 VFD feature flag check in vfd test (#6770) | - | N/A | no src/: test | |
| 70ca31e43d | 2026-10-23 | Escape quotes for H5build_settings.cmake.c.in (#6673) | - | N/A | CMake | |
| a927a4210d | 2026-10-23 | Fix memory leak of continuation messages on object header deserialize failure (HDFFV-6386) (#6620) | B1 | N/A | memory leak of continuation list on failure; Rust frees by ownership | |
| 62c5dd259c | 2026-10-23 | Fix ttsafe rwlock writer starvation and two big-endian test failures (#6744) | - | N/A | no src/: HDF5Examples, test | |
| bee3442edb | 2026-10-24 | Fixed Release Package Description for FFM (#6714) | - | N/A | no src/: .github, java, release_docs | |
| 5d1d4f9900 | 2026-10-26 | Moves the EOL series to below the Release Progress (#6783) | - | N/A | no src/: README.md | |
| 5bfabd5bba | 2026-10-26 | Remove API lock for memory management wrappers (#6775) | B8 | N/A | API lock removal for H5allocate_memory etc.; no API lock in Rust | 643e991 |
| f586739f09 | 2026-10-26 | Fix Fortran subfiling test failure with Open MPI 5.0.x before 5.0.9 (#6786) | - | N/A | no src/: fortran | |
| e170b318a1 | 2026-10-26 | Remove max cache entry size assertion (#6781) | B1 | N/A | Rust metadata cache never had H5C_MAX_ENTRY_SIZE; nothing to remove | |
| 21e852529e | 2026-10-26 | Fix set_local and filter callbacks being called for filters whose can_apply callback returns false (#6782) | B3 | N/A | universal filter mask for optional filters whose can_apply is false: the Rust writer has no optional-filter can_apply/set_local prelude (built-in filters are mandatory and fail on unsuitable types); reader already honors per-chunk filter masks | |
| 1aa983ad5e | 2026-10-27 | Fix compiler wrapper prefix for non-default bin/lib install directories (#6787) | - | N/A | no src/: CMakeLists.txt, config | |
| 69b3f9f787 | 2026-10-27 | Fix failure in dsets with family driver (#6803) | - | N/A | no src/: test | |
| ca2b6b5897 | 2026-10-27 | Fix LLP64 assumptions in t_select_io_dset and t_filters_parallel (#6735) | - | N/A | no src/: testpar | |
| ba7c999179 | 2026-10-28 | Adds release version to constants in H5O and H5P (#6784) | B5 | N/A | doc-only \since annotations in H5Opublic.h/H5Ppublic.h | 4289d37 |
| fe7f272430 | 2026-10-27 | Correct the BitGroom example test file data | - | N/A | no src/: HDF5Examples | |
| 0926ec1991 | 2026-10-28 | Fix "Extra libraries" in libhdf5.settings and H5build_settings (#6795) | - | N/A | build settings | |
| 8c72e1830c | 2026-10-29 | Pin setup-fortran to the commit that fixes apt-key removal on ubuntu-26.04 (#6818) | - | N/A | no src/: .github | |
| 714c30701c | 2026-10-29 | Adds check for H5I_get_type() returned value (#6750) | B5 | N/A | H5I_get_type() result checks at API entry; Rust uses typed handles, no hid_t lookup | 4289d37 |
| 4972bf133d | 2026-10-29 | Fix crashes when using variable-length data after closing another handle of the same dataset (#6722) | B2 | N/A | repairs shared H5T file pointer across dataset handles; Rust datatypes hold no file handle | |
| 31c25215b1 | 2026-10-29 | Ros3 endpoint from aws config (#6759) | B10 | N/A | ROS3 endpoint from AWS config files in s3comms; ROS3 driver I/O unsupported | 7689efd |
| 6e3ced9fbe | 2026-10-29 | Add HDF5_ENABLE_THREADS cmake option (#6820) | - | N/A | no src/: CMakeBuildOptions.cmake, CMakeLists.txt, release_docs | |
| 6533bcc0f6 | 2026-10-29 | Fix assertion failure checking number of filters in pipeline (#6660) | B3 | N/A | debug assertion only (nused <= H5Z_MAX_NFILTERS); Rust decoder already allows exactly MAX_FILTERS | |
| 74e92ff54a | 2026-10-30 | Build a Linux binary against glibc 2.28, and drop the .deb/.rpm files (#6811) | - | N/A | no src/: .github, CMakePresets.json, release_docs | |
| d47772d15e | 2026-10-30 | Fix pkg-config and compiler wrappers when HDF5_LIB_INFIX is set (#6796) | - | N/A | CMake/pkg-config | |
| 5f5e832cfd | 2026-10-30 | Fix testhdf5_fortran link failure with LTO (#6794) | - | N/A | no src/: fortran, release_docs | |
| 79de429749 | 2026-10-30 | Add Java jar name variables and fix jar paths in hdf5-config.cmake (#6790) | - | N/A | no src/: CMakeBuildOptions.cmake, CMakeInstallation.cmake, CMakeLists.txt, config, docs, java | |
| c11daf2c6e | 2026-10-30 | ci: install libxml2-16 on ubuntu-26.04 in aocc workflow (#6822) | - | N/A | no src/: .github | |
| dca7f66856 | 2026-10-30 | Fix hdfeos5 workflow on ubuntu-26.04 (GCC 15) (#6825) | - | N/A | no src/: .github | |
| 3e8ffed94b | 2026-10-30 | ci: fall back to wine when /usr/lib/wine/wine64 is missing (#6827) | - | N/A | no src/: config | |
| 6e96654e08 | 2026-10-31 | Move macos-15 to macos-26 except in maven-staging.yml. (#6830) | - | N/A | no src/: .github | |
| 03d73b775f | 2026-10-31 | ci: run the i386 container with a seccomp profile that allows socketcall (#6832) | - | N/A | no src/: .github | |
| 68fc4b94b2 | 2026-11-02 | Fix Java build ordering when HDF5_ENABLE_MAVEN_DEPLOY is enabled (#6834) | - | N/A | no src/: java, release_docs | |
| 79fb7ce699 | 2026-11-02 | Update fortran-lang/setup-fortran to fix missing apt-key command in (#6835) ubuntu 26.04 | - | N/A | no src/: .github | |
| 621ab2c485 | 2026-11-02 | Fix SIGPIPE failure in the glibc 2.28 build's toolchain listing (#6836) | - | N/A | no src/: .github | |
| 0a7eb1aa8b | 2026-11-03 | Add stable, linkage-agnostic CMake target names (#6600) | - | N/A | no src/: HDF5Examples, config, docs, release_docs | |
| a1aa27fa2c | 2026-11-03 | Updates CHANGELOG (#6839) | - | N/A | no src/: release_docs | |
| fa29aa8baa | 2026-11-03 | Skip the read-only open check in TestH5Fbasic when running as root (#6838) | - | N/A | no src/: java | |
| b38700c6ec | 2026-11-03 | ci: build ADIOS2 master for the ADIOS2 VOL test (#6840) | - | N/A | no src/: .github | |
| 966b3078f3 | 2026-11-03 | Add CVE IDs to the short filtered chunk CHANGELOG entry (#6843) | - | N/A | no src/: release_docs | |
| 3447b0b751 | 2026-11-04 | Add CVE numbers to existing changelog entries (#6844) | - | N/A | no src/: release_docs | |
| 40f5cc4cbe | 2026-11-04 | Move some actions vars to secrets (#6851) | - | N/A | no src/: .github | |
| f38180b37c | 2026-11-06 | Adds release page for 2.3.0 (#6860) | - | N/A | no src/: docs | |
| c9fcf52777 | 2026-11-06 | ci: build HDF-EOS5 as C17 so it compiles with GCC 15 on ubuntu-26.04 (#6842) | - | N/A | no src/: .github | |
| c48e65dd4c | 2026-11-07 | Report the CI run's overall result as a "CI status" commit status (#6857) | - | N/A | no src/: .github | |
| 91f1dccfc7 | 2026-11-07 |  Add binary for windows with ros3-vfd enabled, and install aws-c-s3 dlls with the libhdf5 dlls. (#6858) | - | N/A | no src/: .github, CMakeInstallation.cmake, CMakePresets.json | |
| da7ad41c58 | 2026-11-09 | Fix CI main.yml builds and list each matrix configuration once (#6854) | - | N/A | no src/: .github | |
| 348d507bdb | 2026-11-09 | ci: downgrade implicit-int/int-conversion errors when building HDF-EOS5 (#6868) | - | N/A | no src/: .github | |
| fc0a663977 | 2026-11-09 | test: split test_basic_io() in vds.c to fix -Wframe-larger-than (#6737) | - | N/A | no src/: test | |
| c0679f6bf5 | 2026-11-10 | Avoid creating a thread pool with H5TSset_internal_threads when num_threads==1 (#6867) | B8 | ported | H5TSset_internal_threads(0 or 1) leaves no pool | 643e991 |
| 78c25cf819 | 2026-11-10 | Free uncached chunks in H5D__chunk_thread_read() (#6871) | B8 | ported | uncached chunk buffers are not held until the end of the read; no chunk cache in the Rust read path | 643e991 |
| 55e183236f | 2026-11-10 | Allow plugins that report they do not reenter the HDF5 API to call H5E functions (#6870) | B8 | N/A | plugins calling H5E functions under the API lock; no dynamic plugins or API lock in Rust | 643e991 |
| 643def42d1 | 2026-11-11 | Disable errors on internal child threads when disabled on the parent thread (#6872) | B8 | N/A | pausing error printing on workers; Rust workers return their error to the caller and never print an error stack | 643e991 |
| fd4a660098 | 2026-11-11 | Update macos os in workflows. (#6873) | - | N/A | no src/: .github | |
| 0bb09e0344 | 2026-11-11 | Set default plugin path for Windows binary builds (#6874) | - | N/A | no src/: .github | |
| fffcabb3ef | 2026-11-16 | Update develop version to 2.4.0 (#6879) | B5 | N/A | H5_VERS_MINOR bump; see 4b1ffa68a8 | 4289d37 |
| ceaac5bc59 | 2026-11-17 | Updates release information page (#6880) | - | N/A | no src/: docs | |
| eaeb113f09 | 2026-11-18 | Add Windows installer option to add [INSTALL_ROOT]lib\plugin to HDF5_PLUGIN_PATH  (#6881) | - | N/A | no src/: CMakeInstallation.cmake, config | |
| 1117dfbb4c | 2026-11-23 | Re-enable Windows ARM64 job (#6902) | - | N/A | no src/: .github | |
| 02c5cfd8ba | 2026-11-23 | Fix compiler wrappers when the recorded compiler path does not exist (#6898) | - | N/A | CMake compiler wrappers | |
| 22da06e2fc | 2026-11-23 | Require approval from every manually requested reviewer in the review checklist (#6904) | - | N/A | no src/: .github | |
| 415f6393a8 | 2026-11-23 | Set up Intel oneAPI on Windows as Intel's oneapi-ci does (#6828) | - | N/A | no src/: .gitattributes, .github | |
| 31715cc6d3 | 2026-11-24 | Fix always-true comparison warning in H5Znbit.c (#6773) | B3 | N/A | compiler warning in nbit parameter checks | |
| 89bb7204fb | 2026-11-24 | Fix incorrect page buffer error checks (#6889) | B6 | N/A | dead herr_t comparison fix in H5PB/H5Centry error paths; no counterpart | 69f0e97 |
| a73e26f9a9 | 2026-11-24 | Modify H5_API_INTLOCK/H5_API_INTUNLOCK to only unlock the mutex if it was successfully locked (#6894) | B8 | N/A | H5_API_INTLOCK macro fix | 643e991 |
| b32cc3c776 | 2026-11-24 | Set H5_DEFAULT_PLUGINDIR for Windows Intel and MacOS Clang binaries (#6908) | - | N/A | no src/: .github | |
| a72c646d82 | 2026-11-25 | Fix typo in NDEBUG preprocessor directive (#6910) | B6 | N/A | NDEBUG typo in H5Centry.c debug code | 69f0e97 |
| 849ded9d6c | 2026-11-25 | Disable SZ3 for cygwin and openmpi workflows. (#6907) | - | N/A | no src/: .github | |
| 9e1645bfdb | 2026-11-30 | Add contente of CHANGELOG.md from the HDF5 2.3.0 release. (#6913) | - | N/A | no src/: release_docs | |
| 978fd2c3c1 | 2026-11-30 | fix(h5diff): bound strlen on fixed-length null-terminated strings (#6888) | - | N/A | no src/: release_docs, tools | |
| 6d1f2c98e1 | 2026-11-30 | Document the isv:HDFGroup Linux package repositories and signing key (#6915) | - | N/A | no src/: README.md, SECURITY.md, docs, release_docs | |
| 969b0d4879 | 2026-11-30 | Add updating the Linux packages to the release process (#6923) | - | N/A | no src/: release_docs | |
| 2f119de9c2 | 2026-11-30 | build(deps): bump the github-actions group with 16 updates (#6833) | - | N/A | no src/: .github | |
| 32ef22e1d2 | 2026-12-01 | bound v2 B-tree node record count to node capacity (#6707) | B1 | ported | already present: btree_v2.rs rejects internal/leaf/child record counts above node_info max_nrec | 8c221ab |
| 869c149fd2 | 2026-11-30 | Fix uninitialized pointer read in H5Pget_fapl_ros3_token() (#6761) | B10 | already present | fapl_ros3 token/endpoint are Option<String>; an unset token cannot be read uninitialized | 7689efd |
| fc487559d2 | 2026-12-01 | fix(cmake): define H5_HAVE_DARWIN for iOS, tvOS, watchOS and visionOS (#6918) | - | N/A | no src/: config, release_docs | |
| 818e0b5367 | 2026-12-01 | Update CHANGELOG.md (remove HDF5 2.3.0 entries) (#6922) | - | N/A | no src/: release_docs | |
| 9040574a3e | 2026-12-02 | Fix and update GitHub Actions SHA pins (#6925) | - | N/A | no src/: .github | |
| 9ca2e240e8 | 2026-12-02 | Fix library install_name path on MacOS (#6884) | - | N/A | no src/: config | |
| 77c856b333 | 2026-12-02 | Detect pthread cancellation support at configure time (#6916) | B8 | N/A | configure-time pthread cancellation detection | 643e991 |
| c8cc1110e7 | 2026-12-04 | Fix crashes in the JNI binary export of variable-length strings (#6882) | - | N/A | no src/: java, release_docs | |
| 9f6e03133e | 2026-12-04 | Fix conversion of small negative floats to signed integers (#6738) | B5 | already present | Rust clamp_float_to_integer truncates toward zero; regression test small_negative_floats_convert_to_zero (1.14.5 returns INT_MIN for big-endian -0.25) | 4289d37 |
| 0078fc52ad | 2026-12-05 | test: scale the serial vds test's version-bound loop by the TestExpress level (#6809) | - | N/A | no src/: test | |
| 5de8ff1aa5 | 2026-12-07 | Document the Fortran compiler used by the Linux packages (#6943) | - | N/A | no src/: docs | |
| d8716a8c7b | 2026-12-09 | Fix cache_api, accum and err_compat test failures on Cygwin (#6945) | - | N/A | Cygwin export macros | |
| 6c4e4ff1d3 | 2026-12-09 | Add building of ARM64 Linux binary (#6911) | - | N/A | no src/: .github, CMakePresets.json, release_docs | |
| af1c1ad2a9 | 2026-12-09 | Fix Doxygen setup on Windows by installing unzip (#6961) | - | N/A | no src/: .github | |
| 0714529e0a | 2026-12-10 | Add an AI tool use policy to CONTRIBUTING.md (#6806) | - | N/A | no src/: .github, CONTRIBUTING.md | |
| 7d3f2397e2 | 2026-12-14 | Check VDS source selections against the source dataset's extent (#6936) | B4 | ported | check_virtual_source_rank / check_virtual_source_selection on source read and projection (hl/dataset/virtual_dataset.rs); nested-VDS out-of-extent reads now fail like libhdf5; regression test in tests/upstream_sync_test.rs | a55dd0a |
| 76cccacb2d | 2026-12-16 | Free allocated point list on failure in H5S_select_elements() (#6970) | B1 | N/A | memory leak on failure path; Rust frees by ownership | |
| 1a319c511a | 2026-12-16 | Close file free space manager on error in H5MF_get_free_sections (#6959) | B6 | N/A | close free-space manager on error in H5MF_get_free_sections; Rust get_free_sections borrows an always-open in-memory manager and cannot fail | 69f0e97 |
| 74a794c230 | 2026-12-16 | Remove All Graphviz Installs from Workflows (#6990) | - | N/A | no src/: .github | |
| 68c1cd072f | 2026-12-16 | Track major, minor and patch releases in the README progress badges (#6992) | - | N/A | no src/: .github, README.md | |
| 26c0c87455 | 2026-12-17 | Fix propagation of library-private compile definitions (#6983) | - | N/A | CMake | |
| 0d635ea8d9 | 2026-12-17 | fix(examples): remove unused start/count in ph5_subfiling.c (#6988) | - | N/A | no src/: HDF5Examples | |
| 6bde345760 | 2026-12-17 | Check for overflow in VDS mapping count (#6947) | B4 | ported | mapping count bounded by allocation size and heap block size (replaces Rust's fixed 65,536 cap); H5Pdcpl decode leak fix N/A | a55dd0a |
| eafe22ba40 | 2026-12-17 | Update nvhpc version to 26.11. (#6996) | - | N/A | no src/: .github | |
| 270a425954 | 2026-12-18 | Fix h5_using_native_vol() and restore missing testing (#6966) | B2 | N/A | H5D__chunk_construct: debug-only assertion change for already out-of-bounds layout versions | |
| e31c05781f | 2026-12-20 | Upgrade doxygen setup to fix link checker action (#7006) | - | N/A | no src/: .github | 4990d2d |

## Range e31c05781f → 0419178bd24

| upstream | date | title | batch | status | note | rust commit |
|---|---|---|---|---|---|---|
| 6ce4469098 | 2026-12-21 | Validate v2 B-tree parameters, sizes and record counts (#6935) | S1 | ported | H5B2__hdr_init parameter checks (merge < split/2, node record capacity <= u16::MAX; depth overflow and internal node size already present), root record counts checked against node capacities in BTreeV2Header::read_at, child total-record range and the parent total sum checked in decode_internal_node_image_into and the chunk B-tree editor; H5B2_index assertion N/A (no on-disk by-index descent in Rust); hdr_init double free N/A; test/btree2.c cases ported to tests/upstream_sync_test.rs | 5b6f3cc |
| 8d9af97316 | 2026-12-21 | Fixed H5Drefresh() on virtual datasets forgetting printf gap and virtual view (#7009) | S2 | already present | H5D__refresh restoring the VDS view and printf gap: Rust datasets hold no access property list, view and gap are passed with each call (DatasetAccess) and Dataset::refresh is a no-op; test/vds.c refresh case ported as vds_refresh_keeps_printf_gap_and_view | 9136a82 |
| d6fb2308da | 2026-12-22 | Fix FPE when opening a chunked dataset with a zero-sized chunk dimension (#6760) | S3 | already present | zero chunk dimension: the layout decoder rejects it for every layout version and chunks_per_dim checks before dividing; regression test zero_sized_chunk_dimension_is_refused (1-D, unlimited) | 9136a82 |
| 82232f282b | 2026-12-22 | Implement byte cursor functionality (#6921) | S4 | ported | byte cursor refactor N/A (Rust slices are bounds-checked); behaviour changes ported: filtered v2 B-tree chunk records need an address and a non-zero size (H5D__bt2_filt_decode), dense link/attribute index records too short for their class are errors (bounded record decode), global heap free object smaller than its header refused (H5HG__cache_heap_deserialize), SOHM list max > 5000 refused (H5SM__cache_table_deserialize), fractal heap direct block smaller than its prefix refused on the unchecksummed path; sizeof_size 16/32 refusals already present (superblock rejects > 8); the rest (H5O*, H5S*, H5Dvirtual, H5FS, H5Cimage, H5R) already present or no Rust counterpart | 9136a82 |
| 6ec514e930 | 2026-12-22 | Fix memory issue with H5Drefresh that was hidden by the free lists (#7031) | S2 | N/A | H5Drefresh memory fix (reopened object pointer) and the new "layout type changed after refresh" error: Dataset::refresh is a no-op and no object is reopened | 9136a82 |
| 96448ca727 | 2026-12-24 | Add HDF5 2.3.1 CHANGELOG.md contents from 2.3.1 tag to HISTORY-2.X.md. (#7046) | - | N/A | no src/: release_docs | |
| b61b8a03fb | 2026-12-24 | Update the Linux packages on OBS when a release is published (#7045) | - | N/A | no src/: .github, README.md, release_docs | |
| c250e562df | 2026-12-27 | Correct the note on Debian symbols files in the release process (#7052) | - | N/A | no src/: release_docs | |
| 198066bea5 | 2026-12-27 | chore: fix grammar in h5dump.h documentation (#7049) | - | N/A | no src/: tools | |
| 3bd79b554e | 2026-12-28 | Update RELEASE_PROCESS (#7048) | - | N/A | no src/: CMakePresets.json, docs, release_docs | |
| b9e87d4508 | 2026-12-28 | Updated release information page for 2.3.1 (#7039) | - | N/A | no src/: docs | |
| 8c949a9a21 | 2026-12-30 | Fix Fortran dimension scale label return kind (#7067) | - | N/A | no src/: hl | |
| 0419178bd2 | 2026-12-29 | chore: fix typo in H5T_CONV_Xz comment (#7051) | - | N/A | comment typo in H5Tconv_macros.h | |
