//! A write handle that can undo a failed multi-step mutation.
//!
//! libhdf5 is not transactional: when `H5Dset_extent` runs out of address
//! space part-way, the chunks and index nodes written so far stay in the
//! file. Here, while a rollback scope is open, every overwrite of bytes that
//! existed when the scope began first saves those bytes, so a failure can put
//! them back and drop whatever was appended.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};

/// Saved state of an open rollback scope.
#[derive(Debug)]
struct Journal {
    /// File length when the scope began.
    old_len: u64,
    /// Original bytes of overwritten regions, in the order they were saved.
    saved: Vec<(u64, Vec<u8>)>,
    /// Regions already saved, so rewriting the same node or checksum many
    /// times saves it once.
    saved_regions: HashSet<(u64, u64)>,
}

/// The mutable file's write handle.
#[derive(Debug)]
pub(super) struct JournaledFile {
    file: fs::File,
    /// The file position, tracked here so journaling costs no extra seek.
    position: u64,
    journal: Option<Journal>,
}

impl JournaledFile {
    pub(super) fn new(file: fs::File) -> Self {
        Self {
            file,
            position: 0,
            journal: None,
        }
    }

    pub(super) fn metadata(&self) -> io::Result<fs::Metadata> {
        self.file.metadata()
    }

    /// Whether a rollback scope is open.
    pub(super) fn journaling(&self) -> bool {
        self.journal.is_some()
    }

    /// Open a rollback scope at the current file length.
    pub(super) fn begin(&mut self) -> io::Result<()> {
        debug_assert!(self.journal.is_none(), "rollback scopes do not nest");
        let old_len = self.file.metadata()?.len();
        self.journal = Some(Journal {
            old_len,
            saved: Vec::new(),
            saved_regions: HashSet::new(),
        });
        Ok(())
    }

    /// Close the rollback scope, keeping every change.
    pub(super) fn commit(&mut self) {
        self.journal = None;
    }

    /// Close the rollback scope, restoring the file as it was when it began.
    pub(super) fn rollback(&mut self) -> io::Result<()> {
        let Some(journal) = self.journal.take() else {
            return Ok(());
        };
        // Newest first, so the bytes saved first (the originals) win.
        for (offset, bytes) in journal.saved.iter().rev() {
            self.file.seek(SeekFrom::Start(*offset))?;
            self.file.write_all(bytes)?;
        }
        self.file.set_len(journal.old_len)?;
        self.position = self.file.seek(SeekFrom::Start(self.position))?;
        self.file.flush()
    }

    pub(super) fn set_len(&mut self, len: u64) -> io::Result<()> {
        if let Some(old_len) = self.journal.as_ref().map(|journal| journal.old_len) {
            if len < old_len {
                let current = self.file.metadata()?.len().min(old_len);
                if len < current {
                    self.save_range(len, current - len)?;
                }
            }
        }
        self.file.set_len(len)
    }

    /// Save the original bytes in `[offset, offset + len)` that lie inside
    /// the file as it was when the scope began.
    fn save_range(&mut self, offset: u64, len: u64) -> io::Result<()> {
        let Some(journal) = self.journal.as_mut() else {
            return Ok(());
        };
        let end = offset.saturating_add(len).min(journal.old_len);
        if offset >= end || !journal.saved_regions.insert((offset, end)) {
            return Ok(());
        }
        let count = usize::try_from(end - offset).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "overwritten region does not fit in memory",
            )
        })?;
        let mut bytes = vec![0; count];
        self.file.seek(SeekFrom::Start(offset))?;
        let read = read_up_to(&mut self.file, &mut bytes);
        self.file.seek(SeekFrom::Start(self.position))?;
        // Bytes past a shorter current end (after an earlier truncation in
        // this scope) were saved by that truncation.
        bytes.truncate(read?);
        if let Some(journal) = self.journal.as_mut() {
            journal.saved.push((offset, bytes));
        }
        Ok(())
    }
}

/// Read as many bytes as the file has, up to `buf.len()`.
fn read_up_to(file: &mut fs::File, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

impl Write for JournaledFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.journal.is_some() && !buf.is_empty() {
            self.save_range(self.position, buf.len() as u64)?;
        }
        let written = self.file.write(buf)?;
        self.position += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for JournaledFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.position = self.file.seek(pos)?;
        Ok(self.position)
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn journaled(contents: &[u8]) -> (tempfile::TempDir, std::path::PathBuf, JournaledFile) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("journal.bin");
        std::fs::write(&path, contents).unwrap();
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        (dir, path, JournaledFile::new(file))
    }

    #[test]
    fn rollback_restores_overwrites_appends_and_truncation() {
        let (_dir, path, mut file) = journaled(b"0123456789");
        file.begin().unwrap();
        file.seek(SeekFrom::Start(2)).unwrap();
        file.write_all(b"ab").unwrap();
        file.seek(SeekFrom::Start(3)).unwrap();
        file.write_all(b"XYZ").unwrap();
        file.seek(SeekFrom::Start(8)).unwrap();
        file.write_all(b"tail-appended").unwrap();
        file.set_len(5).unwrap();
        file.seek(SeekFrom::End(0)).unwrap();
        file.write_all(b"more").unwrap();
        file.rollback().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"0123456789");
    }

    #[test]
    fn commit_keeps_changes() {
        let (_dir, path, mut file) = journaled(b"0123");
        file.begin().unwrap();
        file.seek(SeekFrom::Start(1)).unwrap();
        file.write_all(b"xyz!").unwrap();
        file.commit();
        file.rollback().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"0xyz!");
    }
}
