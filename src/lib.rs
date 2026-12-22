//! Immutable, versioned buffers in CPU memory or CUDA device memory.
//!
//! The host backend is always available. The optional `cuda` feature requires
//! 64-bit Windows or Linux and loads the driver on first use.
//!
//! A snapshot pins an entire page table. Writers own only the pages that
//! they changed. A commit swaps the table if its starting version is current.
//!
//! Creating a buffer, branch or transfer panics if the process exhausts its
//! 64-bit identity space. An observer has a separate 64-bit ID space for pins
//! and allocations. Exhausting it also panics.
//!
//! ```
//! use vram_mvcc::Buffer;
//! # fn main() -> vram_mvcc::Result<()> {
//! let data = Buffer::host(b"abcdefgh", 4)?;
//! let old = data.snapshot();
//! let mut tx = data.begin();
//! tx.write(5, b"XY")?;
//! let new = tx.commit()?;
//! assert_eq!(old.shared_pages(&new), 1);
//! let mut dst = [0; 8];
//! new.read(0, &mut dst)?;
//! assert_eq!(&dst, b"abcdeXYh");
//! old.read(0, &mut dst)?;
//! assert_eq!(&dst, b"abcdefgh");
//! # Ok(()) }
//! ```
#![deny(missing_docs)]
#![cfg_attr(not(feature = "cuda"), deny(unsafe_code))]
#![cfg_attr(
    not(test),
    deny(
        unused_crate_dependencies,
        clippy::missing_panics_doc,
        clippy::multiple_unsafe_ops_per_block,
        clippy::unwrap_used,
        clippy::panic,
        clippy::unreachable,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )
)]

use std::collections::btree_map::{BTreeMap, Entry};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};

mod diagnostics;
pub use diagnostics::{Diagnostics, Holder, Owner, PageInfo, Stats};
use diagnostics::{Pin, Ticket, Tracker};

#[cfg(feature = "cuda")]
pub mod cuda;
mod error;
pub use error::{Error, Result};

enum Page {
    Host(Box<[u8]>, Ticket),
    #[cfg(feature = "cuda")]
    Cuda(cuda::Page),
}

fn host_page(size: usize) -> Result<Box<[u8]>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| Error::Capacity)?;
    bytes.resize(size, 0);
    Ok(bytes.into_boxed_slice())
}

impl Page {
    fn ticket(&self) -> &Ticket {
        match self {
            Self::Host(_, t) => t,
            #[cfg(feature = "cuda")]
            Self::Cuda(p) => p.ticket(),
        }
    }

    fn fork(&self, overwrite: Option<usize>) -> Result<Self> {
        match self {
            Self::Host(p, t) => {
                let mut copy = host_page(p.len())?;
                if overwrite.is_none() {
                    copy.copy_from_slice(p);
                    t.tracker.update(|s| {
                        s.host_copies += 1;
                        s.host_copy_bytes += p.len() as u64;
                    });
                }
                Ok(Self::Host(copy, t.tracker.allocate(p.len(), false)))
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(p) => p.fork(overwrite).map(Self::Cuda),
        }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        match self {
            Self::Host(p, _) => {
                p[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(p) => p.write(offset, bytes),
        }
    }

    fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Host(p, _) => {
                dst.copy_from_slice(&p[offset..offset + dst.len()]);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(p) => p.read(offset, dst),
        }
    }
}

type PageTable = Arc<Vec<Arc<Page>>>;

/// Local version coordinates. Generation numbers are branch-local.
/// Process and numeric IDs are diagnostic labels for a running owner,
/// not credentials, persistent IDs or the publication comparison itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Identity {
    /// Process that assigned these local IDs.
    pub process: u32,
    /// Shared by a root and all its descendants.
    pub family: u64,
    /// Distinct for each independently mutable head.
    pub branch: u64,
    /// Monotonic generation of this branch.
    pub generation: u64,
}

/// # Panics
/// Panics if the process has exhausted its identity space.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut current = NEXT.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .expect("local identity space exhausted");
        match NEXT.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(id) => return id,
            Err(actual) => current = actual,
        }
    }
}

impl Identity {
    fn root(generation: u64) -> Self {
        Self {
            process: std::process::id(),
            family: next_id(),
            branch: next_id(),
            generation,
        }
    }
}

#[derive(Clone)]
struct ForkBase {
    identity: Identity,
    // The parent pins the exact version for as long as promotion could succeed.
    // Once it advances, a child need not retain any overwritten parent pages.
    token: Weak<Version>,
}

pub(crate) struct Version {
    identity: Identity,
    parent: Option<ForkBase>,
    imported_from: Option<Identity>,
    tracker: Tracker,
    len: usize,
    size: usize,
    pages: PageTable,
}

fn count_pages(len: usize, size: usize) -> Result<usize> {
    if len == 0 || size == 0 {
        return Err(Error::Layout);
    }
    let count = len.div_ceil(size);
    let extent = count.checked_mul(size).ok_or(Error::Layout)?;
    if extent > isize::MAX as usize {
        return Err(Error::Layout);
    }
    Ok(count)
}

impl Version {
    fn check(&self, offset: usize, n: usize) -> Result<()> {
        if offset > self.len || n > self.len - offset {
            return Err(Error::Bounds {
                offset,
                count: n,
                len: self.len,
            });
        }
        Ok(())
    }

    fn read(
        &self,
        mut offset: usize,
        mut dst: &mut [u8],
        edits: Option<&BTreeMap<usize, Page>>,
    ) -> Result<()> {
        self.check(offset, dst.len())?;
        while !dst.is_empty() {
            let (index, start) = (offset / self.size, offset % self.size);
            let take = dst.len().min(self.size - start);
            let page = edits
                .and_then(|m| m.get(&index))
                .unwrap_or(&self.pages[index]);
            page.read(start, &mut dst[..take])?;
            dst = &mut dst[take..];
            offset += take;
        }
        Ok(())
    }
}

/// A cloneable handle to the latest published version of a fixed-size buffer.
/// All clones share the same head. Cloning a snapshot pins one version.
/// Taking a snapshot or starting a transaction may wait for a publication.
/// The write lock covers the head check and swap. Page copies, callbacks and
/// CUDA calls run outside that lock.
#[derive(Clone)]
pub struct Buffer {
    head: Arc<RwLock<Snapshot>>,
}

impl Buffer {
    fn from_version(v: Version) -> Self {
        Self {
            head: Arc::new(RwLock::new(Snapshot::pin(Arc::new(v), Owner::Head))),
        }
    }

    fn create(
        len: usize,
        size: usize,
        tracker: Tracker,
        mut alloc: impl FnMut(usize) -> Result<Page>,
    ) -> Result<Self> {
        let count = count_pages(len, size)?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|_| Error::Capacity)?;
        for i in 0..count {
            pages.push(Arc::new(alloc(i * size)?));
        }
        Ok(Self::from_version(Version {
            identity: Identity::root(0),
            parent: None,
            imported_from: None,
            tracker,
            len,
            size,
            pages: Arc::new(pages),
        }))
    }

    /// Build a host buffer from nonempty bytes. The last page is padded with zeros.
    ///
    /// # Errors
    /// Returns [`Error::Layout`] for empty input, zero page size or an oversized
    /// padded length. Returns [`Error::Capacity`] if a page or table cannot be reserved.
    pub fn host(bytes: &[u8], page_size: usize) -> Result<Self> {
        Self::host_in(bytes, page_size, Tracker::default())
    }

    /// Build a host buffer and observe its entire family, including future forks.
    ///
    /// # Errors
    /// The same layout and reservation errors as [`Self::host`] apply.
    pub fn host_with_diagnostics(
        bytes: &[u8],
        page_size: usize,
        observer: &Diagnostics,
    ) -> Result<Self> {
        Self::host_in(bytes, page_size, Tracker(Some(observer.clone())))
    }

    fn host_in(bytes: &[u8], page_size: usize, tracker: Tracker) -> Result<Self> {
        Self::create(bytes.len(), page_size, tracker.clone(), |start| {
            let n = page_size.min(bytes.len() - start);
            let mut page = host_page(page_size)?;
            page[..n].copy_from_slice(&bytes[start..start + n]);
            Ok(Page::Host(page, tracker.allocate(page_size, false)))
        })
    }

    fn current(&self) -> Arc<Version> {
        self.head
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .clone()
    }

    /// Pin the current page table in O(1). No copies or driver calls.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        Snapshot::pin(self.current(), Owner::Snapshot)
    }

    /// Publish an earlier snapshot of this same branch as a fresh generation.
    /// No data pages are allocated or copied. An older transaction cannot undo the restore.
    ///
    /// # Errors
    /// Returns [`Error::ForeignSnapshot`] for a different branch, [`Error::Conflict`]
    /// if the head changes during restore, or [`Error::VersionExhausted`] on overflow.
    pub fn restore(&self, snapshot: &Snapshot) -> Result<Snapshot> {
        self.restore_from(&self.current(), snapshot)
    }

    fn restore_from(&self, base: &Arc<Version>, snapshot: &Snapshot) -> Result<Snapshot> {
        if base.identity.branch != snapshot.identity().branch {
            return Err(Error::ForeignSnapshot);
        }
        self.publish(base, Some(snapshot.0.pages.clone()))
    }

    /// Publish a selected immutable generation from a direct child branch.
    /// The head must still be the exact version from which that child was
    /// forked. Even a restore of identical data invalidates the fork base.
    /// The child is unchanged. No merging, copying or implicit rebasing occurs.
    ///
    /// # Errors
    /// Returns [`Error::ForeignSnapshot`] for a candidate outside a direct child,
    /// [`Error::Conflict`] for a stale fork base or [`Error::VersionExhausted`] on overflow.
    pub fn promote(&self, candidate: &Snapshot) -> Result<Snapshot> {
        let fork = candidate.0.parent.as_ref().ok_or(Error::ForeignSnapshot)?;
        let current = self.current();
        if fork.identity.family != current.identity.family
            || fork.identity.branch != current.identity.branch
        {
            return Err(Error::ForeignSnapshot);
        }
        let base = fork.token.upgrade().ok_or(Error::Conflict {
            expected: fork.identity.generation,
            actual: current.identity.generation,
        })?;
        // publish compares this exact fork token with the head under the lock.
        self.publish(&base, Some(candidate.0.pages.clone()))
    }

    fn publish(&self, base: &Arc<Version>, pages: Option<PageTable>) -> Result<Snapshot> {
        // The caller pins the old head until after unlock. No page destructor
        // or GPU operation runs in the critical section.
        let next = if let Some(pages) = pages {
            Arc::new(Version {
                identity: Identity {
                    generation: base
                        .identity
                        .generation
                        .checked_add(1)
                        .ok_or(Error::VersionExhausted)?,
                    ..base.identity
                },
                parent: base.parent.clone(),
                imported_from: None,
                tracker: base.tracker.clone(),
                len: base.len,
                size: base.size,
                pages,
            })
        } else {
            base.clone()
        };
        let mut head = self.head.write().unwrap_or_else(|e| e.into_inner());
        if !Arc::ptr_eq(base, &head.0) {
            return Err(Error::Conflict {
                expected: base.identity.generation,
                actual: head.version(),
            });
        }
        head.1.replace_head(&next);
        head.0 = next.clone();
        drop(head);
        Ok(Snapshot::pin(next, Owner::Snapshot))
    }

    /// Begin an optimistic transaction using the current snapshot.
    pub fn begin(&self) -> Transaction {
        Transaction {
            buffer: self.clone(),
            base: Snapshot::pin(self.current(), Owner::Transaction),
            dirty: BTreeMap::new(),
            failed: false,
        }
    }
}

/// Immutable page table. Valid even after the original buffer is dropped.
pub struct Snapshot(Arc<Version>, Pin);

impl Clone for Snapshot {
    fn clone(&self) -> Self {
        Self::pin(self.0.clone(), Owner::Snapshot)
    }
}

impl Snapshot {
    fn pin(version: Arc<Version>, role: Owner) -> Self {
        let pin = version.tracker.pin(&version, role);
        Self(version, pin)
    }

    /// Start an independent branch at generation zero in O(1), sharing this
    /// page table. A fork of an import is local and cannot be promoted into
    /// the exporting family. Cloning the returned buffer shares its head.
    ///
    /// # Panics
    /// Panics if the process has exhausted its branch IDs.
    #[must_use]
    pub fn fork(&self) -> Buffer {
        Buffer::from_version(Version {
            identity: Identity {
                branch: next_id(),
                generation: 0,
                ..self.identity()
            },
            parent: Some(ForkBase {
                identity: self.identity(),
                token: Arc::downgrade(&self.0),
            }),
            imported_from: None,
            tracker: self.0.tracker.clone(),
            len: self.byte_len(),
            size: self.page_size(),
            pages: self.0.pages.clone(),
        })
    }

    /// Maximal half-open runs of replaced page positions in the same family.
    /// A replacement counts even if all its bytes match. No device reads.
    ///
    /// # Errors
    /// Returns [`Error::ForeignSnapshot`] if the snapshots belong to different families.
    pub fn diff_pages(&self, other: &Self) -> Result<Vec<Range<usize>>> {
        if self.identity().family != other.identity().family {
            return Err(Error::ForeignSnapshot);
        }
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for (i, (a, b)) in self.0.pages.iter().zip(other.0.pages.iter()).enumerate() {
            if !Arc::ptr_eq(a, b) {
                match ranges.last_mut() {
                    Some(r) if r.end == i => r.end += 1,
                    _ => ranges.push(i..i + 1),
                }
            }
        }
        Ok(ranges)
    }

    /// Local family, branch and generation coordinates of this snapshot.
    pub fn identity(&self) -> Identity {
        self.0.identity
    }

    /// Original owner's coordinates for a direct import only. Import creates
    /// a fresh local family even if the exporter lives in the same process.
    pub fn imported_from(&self) -> Option<Identity> {
        self.0.imported_from
    }

    /// Monotonic generation number within this branch, starting at zero for
    /// local roots and forks. Imports retain the transmitted generation.
    pub fn version(&self) -> u64 {
        self.0.identity.generation
    }
    /// Logical byte length, excluding padding. Always positive.
    pub fn byte_len(&self) -> usize {
        self.0.len
    }
    /// Physical bytes per page.
    pub fn page_size(&self) -> usize {
        self.0.size
    }
    /// Number of pages in this snapshot.
    pub fn page_count(&self) -> usize {
        self.0.pages.len()
    }

    /// Count identical page objects at equal offsets. Imported handles create
    /// new local page objects and are not compared by physical GPU address.
    pub fn shared_pages(&self, other: &Self) -> usize {
        self.0
            .pages
            .iter()
            .zip(other.0.pages.iter())
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count()
    }

    /// Copy the specified bytes into a host slice.
    ///
    /// # Errors
    /// [`Error::Bounds`] leaves the destination unchanged. A CUDA failure can
    /// leave a prefix filled with data from earlier pages.
    pub fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.0.read(offset, dst, None)
    }
}

/// Private edits to a single buffer. Dropping this value discards all edits.
/// After a write error, reads, writes and commit return [`Error::Aborted`].
#[must_use = "a transaction only publishes its changes on commit"]
pub struct Transaction {
    buffer: Buffer,
    base: Snapshot,
    dirty: BTreeMap<usize, Page>,
    failed: bool,
}

impl Transaction {
    /// The immutable version at the start of this transaction.
    pub fn base(&self) -> &Snapshot {
        &self.base
    }

    /// Number of private pages, including any allocated before a failed write.
    pub fn dirty_pages(&self) -> usize {
        self.dirty.len()
    }

    /// Read the starting version overlaid with this transaction's own writes.
    ///
    /// # Errors
    /// Returns [`Error::Aborted`] after a failed edit or [`Error::Bounds`] for an
    /// invalid range. A CUDA error can leave a partially updated destination.
    pub fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if self.failed {
            return Err(Error::Aborted);
        }
        self.base.0.read(offset, dst, Some(&self.dirty))
    }

    fn private(&mut self, index: usize, overwrite: Option<usize>) -> Result<&mut Page> {
        Ok(match self.dirty.entry(index) {
            Entry::Occupied(o) => o.into_mut(),
            Entry::Vacant(v) => {
                let page = self.base.0.pages[index].fork(overwrite)?;
                page.ticket().mark_private(&self.base.1, index);
                v.insert(page)
            }
        })
    }

    /// Copy host bytes into private pages. A first full-page overwrite skips
    /// copying the old page. This includes all logical bytes of a short tail
    /// page, whose padding is zeroed. Only the first edit allocates storage.
    ///
    /// # Errors
    /// An invalid range, a failed reservation or a CUDA error aborts the transaction.
    /// Further edits return [`Error::Aborted`].
    pub fn write(&mut self, mut offset: usize, mut bytes: &[u8]) -> Result<()> {
        if self.failed {
            return Err(Error::Aborted);
        }
        // Keep the flag set if a later page fails or the caller catches a panic.
        self.failed = true;
        self.base.0.check(offset, bytes.len())?;
        let size = self.base.page_size();
        while !bytes.is_empty() {
            let start = offset % size;
            let take = bytes.len().min(size - start);
            let full = start == 0 && take == size.min(self.base.byte_len() - offset);
            self.private(offset / size, full.then_some(take))?
                .write(start, &bytes[..take])?;
            bytes = &bytes[take..];
            offset += take;
        }
        self.failed = false;
        Ok(())
    }

    /// Discard all edits. Equivalent to dropping this transaction.
    pub fn rollback(self) {}

    /// Atomically publish and pin the new version. Any intervening commit
    /// that changed the head causes a conflict, even for disjoint page sets.
    /// An empty commit still checks for conflicts and does not advance the version.
    ///
    /// # Errors
    /// Returns [`Error::Aborted`] after a failed edit, [`Error::Conflict`] if the head
    /// changed, [`Error::Capacity`] if the table cannot be reserved or
    /// [`Error::VersionExhausted`] on overflow. All private edits are discarded.
    pub fn commit(self) -> Result<Snapshot> {
        if self.failed {
            return Err(Error::Aborted);
        }
        let base = &self.base.0;
        let pages = if self.dirty.is_empty() {
            None
        } else {
            let mut pages = Vec::new();
            pages
                .try_reserve_exact(base.pages.len())
                .map_err(|_| Error::Capacity)?;
            pages.extend(base.pages.iter().cloned());
            base.tracker
                .update(|s| s.table_refs_copied += pages.len() as u64);
            for (i, p) in self.dirty {
                pages[i] = Arc::new(p);
            }
            Some(Arc::new(pages))
        };
        self.buffer.publish(base, pages)
    }
}

#[cfg(test)]
#[path = "../tests/support/orders.rs"]
mod orders;
