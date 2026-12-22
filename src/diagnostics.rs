//! Optional, local resource accounting. No driver queries, device pointers
//! or strong page references are stored in the observer.
use crate::{Error, Identity, Version};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

/// Local resources and cumulative work since the observer was created.
/// Bytes include page padding. Imports, mappings and data are separate
/// quantities and must not be added to estimate physical GPU memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Local host and CUDA data pages, excluding imported handles.
    pub live_allocations: usize,
    /// Number of bytes in local data pages.
    pub live_bytes: usize,
    /// High-water mark of local data bytes.
    pub peak_bytes: usize,
    /// Number of successfully created local pages, including discarded edits.
    pub allocations: u64,
    /// Live imported CUDA allocation handles, possibly aliases.
    pub live_imports: usize,
    /// Logical physical extent of those handles, including padding.
    pub imported_bytes: usize,
    /// Live CUDA virtual address reservations.
    pub reservations: usize,
    /// Reserved CUDA virtual address space in bytes.
    pub reserved_bytes: usize,
    /// Live CUDA mappings, counted per page, including read-only aliases.
    pub mappings: usize,
    /// Total mapped virtual bytes.
    pub mapped_bytes: usize,
    /// Peak mapped virtual bytes.
    pub peak_mapped_bytes: usize,
    /// Independent buffer heads. A cloned buffer shares one head.
    pub heads: usize,
    /// Explicit snapshot handles, including clones and imported snapshots.
    pub snapshots: usize,
    /// Active transactions, including aborted ones until dropped.
    pub transactions: usize,
    /// Read-only CUDA views.
    pub views: usize,
    /// Live callback streams.
    pub streams: usize,
    /// Completed host page copies on first write.
    pub host_copies: u64,
    /// Bytes in those host page copies.
    pub host_copy_bytes: u64,
    /// Successful device-to-device copy submissions by the library.
    pub d2d_copies: u64,
    /// Total bytes in those submissions.
    pub d2d_bytes: u64,
    /// Host-to-device bytes submitted by the library.
    pub h2d_bytes: u64,
    /// Device-to-host bytes read by the library.
    pub d2h_bytes: u64,
    /// Stream synchronization calls by the library, including failures.
    pub waits: u64,
    /// Host nanoseconds spent in those calls.
    pub wait_ns: u64,
    /// References copied to construct nonempty commit tables, including conflicts.
    pub table_refs_copied: u64,
    /// Lifetime number of reported cleanup failures, even after draining.
    pub cleanup_errors: u64,
}

/// Why an allocation is live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    /// Current head of a buffer or branch.
    Head,
    /// Explicit snapshot.
    Snapshot,
    /// Starting point or private edit of an active transaction.
    Transaction,
    /// Read-only contiguous CUDA view.
    View,
}

/// A particular pin of a page. For transactions, the identity is the base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holder {
    /// Unique within the observer. Cloning a snapshot creates another pin.
    pub pin: u64,
    /// Type of reference.
    pub owner: Owner,
    /// Local version identity.
    pub identity: Identity,
    /// Zero-based page position.
    pub index: usize,
    /// True for a private, unpublished edit.
    pub private: bool,
}

/// One local page object, never a CUDA physical address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageInfo {
    /// Unique within the observer.
    pub id: u64,
    /// Physical page size in bytes.
    pub bytes: usize,
    /// Whether this is an imported allocation handle.
    pub imported: bool,
    /// All observed references, without retaining any pages after inspection.
    pub holders: Vec<Holder>,
}

struct AllocationInfo {
    bytes: usize,
    imported: bool,
    edit: Option<(u64, usize)>,
}

#[derive(Default)]
struct State {
    stats: Stats,
    sequence: u64,
    pins: HashMap<u64, (Owner, Weak<Version>)>,
    pages: HashMap<u64, AllocationInfo>,
    errors: VecDeque<Error>,
}

impl State {
    /// # Panics
    /// Panics if this observer has exhausted its ID space.
    fn next(&mut self) -> u64 {
        self.sequence = self
            .sequence
            .checked_add(1)
            .expect("diagnostic ID exhausted");
        self.sequence
    }
    fn count(&mut self, role: Owner) -> &mut usize {
        match role {
            Owner::Head => &mut self.stats.heads,
            Owner::Snapshot => &mut self.stats.snapshots,
            Owner::Transaction => &mut self.stats.transactions,
            Owner::View => &mut self.stats.views,
        }
    }
}

/// Opt-in, thread-safe observer. Pass one observer to the constructors of
/// all buffers or CUDA contexts you want to account for together. Poll it
/// after the last buffer is dropped to observe reclamation and cleanup errors.
///
/// ```
/// use vram_mvcc::{Buffer, Diagnostics};
/// # fn main() -> vram_mvcc::Result<()> {
/// let d = Diagnostics::new();
/// let b = Buffer::host_with_diagnostics(b"abcdefgh", 4, &d)?;
/// let old = b.snapshot();
/// let mut tx = b.begin();
/// tx.write(0, b"1")?;
/// tx.commit()?;
/// assert_eq!(d.stats().live_allocations, 3);
/// drop(old);
/// assert_eq!(d.stats().live_allocations, 2);
/// # Ok(()) }
/// ```
#[derive(Clone, Default)]
pub struct Diagnostics(Arc<Mutex<State>>);

impl Diagnostics {
    /// Create an empty, independent observation domain.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take a consistent copy of the counters. These reflect Rust ownership.
    /// After a driver cleanup failure the device's actual state may differ.
    pub fn stats(&self) -> Stats {
        self.lock().stats
    }

    /// Take the most recent 64 cleanup failures in chronological order.
    /// Destructors cannot propagate errors through the operation's return value.
    pub fn take_cleanup_errors(&self) -> Vec<Error> {
        self.lock().errors.drain(..).collect()
    }

    /// Inspect individual pages, ordered by allocation ID. Cost is proportional
    /// to the number of page references examined plus sorting. At a concurrent
    /// transition a page under construction or destruction may have no holder.
    pub fn pages(&self) -> Vec<PageInfo> {
        // Never drop a strong version reference under the observer lock:
        // it may own the last page, whose destructor updates this observer.
        let state = self.lock();
        let pins = state.pins.clone();
        let mut edits = Vec::new();
        let mut pages: BTreeMap<_, _> = state
            .pages
            .iter()
            .map(|(&id, a)| {
                if let Some((pin, index)) = a.edit {
                    edits.push((id, pin, index));
                }
                (
                    id,
                    PageInfo {
                        id,
                        bytes: a.bytes,
                        imported: a.imported,
                        holders: Vec::new(),
                    },
                )
            })
            .collect();
        drop(state);
        for (&pin, (owner, version)) in &pins {
            if let Some(v) = version.upgrade() {
                for (index, page) in v.pages.iter().enumerate() {
                    if let Some(p) = pages.get_mut(&page.ticket().id) {
                        p.holders.push(Holder {
                            pin,
                            owner: *owner,
                            identity: v.identity,
                            index,
                            private: false,
                        });
                    }
                }
            }
        }
        for (id, pin, index) in edits {
            if let (Some((Owner::Transaction, version)), Some(page)) =
                (pins.get(&pin), pages.get_mut(&id))
            {
                // Publication can precede the drop of the editing transaction's pin.
                if !page.holders.is_empty() {
                    continue;
                }
                if let Some(v) = version.upgrade() {
                    page.holders.push(Holder {
                        pin,
                        owner: Owner::Transaction,
                        identity: v.identity,
                        index,
                        private: true,
                    });
                }
            }
        }
        for page in pages.values_mut() {
            page.holders.sort_by_key(|h| (h.pin, h.index));
        }
        pages.into_values().collect()
    }
}

/// All instrumentation is optional, including the timer in Context::sync.
#[derive(Clone, Default)]
pub(crate) struct Tracker(pub Option<Diagnostics>);

impl Tracker {
    pub(crate) fn update(&self, f: impl FnOnce(&mut Stats)) {
        if let Some(d) = &self.0 {
            f(&mut d.lock().stats);
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cleanup(&self, result: crate::Result<()>) {
        if let (Some(d), Err(err)) = (&self.0, result) {
            let mut s = d.lock();
            s.stats.cleanup_errors += 1;
            if s.errors.len() == 64 {
                s.errors.pop_front();
            }
            s.errors.push_back(err);
        }
    }

    pub(crate) fn allocate(&self, bytes: usize, imported: bool) -> Ticket {
        let mut id = 0;
        if let Some(d) = &self.0 {
            let mut state = d.lock();
            id = state.next();
            state.pages.insert(
                id,
                AllocationInfo {
                    bytes,
                    imported,
                    edit: None,
                },
            );
            let s = &mut state.stats;
            if imported {
                s.live_imports += 1;
                s.imported_bytes += bytes;
            } else {
                s.live_allocations += 1;
                s.allocations += 1;
                s.live_bytes += bytes;
                s.peak_bytes = s.peak_bytes.max(s.live_bytes);
            }
        }
        Ticket {
            tracker: self.clone(),
            id,
        }
    }

    pub(crate) fn pin(&self, version: &Arc<Version>, role: Owner) -> Pin {
        let mut id = 0;
        if let Some(d) = &self.0 {
            let mut state = d.lock();
            id = state.next();
            state.pins.insert(id, (role, Arc::downgrade(version)));
            *state.count(role) += 1;
        }
        Pin {
            tracker: self.clone(),
            id,
        }
    }
}

pub(crate) struct Pin {
    tracker: Tracker,
    id: u64,
}

impl Pin {
    /// # Panics
    /// Panics if the observer has lost a live head pin.
    pub(crate) fn replace_head(&self, next: &Arc<Version>) {
        if let Some(d) = &self.tracker.0 {
            d.lock().pins.get_mut(&self.id).expect("live head pin").1 = Arc::downgrade(next);
        }
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(d) = &self.tracker.0 {
            let mut state = d.lock();
            let (role, _) = state.pins.remove(&self.id).expect("registered pin");
            *state.count(role) -= 1;
        }
    }
}

pub(crate) struct Ticket {
    pub tracker: Tracker,
    id: u64,
}

impl Ticket {
    /// # Panics
    /// Panics if the observer has lost a live allocation.
    pub(crate) fn mark_private(&self, tx: &Pin, index: usize) {
        if let Some(d) = &self.tracker.0 {
            d.lock()
                .pages
                .get_mut(&self.id)
                .expect("live allocation ticket")
                .edit = Some((tx.id, index));
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(d) = &self.tracker.0 {
            let mut state = d.lock();
            let a = state.pages.remove(&self.id).expect("registered allocation");
            if a.imported {
                state.stats.live_imports -= 1;
                state.stats.imported_bytes -= a.bytes;
            } else {
                state.stats.live_allocations -= 1;
                state.stats.live_bytes -= a.bytes;
            }
        }
    }
}
