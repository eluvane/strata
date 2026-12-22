//! A byte-for-byte oracle. Each reference generation owns a full byte copy.
//! The extra stamps model page identity for identical replacements.
use std::collections::BTreeSet;
use vram_mvcc::{Buffer, Error, Snapshot, Transaction};

const LEN: usize = 37;
const BRANCHES: usize = 4;
const SLOTS: usize = 6;

#[derive(Clone)]
struct CopyVersion {
    branch: u64,
    generation: u64,
    parent: Option<(u64, u64)>,
    bytes: [u8; LEN],
    stamps: Vec<usize>,
}

impl CopyVersion {
    fn fork(&self, branch: u64) -> Self {
        Self {
            branch,
            generation: 0,
            parent: Some((self.branch, self.generation)),
            ..self.clone()
        }
    }
    fn publish(&mut self, data: &Self) {
        self.generation += 1;
        self.bytes = data.bytes;
        self.stamps.clone_from(&data.stamps);
    }
    fn check(&self, s: &Snapshot) {
        assert_eq!(s.version(), self.generation);
        assert_eq!(s.identity().branch, self.branch);
        let mut bytes = [0; LEN];
        s.read(0, &mut bytes).unwrap();
        assert_eq!(bytes, self.bytes);
    }
    fn conflict(&self, expected: u64) -> Error {
        Error::Conflict {
            expected,
            actual: self.generation,
        }
    }
}

struct Pending {
    tx: Transaction,
    local: CopyVersion,
    failed: bool,
    dirty: BTreeSet<usize>,
}

struct Subject {
    b: Buffer,
    head: CopyVersion,
    pending: Option<Pending>,
}

impl Subject {
    fn begin(&mut self) {
        self.pending = Some(Pending {
            tx: self.b.begin(),
            local: self.head.clone(),
            failed: false,
            dirty: BTreeSet::new(),
        });
    }

    fn finish(&mut self) {
        let Some(p) = self.pending.take() else {
            return;
        };
        let result = p.tx.commit();
        if p.failed {
            assert_eq!(result.err(), Some(Error::Aborted));
        } else if self.head.generation != p.local.generation {
            assert_eq!(result.err(), Some(self.head.conflict(p.local.generation)));
        } else {
            if !p.dirty.is_empty() {
                self.head.publish(&p.local);
            }
            self.head.check(&result.unwrap());
        }
    }

    fn publish(&mut self, s: &Snapshot, other: &CopyVersion, promote: bool) {
        let result = if promote {
            self.b.promote(s)
        } else {
            self.b.restore(s)
        };
        let base = if promote {
            other.parent
        } else {
            Some((other.branch, self.head.generation))
        };
        match base {
            Some((branch, generation)) if branch == self.head.branch => {
                if generation != self.head.generation {
                    assert_eq!(result.err(), Some(self.head.conflict(generation)));
                } else {
                    self.head.publish(other);
                    self.head.check(&result.unwrap());
                }
            }
            _ => assert_eq!(result.err(), Some(Error::ForeignSnapshot)),
        }
    }

    fn check(&self) {
        let s = self.b.clone().snapshot();
        self.head.check(&s);
        if let Some(p) = &self.pending {
            let mut observed = [0; LEN];
            let read = p.tx.read(0, &mut observed);
            if p.failed {
                assert_eq!(read, Err(Error::Aborted));
            } else {
                read.unwrap();
                assert_eq!(observed, p.local.bytes);
                assert_eq!(p.tx.dirty_pages(), p.dirty.len());
            }
        }
    }
}

fn replay(size: usize, ops: &[u64]) {
    let b = Buffer::host(&[0; LEN], size).unwrap();
    let root = b.snapshot();
    let family = root.identity().family;
    let initial = CopyVersion {
        branch: root.identity().branch,
        generation: 0,
        parent: None,
        bytes: [0; LEN],
        stamps: vec![0; LEN.div_ceil(size)],
    };
    let mut ids = BTreeSet::from([initial.branch]);
    let mut saved = vec![(root.clone(), initial.clone()); SLOTS];
    let mut subjects = vec![Subject {
        b,
        head: initial.clone(),
        pending: None,
    }];
    for _ in 1..BRANCHES {
        let b = root.fork();
        let id = b.snapshot().identity().branch;
        assert!(ids.insert(id));
        subjects.push(Subject {
            b,
            head: initial.fork(id),
            pending: None,
        });
    }
    for (step, op) in ops.iter().enumerate() {
        let [kind, a, h, c, start, len, value, source] = op.to_le_bytes();
        let a = a as usize % BRANCHES;
        let h = h as usize % SLOTS;
        let c = c as usize % BRANCHES;
        let action = kind % 16;
        match action {
            0 => subjects[a].begin(),
            1..=5 => {
                let subject = &mut subjects[a];
                if subject.pending.is_none() {
                    subject.begin();
                }
                let p = subject.pending.as_mut().unwrap();
                let offset = start as usize % (LEN + 1);
                let n = len as usize % (LEN - offset + 1);
                let data = if action == 4 {
                    p.local.bytes[offset..offset + n].to_vec()
                } else {
                    vec![value; n]
                };
                let pos = if action == 5 { LEN + 1 } else { offset };
                let result = p.tx.write(pos, &data);
                if p.failed {
                    assert_eq!(result, Err(Error::Aborted));
                } else if pos > LEN {
                    assert!(matches!(result, Err(Error::Bounds { .. })));
                    p.failed = true;
                } else {
                    result.unwrap();
                    p.local.bytes[offset..offset + n].copy_from_slice(&data);
                    for i in offset..offset + n {
                        p.local.stamps[i / size] = step + 1;
                        p.dirty.insert(i / size);
                    }
                }
            }
            6..=8 => subjects[a].finish(),
            9 => {
                if let Some(p) = subjects[a].pending.take() {
                    p.tx.rollback();
                }
            }
            10 | 11 => saved[h] = (subjects[a].b.snapshot(), subjects[a].head.clone()),
            12 => subjects[a].publish(&saved[h].0, &saved[h].1, false),
            13 => {
                let (s, m) = if source % 2 == 0 {
                    saved[h].clone()
                } else {
                    (subjects[a].b.snapshot(), subjects[a].head.clone())
                };
                let b = s.fork();
                let id = b.snapshot().identity().branch;
                assert!(ids.insert(id));
                subjects[1 + c % (BRANCHES - 1)] = Subject {
                    b,
                    head: m.fork(id),
                    pending: None,
                };
            }
            _ => {
                let (s, m) = if source % 2 == 0 {
                    saved[h].clone()
                } else {
                    (subjects[c].b.snapshot(), subjects[c].head.clone())
                };
                subjects[a].publish(&s, &m, true);
            }
        }
        for subject in &subjects {
            subject.check();
        }
        let (pin, copy) = &saved[h];
        copy.check(pin);
        let current = subjects[a].b.snapshot();
        assert_eq!(current.identity().family, family);
        let changed: Vec<_> = subjects[a]
            .head
            .stamps
            .iter()
            .zip(&copy.stamps)
            .enumerate()
            .filter_map(|(i, (l, r))| (l != r).then_some(i))
            .collect();
        let ranges = current.diff_pages(pin).unwrap();
        assert!(ranges.windows(2).all(|pair| pair[0].end < pair[1].start));
        assert_eq!(ranges.into_iter().flatten().collect::<Vec<_>>(), changed);
        assert_eq!(current.shared_pages(pin), copy.stamps.len() - changed.len());
    }
    for (s, m) in saved {
        m.check(&s);
    }
}

fn fails(size: usize, ops: &[u64]) -> bool {
    std::panic::catch_unwind(|| replay(size, ops)).is_err()
}

// Remove chunks and then individual operations until no single deletion
// reproduces the failure. Keep the exact data for a standalone replay.
fn minimize(mut ops: Vec<u64>, size: usize) -> Vec<u64> {
    let mut width = ops.len().div_ceil(2);
    while width > 0 {
        let mut start = 0;
        while start < ops.len() {
            let mut shorter = ops.clone();
            shorter.drain(start..(start + width).min(ops.len()));
            if fails(size, &shorter) {
                ops = shorter;
                start = 0;
            } else {
                start += width;
            }
        }
        width /= 2;
    }
    ops
}

#[test]
fn randomized_full_copy_histories_with_replay() {
    if let Ok(input) = std::env::var("MVCC_HISTORY_REPLAY") {
        let mut words = input.split(',');
        let size = words.next().unwrap().parse().unwrap();
        let ops = words
            .map(|s| u64::from_str_radix(s, 16).unwrap())
            .collect::<Vec<_>>();
        replay(size, &ops);
        return;
    }
    for size in [1, 3, 7, 16, 37, 64] {
        for seed in 1..=8u64 {
            let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15);
            let ops: Vec<_> = (0..1000)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x
                })
                .collect();
            if fails(size, &ops) {
                let minimal = minimize(ops, size);
                let mut input = size.to_string();
                for op in minimal {
                    input.push_str(&format!(",{op:016x}"));
                }
                let dir = std::env::var("MVCC_REPRO_DIR").unwrap_or_else(|_| "target/repro".into());
                let path = format!("{dir}/history-{size}-{seed}.txt");
                if let Err(error) =
                    std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, &input))
                {
                    eprintln!("Cannot save {path}: {error}");
                }
                panic!("size {size}, seed {seed}, replay with MVCC_HISTORY_REPLAY={input} cargo test --test histories");
            }
        }
    }
}
