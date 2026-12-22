use std::sync::{Arc, Barrier};
use std::thread;
use vram_mvcc::{Buffer, Error, Snapshot};

fn bytes(s: &Snapshot) -> Vec<u8> {
    let mut dst = vec![0; s.byte_len()];
    s.read(0, &mut dst).unwrap();
    dst
}

#[test]
fn edits_are_private_and_reuse_a_page() {
    let buf = Buffer::host(b"abcdefghijk", 4).unwrap();
    let mut tx = buf.begin();
    let old = tx.base().clone();
    tx.write(5, b"000").unwrap();
    tx.write(6, b"1").unwrap();
    assert_eq!(tx.dirty_pages(), 1);
    let mut data = [0; 7];
    tx.read(3, &mut data).unwrap();
    assert_eq!(&data, b"de010ij");
    assert_eq!(bytes(&buf.snapshot()), b"abcdefghijk");
    let new = tx.commit().unwrap();
    assert_eq!(new.version(), 1);
    assert_eq!(new.shared_pages(&old), 2);
    drop(buf);
    assert_eq!(bytes(&old), b"abcdefghijk");
    assert_eq!(bytes(&new), b"abcde010ijk");
}

#[test]
fn failed_late_write_aborts_the_whole_transaction() {
    let buf = Buffer::host(b"0123456789", 4).unwrap();
    let mut tx = buf.begin();
    tx.write(0, b"xy").unwrap();
    assert!(matches!(tx.write(9, b"12"), Err(Error::Bounds { .. })));
    let mut destination = [7];
    assert_eq!(tx.read(0, &mut destination), Err(Error::Aborted));
    assert_eq!(destination, [7]);
    assert_eq!(tx.write(0, b"0"), Err(Error::Aborted));
    assert!(matches!(tx.commit(), Err(Error::Aborted)));
    assert_eq!(bytes(&buf.snapshot()), b"0123456789");
    assert_eq!(buf.snapshot().version(), 0);
}

#[test]
fn layout_and_byte_boundaries() {
    assert!(matches!(Buffer::host(&[], 1), Err(Error::Layout)));
    assert!(matches!(Buffer::host(&[1], 0), Err(Error::Layout)));
    assert!(matches!(Buffer::host(&[1], usize::MAX), Err(Error::Layout)));
    let buf = Buffer::host(b"12345", 3).unwrap();
    let mut tx = buf.begin();
    tx.write(5, &[]).unwrap();
    let same = tx.commit().unwrap();
    assert_eq!(same.version(), 0);
    same.read(5, &mut []).unwrap();
    assert!(matches!(same.read(6, &mut []), Err(Error::Bounds { .. })));
    assert!(matches!(
        same.read(usize::MAX, &mut [0]),
        Err(Error::Bounds { .. })
    ));
    let mut tx = buf.begin();
    tx.write(2, b"678").unwrap();
    assert_eq!(tx.dirty_pages(), 2);
    assert_eq!(bytes(&tx.commit().unwrap()), b"12678");
}

#[test]
fn rollback_implicit_drop_and_empty_conflict() {
    let buf = Buffer::host(b"saved", 2).unwrap();
    let stale = buf.begin();
    for explicit in [false, true] {
        let mut tx = buf.begin();
        tx.write(0, b"gone!").unwrap();
        if explicit {
            tx.rollback();
        }
    }
    assert_eq!(bytes(&buf.snapshot()), b"saved");
    assert_eq!(buf.snapshot().version(), 0);
    let mut next = buf.begin();
    next.write(0, b"S").unwrap();
    next.commit().unwrap();
    assert!(matches!(
        stale.commit(),
        Err(Error::Conflict {
            expected: 0,
            actual: 1
        })
    ));
}

#[test]
fn concurrent_writers_cannot_lose_an_update() {
    let buf = Buffer::host(&[0; 16], 2).unwrap();
    let gate = Arc::new(Barrier::new(8));
    let jobs: Vec<_> = (1..=8)
        .map(|id| {
            let mut tx = buf.begin();
            let gate = gate.clone();
            thread::spawn(move || {
                tx.write(0, &[id; 16]).unwrap();
                gate.wait();
                (id, tx.commit())
            })
        })
        .collect();
    let mut winners = vec![];
    for job in jobs {
        match job.join().unwrap() {
            (id, Ok(_)) => winners.push(id),
            (
                _,
                Err(Error::Conflict {
                    expected: 0,
                    actual: 1,
                }),
            ) => (),
            _ => panic!("unexpected commit result"),
        }
    }
    assert_eq!(winners.len(), 1);
    assert_eq!(bytes(&buf.snapshot()), vec![winners[0]; 16]);
}

#[test]
fn readers_never_observe_a_torn_version() {
    let buf = Buffer::host(&[0; 257], 8).unwrap();
    let gate = Barrier::new(5);
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                gate.wait();
                for _ in 0..400 {
                    let snap = buf.snapshot();
                    thread::yield_now();
                    assert!(bytes(&snap).iter().all(|&b| b == snap.version() as u8));
                }
            });
        }
        gate.wait();
        for v in 1..=100 {
            let mut tx = buf.begin();
            tx.write(0, &[v; 257]).unwrap();
            tx.commit().unwrap();
        }
    });
    assert_eq!(buf.snapshot().version(), 100);
}

#[test]
fn deterministic_history_matches_full_copies() {
    let mut state = 0xfe11_u32;
    let mut rand = |n: usize| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as usize % n
    };
    for size in [1, 3, 7, 32, 63, 128] {
        let mut expected = vec![0; 63];
        let buf = Buffer::host(&expected, size).unwrap();
        let mut history = vec![];
        for step in 0..200 {
            let old = buf.snapshot();
            history.push((old.clone(), expected.clone()));
            let mut tx = buf.begin();
            let mut next = expected.clone();
            let mut touched = std::collections::BTreeSet::new();
            for _ in 0..rand(6) {
                let start = rand(64);
                let end = start + rand(64 - start);
                let payload: Vec<_> = (start..end).map(|_| rand(256) as u8).collect();
                tx.write(start, &payload).unwrap();
                touched.extend((start..end).map(|i| i / size));
                next[start..end].copy_from_slice(&payload);
            }
            assert_eq!(tx.dirty_pages(), touched.len());
            if step % 5 == 0 {
                tx.rollback();
            } else {
                let current = tx.commit().unwrap();
                assert_eq!(current.shared_pages(&old), old.page_count() - touched.len());
                expected = next;
            }
            assert_eq!(bytes(&buf.snapshot()), expected);
        }
        for (snap, copy) in history {
            assert_eq!(bytes(&snap), copy);
        }
    }
}

#[test]
fn restore_reuses_pages_without_rewinding_generation_numbers() {
    let buf = Buffer::host(b"initial", 4).unwrap();
    let first = buf.snapshot();
    let mut tx = buf.begin();
    tx.write(0, b"changed").unwrap();
    let second = tx.commit().unwrap();
    let stale = buf.begin();
    let restored = buf.restore(&first).unwrap();
    assert_eq!(restored.version(), 2);
    assert_eq!(restored.shared_pages(&first), first.page_count());
    assert_eq!(bytes(&buf.snapshot()), b"initial");
    assert_eq!(bytes(&second), b"changed");
    assert!(matches!(
        stale.commit(),
        Err(Error::Conflict {
            expected: 1,
            actual: 2
        })
    ));
    let alien = Buffer::host(b"initial", 4).unwrap();
    assert!(matches!(alien.restore(&first), Err(Error::ForeignSnapshot)));
}
