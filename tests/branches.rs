use std::sync::Barrier;
use std::thread;
use vram_mvcc::{Buffer, Diagnostics, Error, Owner, Result, Snapshot};

fn bytes(s: &Snapshot) -> Vec<u8> {
    let mut out = vec![0; s.byte_len()];
    s.read(0, &mut out).unwrap();
    out
}

fn edited(b: &Buffer, offset: usize, value: u8) -> Result<Snapshot> {
    let mut t = b.begin();
    t.write(offset, &[value])?;
    t.commit()
}

#[test]
fn eight_experiments_have_one_winner_and_reclaim_every_loser() -> Result<()> {
    let d = Diagnostics::new();
    let root = Buffer::host_with_diagnostics(&[0; 96], 4, &d)?;
    let base = root.snapshot();
    let n = base.page_count();
    let children: Vec<_> = (0..8).map(|_| base.fork()).collect();
    assert_eq!(d.stats().heads, 9);
    assert_eq!(d.stats().allocations, n as u64);
    assert_eq!(d.stats().table_refs_copied, 0);
    for (i, b) in children.iter().enumerate() {
        let v = edited(b, 4 * i, (i + 1) as u8)?;
        assert_eq!(v.version(), 1);
        assert_eq!(v.identity().family, base.identity().family);
        assert_ne!(v.identity().branch, base.identity().branch);
        assert_eq!(
            v.diff_pages(&base)?.as_slice(),
            std::slice::from_ref(&(i..i + 1))
        );
        assert_eq!(v.shared_pages(&base), n - 1);
        assert_eq!(b.clone().snapshot().identity(), v.identity());
    }
    assert_eq!(d.stats().live_allocations, n + 8);
    assert_eq!(d.stats().peak_bytes, (n + 8) * 4);
    let stale = root.begin();
    let gate = Barrier::new(2);
    let results = thread::scope(|s| {
        let compete = |i: usize| {
            let v = children[i].snapshot();
            gate.wait();
            root.promote(&v)
        };
        let a = s.spawn(move || compete(0));
        let b = s.spawn(move || compete(1));
        [a.join().unwrap(), b.join().unwrap()]
    });
    let mut wins = 0;
    for (i, outcome) in results.into_iter().enumerate() {
        match outcome {
            Ok(v) => {
                wins += 1;
                assert_eq!(v.identity().branch, base.identity().branch);
                assert_eq!(v.version(), 1);
                assert_eq!(bytes(&v), bytes(&children[i].snapshot()));
                assert_eq!(v.shared_pages(&children[i].snapshot()), n);
            }
            Err(Error::Conflict {
                expected: 0,
                actual: 1,
            }) => (),
            _ => panic!("invalid promotion result"),
        }
    }
    assert_eq!(wins, 1);
    assert!(matches!(stale.commit(), Err(Error::Conflict { .. })));
    assert_eq!(bytes(&base), vec![0; 96]);
    drop((base, children));
    assert_eq!(d.stats().live_allocations, n);
    assert_eq!(d.stats().heads, 1);
    drop(root);
    assert_eq!(d.stats().live_bytes, 0);
    assert!(d.pages().is_empty());
    Ok(())
}

#[test]
fn diff_coalesces_adjacent_replacements_even_for_identical_payloads() -> Result<()> {
    let b = Buffer::host(b"abcdefghijk", 2)?;
    let base = b.snapshot();
    let branch = base.fork();
    let mut t = branch.begin();
    t.write(0, b"abcd")?;
    t.write(6, b"g")?;
    t.write(10, b"k")?;
    let v = t.commit()?;
    assert_eq!(bytes(&base), bytes(&v));
    assert_eq!(base.diff_pages(&v)?, [0..2, 3..4, 5..6]);
    assert_eq!(v.diff_pages(&base)?, base.diff_pages(&v)?);
    let selected = branch.snapshot();
    edited(&branch, 0, 9)?;
    let chosen = b.promote(&selected)?;
    assert!(chosen.diff_pages(&v)?.is_empty());
    assert_eq!(chosen.version(), 1);
    assert_ne!(bytes(&branch.snapshot()), bytes(&chosen));
    Ok(())
}

#[test]
fn restore_rejects_children_and_invalidates_the_exact_fork_base() -> Result<()> {
    let root = Buffer::host(b"abcd", 2)?;
    let base = root.snapshot();
    let child = base.fork();
    let grandchild = child.snapshot().fork();
    let unrelated = Buffer::host(b"abcd", 2)?;
    assert!(matches!(
        root.restore(&child.snapshot()),
        Err(Error::ForeignSnapshot)
    ));
    assert!(matches!(
        root.promote(&grandchild.snapshot()),
        Err(Error::ForeignSnapshot)
    ));
    assert!(matches!(
        unrelated.promote(&child.snapshot()),
        Err(Error::ForeignSnapshot)
    ));
    assert!(matches!(root.promote(&base), Err(Error::ForeignSnapshot)));
    assert_eq!(
        base.diff_pages(&unrelated.snapshot()),
        Err(Error::ForeignSnapshot)
    );
    let g = edited(&grandchild, 2, 1)?;
    let c = child.promote(&g)?;
    root.restore(&base)?;
    assert!(matches!(
        root.promote(&c),
        Err(Error::Conflict {
            expected: 0,
            actual: 1
        })
    ));
    assert_eq!(bytes(&root.snapshot()), b"abcd");
    Ok(())
}

#[test]
fn a_stale_fork_does_not_keep_overwritten_parent_pages() -> Result<()> {
    let d = Diagnostics::new();
    let root = Buffer::host_with_diagnostics(b"abcdefgh", 4, &d)?;
    let child = root.snapshot().fork();
    edited(&child, 0, 10)?;
    edited(&root, 0, 11)?;
    assert_eq!(d.stats().live_allocations, 3);
    assert!(matches!(
        root.promote(&child.snapshot()),
        Err(Error::Conflict {
            expected: 0,
            actual: 1
        })
    ));
    drop(root);
    assert_eq!(d.stats().live_allocations, 2);
    Ok(())
}

#[test]
fn observer_identifies_private_edits_and_never_owns_pages() -> Result<()> {
    let d = Diagnostics::new();
    let b = Buffer::host_with_diagnostics(b"abcdefgh", 4, &d)?;
    let old = b.snapshot();
    let copy = old.clone();
    let mut t = b.begin();
    t.write(0, b"0")?;
    t.write(2, b"2")?;
    t.write(4, b"full")?;
    let s = d.stats();
    assert_eq!((s.snapshots, s.heads, s.transactions), (2, 1, 1));
    assert_eq!(
        (
            s.live_allocations,
            s.allocations,
            s.host_copies,
            s.host_copy_bytes
        ),
        (4, 4, 1, 4)
    );
    let report = d.pages();
    assert_eq!(report.len(), 4);
    assert_eq!(report[0].holders.len(), 4);
    assert_eq!(report[2].holders.len(), 1);
    assert!(report[2].holders[0].private);
    assert_eq!(report[2].holders[0].owner, Owner::Transaction);
    assert_eq!(report[3].holders[0].index, 1);
    let latest = t.commit()?;
    assert_eq!(d.stats().transactions, 0);
    drop((old, copy, b));
    assert_eq!(d.stats().heads, 0);
    assert_eq!(d.stats().live_allocations, 2);
    assert!(d.pages().iter().all(|p| p.holders.len() == 1
        && p.holders[0].identity == latest.identity()
        && !p.holders[0].private));
    drop(latest);
    assert_eq!(d.stats().live_allocations, 0);
    assert_eq!(d.stats().table_refs_copied, 2);
    Ok(())
}

#[test]
fn short_last_page_full_replacement_needs_no_original_bytes() -> Result<()> {
    let d = Diagnostics::new();
    let b = Buffer::host_with_diagnostics(b"abcdefghij", 4, &d)?;
    let mut t = b.begin();
    t.write(4, b"ABCDEF")?;
    assert_eq!(d.stats().host_copies, 0);
    assert_eq!(bytes(&t.commit()?), b"abcdABCDEF");
    Ok(())
}
