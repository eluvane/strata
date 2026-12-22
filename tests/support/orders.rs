//! Exhaust all interleavings of four two-step operations. Start and finish
//! of restore straddle precisely the head capture used by the public method.
//! Critical sections are treated as atomic (not a weak-memory simulator).
use crate::{Buffer, Error, Snapshot};

fn check(s: &Snapshot, expected: (u64, u8), trace: &[usize]) {
    let mut bytes = [0; 11];
    s.read(0, &mut bytes).unwrap();
    assert_eq!(
        (s.version(), bytes),
        (expected.0, [expected.1; 11]),
        "trace {trace:?}"
    );
}

fn run(trace: &[usize]) {
    let b = Buffer::host(&[0; 11], 3).unwrap();
    let saved = b.snapshot();
    let mut setup = b.begin();
    setup.write(0, &[7; 11]).unwrap();
    setup.commit().unwrap();
    let mut head = (1u64, 7u8);
    let mut writers = [None, None];
    let mut reader = None;
    let mut restore = None;
    let mut started = [false; 4];
    for &actor in trace {
        if !started[actor] {
            started[actor] = true;
            match actor {
                0 | 1 => {
                    let mut t = b.begin();
                    t.write(0, &[actor as u8 + 1; 11]).unwrap();
                    writers[actor] = Some((t, head.0));
                }
                2 => reader = Some((b.snapshot(), head)),
                3 => restore = Some((b.current(), head.0)),
                _ => unreachable!(),
            }
        } else if actor == 2 {
            let (pinned, expected) = reader.take().unwrap();
            check(&pinned, expected, trace);
        } else {
            let (base, value, actual) = if actor == 3 {
                let (base, generation) = restore.take().unwrap();
                (generation, 0, b.restore_from(&base, &saved))
            } else {
                let (writer, generation) = writers[actor].take().unwrap();
                (generation, actor as u8 + 1, writer.commit())
            };
            if base == head.0 {
                head = (head.0 + 1, value);
                check(&actual.unwrap(), head, trace);
            } else {
                assert!(
                    matches!(actual,Err(Error::Conflict{expected,actual}) if expected==base && actual==head.0),
                    "stale publication in {trace:?}"
                );
            }
        }
        check(&b.snapshot(), head, trace);
        check(&saved, (0, 0), trace);
    }
}

fn explore(trace: &mut Vec<usize>, left: &mut [u8; 4]) -> usize {
    if trace.len() == 8 {
        run(trace);
        return 1;
    }
    let mut total = 0;
    for actor in 0..4 {
        if left[actor] == 0 {
            continue;
        }
        left[actor] -= 1;
        trace.push(actor);
        total += explore(trace, left);
        trace.pop();
        left[actor] += 1;
    }
    total
}

#[test]
fn all_2520_orders_two_writers_reader_and_restore() {
    assert_eq!(explore(&mut Vec::with_capacity(8), &mut [2; 4]), 2520);
}

#[test]
fn generation_exhaustion_preserves_the_published_table() {
    use crate::{Identity, Version};
    let initial = Buffer::host(b"abc", 2).unwrap().current();
    let b = Buffer::from_version(Version {
        identity: Identity::root(u64::MAX),
        parent: None,
        imported_from: None,
        tracker: initial.tracker.clone(),
        len: initial.len,
        size: initial.size,
        pages: initial.pages.clone(),
    });
    let old = b.snapshot();
    let mut t = b.begin();
    t.write(0, b"xyz").unwrap();
    assert!(matches!(t.commit(), Err(Error::VersionExhausted)));
    assert!(matches!(b.restore(&old), Err(Error::VersionExhausted)));
    assert!(matches!(
        b.promote(&old.fork().snapshot()),
        Err(Error::VersionExhausted)
    ));
    assert_eq!(b.begin().commit().unwrap().version(), u64::MAX);
    assert_eq!(old.shared_pages(&b.snapshot()), old.page_count());
}

#[test]
fn published_page_is_no_longer_a_private_edit() -> crate::Result<()> {
    use crate::{Diagnostics, Owner};
    use std::sync::Arc;

    let observer = Diagnostics::new();
    let buffer = Buffer::host_with_diagnostics(b"abc", 3, &observer)?;
    let mut tx = buffer.begin();
    tx.write(0, b"x")?;
    let edit = observer
        .pages()
        .into_iter()
        .find(|page| page.holders.iter().any(|holder| holder.private))
        .unwrap();
    let page = tx.dirty.remove(&0).unwrap();
    // Pause after the head swap while commit still holds the transaction pin.
    let published = buffer.publish(&tx.base.0, Some(Arc::new(vec![Arc::new(page)])))?;
    let pages = observer.pages();
    let holders = &pages
        .iter()
        .find(|page| page.id == edit.id)
        .unwrap()
        .holders;
    assert!(holders
        .iter()
        .any(|holder| holder.owner == Owner::Head && holder.identity == published.identity()));
    assert!(holders.iter().all(|holder| !holder.private));
    drop(tx);
    Ok(())
}
