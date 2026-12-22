//! Both strategies use the same upload, transaction, mapping and query
//! paths. A single whole-buffer VMM page forces one full cuMemcpyDtoD.
use super::{Kernels, Result};
use crate::kernels::{QUERIES, REPEATS};
use std::time::Instant;
use vram_mvcc::cuda::Cuda;
use vram_mvcc::{Diagnostics, Error};

const PAGES: usize = 100;
const RECORD: usize = 16;
type Keys = [u64; QUERIES];
type Edit = (usize, [u8; RECORD]);

fn query(q: usize) -> [i32; 3] {
    let q = q as i32;
    [q * 101 - 303, q * 157 - 166, q * 193 - 99]
}

fn record(id: u32, xyz: [i32; 3]) -> [u8; RECORD] {
    let mut out = [0; RECORD];
    out[..4].copy_from_slice(&id.to_le_bytes());
    for (field, v) in out[4..].as_chunks_mut::<4>().0.iter_mut().zip(xyz) {
        field.copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn fixture(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    for (id, r) in bytes.as_chunks_mut::<RECORD>().0.iter_mut().enumerate() {
        let v = id as u32;
        let x = (v.wrapping_mul(2654435761) >> 22) as i32;
        let y = (v.wrapping_mul(2246822519) >> 22) as i32;
        let z = (v.wrapping_mul(3266489917) >> 22) as i32;
        // Positive x keeps the original records off all four query points.
        r.copy_from_slice(&record(v, [x + 1, y - 500, z - 512]));
    }
    bytes
}

// Independent scalar reference over interleaved ID/vector records.
fn reference(bytes: &[u8]) -> Keys {
    let mut best = [u64::MAX; QUERIES];
    for r in bytes.as_chunks::<RECORD>().0 {
        let fields = r.as_chunks::<4>().0;
        let id = u32::from_le_bytes(fields[0]);
        let [x, y, z] = [fields[1], fields[2], fields[3]].map(i32::from_le_bytes);
        for (q, key) in best.iter_mut().enumerate() {
            let [a, b, c] = query(q);
            let d = (x - a).pow(2) + (y - b).pow(2) + (z - c).pow(2);
            *key = (*key).min(((d as u64) << 32) | u64::from(id));
        }
    }
    best
}

fn edits(page: usize, count: usize, random: bool) -> Vec<Edit> {
    let mut pages: Vec<_> = (0..PAGES).collect();
    if random {
        let mut state = 0x5eed1234u32;
        for i in (1..PAGES).rev() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            pages.swap(i, state as usize % (i + 1));
        }
    }
    pages
        .into_iter()
        .take(count)
        .enumerate()
        .map(|(i, index)| {
            (
                index * page,
                record(0x80000000 | index as u32, query(i % QUERIES)),
            )
        })
        .collect()
}

fn elapsed(start: Instant) -> u128 {
    start.elapsed().as_nanos()
}

struct Case<'a> {
    page: usize,
    order: &'static str,
    base: &'a [u8],
    changes: &'a [Edit],
    original: Keys,
    updated: Keys,
}

impl Case<'_> {
    fn measure(
        &self,
        kernels: &mut Kernels,
        strategy: &str,
        samples: usize,
        warmup: usize,
    ) -> Result<()> {
        let full = strategy.starts_with("full");
        let fields = strategy.ends_with("fields");
        let diagnostics = Diagnostics::new();
        let gpu = Cuda::new_with_diagnostics(0, &diagnostics)?;
        let len = self.base.len();
        let allocation_bytes = if full { len } else { self.page };
        let buffer = gpu.upload(self.base, allocation_bytes)?;
        let old = buffer.snapshot();
        let old_view = old.map_cuda()?;
        let changed_pages = self.changes.len();
        let expected_copy = if full { len } else { self.page * changed_pages };
        let expected_pages = len / allocation_bytes;
        for iteration in 0..(warmup + samples) {
            let branch = old.fork();
            let before = diagnostics.stats();
            assert_eq!(before.live_bytes, len);
            let waits = kernels.waits;
            let wait_ns = kernels.wait_ns;
            let start = Instant::now();
            let mut transaction = branch.begin();
            for (offset, bytes) in self.changes {
                if fields {
                    for (field, data) in bytes.as_chunks::<4>().0.iter().enumerate() {
                        transaction.write(offset + 4 * field, data)?;
                    }
                } else {
                    transaction.write(*offset, bytes)?;
                }
            }
            let write_ns = elapsed(start);
            let publish = Instant::now();
            let next = transaction.commit()?;
            let publish_ns = elapsed(publish);
            let update_ns = elapsed(start);
            let first_map = Instant::now();
            let view = next.map_cuda()?;
            let map_ns = elapsed(first_map);
            let query = Instant::now();
            let [fresh] = kernels.search::<1>(&view, false)?;
            let first_query_ns = elapsed(query);
            let total_ns = elapsed(start);
            let query = Instant::now();
            let [reused] = kernels.search::<1>(&view, false)?;
            let reuse_query_ns = elapsed(query);
            let query = Instant::now();
            let [pinned] = kernels.search::<1>(&old_view, false)?;
            let old_query_ns = elapsed(query);
            let after = diagnostics.stats();
            let waits = after.waits - before.waits + kernels.waits - waits;
            let wait_ns = after.wait_ns - before.wait_ns + kernels.wait_ns - wait_ns;
            let d2d = after.d2d_bytes - before.d2d_bytes;
            let h2d = after.h2d_bytes - before.h2d_bytes;
            let refs = after.table_refs_copied - before.table_refs_copied;
            assert_eq!(d2d, expected_copy as u64);
            assert_eq!(h2d, (changed_pages * RECORD) as u64);
            assert_eq!(after.peak_bytes, len + expected_copy);
            assert_eq!(refs, expected_pages as u64);
            assert_eq!(
                (fresh, reused, pinned),
                (self.updated, self.updated, self.original)
            );
            // Same number of launches, outputs and readbacks. Only the number
            // of callbacks, stream creations and waits differs. Alternate order.
            let mut stream_ns = [0; 2];
            for reuse in [iteration % 2 == 0, iteration % 2 != 0] {
                let start = Instant::now();
                let results = kernels.search::<REPEATS>(&view, reuse)?;
                stream_ns[usize::from(reuse)] = elapsed(start);
                assert_eq!(results, [self.updated; REPEATS]);
            }
            drop((view, next, branch));
            assert_eq!(diagnostics.stats().live_bytes, len);
            let phase = if iteration < warmup {
                "warmup"
            } else {
                "sample"
            };
            println!(
                "SAMPLE\tstrategy={strategy}\tpage_bytes={page_bytes}\tpages={PAGES}\
                 \tpercent={percent}\torder={order}\tphase={phase}\titeration={iteration}\
                 \twrite_ns={write_ns}\tpublish_ns={publish_ns}\tupdate_ns={update_ns}\
                 \tmap_ns={map_ns}\tfirst_query_ns={first_query_ns}\treuse_query_ns={reuse_query_ns}\
                 \told_query_ns={old_query_ns}\ttotal_ns={total_ns}\tpeak_bytes={peak_bytes}\
                 \tpeak_mapped_bytes={peak_mapped_bytes}\td2d_bytes={d2d}\th2d_bytes={h2d}\
                 \tquery_readback_bytes={readback_bytes}\twaits={waits}\twait_ns={wait_ns}\
                 \ttable_refs={refs}\tstream_launches={REPEATS}\tstream_fresh_ns={fresh_ns}\
                 \tstream_grouped_ns={grouped_ns}",
                page_bytes = self.page,
                percent = changed_pages * 100 / PAGES,
                order = self.order,
                peak_bytes = after.peak_bytes,
                peak_mapped_bytes = after.peak_mapped_bytes,
                readback_bytes = 3 * QUERIES * 8,
                fresh_ns = stream_ns[0],
                grouped_ns = stream_ns[1],
            );
        }
        drop((old_view, old, buffer, gpu));
        let end = diagnostics.stats();
        assert_eq!(
            (
                end.live_allocations,
                end.mappings,
                end.reservations,
                end.cleanup_errors
            ),
            (0, 0, 0, 0)
        );
        Ok(())
    }
}

pub(crate) fn run(gpu: &Cuda, samples: usize, warmup: usize) -> Result<()> {
    let mut k = Kernels::open()?;
    let mut sizes = 0;
    for multiple in [1, 2, 4] {
        let page = gpu
            .granularity()
            .checked_mul(multiple)
            .ok_or(Error::Layout)?;
        let len = page.checked_mul(PAGES).ok_or(Error::Layout)?;
        let (free, _) = gpu.memory_info()?;
        // Reserve headroom for the driver and cap the two host reference copies.
        if page % RECORD != 0 || len > 1024 * 1024 * 1024 || len > free / 5 * 2 {
            println!("OMITTED\tpage_bytes={page}\tfree={free}\treason=alignment_or_capacity");
            continue;
        }
        let base = fixture(len);
        let original = reference(&base);
        for (case_no, percent) in [1, 10, 50, 100].into_iter().enumerate() {
            for random in [false, true] {
                let order = if random { "random" } else { "sequential" };
                let changes = edits(page, percent, random);
                let mut expected = base.clone();
                for (offset, data) in &changes {
                    expected[*offset..*offset + RECORD].copy_from_slice(data);
                }
                let updated = reference(&expected);
                assert_ne!(original, updated);
                drop(expected);
                let case = Case {
                    page,
                    order,
                    base: &base,
                    changes: &changes,
                    original,
                    updated,
                };
                let mut strategies = ["paged", "full", "paged_fields", "full_fields"];
                if (case_no + usize::from(random)) % 2 == 1 {
                    strategies.reverse();
                }
                for strategy in strategies {
                    case.measure(&mut k, strategy, samples, warmup)?;
                }
            }
        }
        sizes += 1;
    }
    if sizes < 2 {
        return Err("fewer than two comparison sizes fit both strategies".into());
    }
    k.close()?;
    Ok(())
}

/// Keep the old view pinned until the promoted candidate passes the reference query.
pub(crate) fn experiment(gpu: &Cuda, d: &Diagnostics) -> Result<()> {
    use std::sync::mpsc;
    let page = gpu.granularity();
    let data = fixture(8 * page);
    let expected = reference(&data);
    let root = gpu.upload(&data, page)?;
    let base = root.snapshot();
    let old = base.map_cuda()?;
    let (enqueued, wait) = mpsc::channel();
    let (done, resume) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut k = Kernels::open()?;
        let keys = k.pending_query(&old, || {
            enqueued.send(()).map_err(|_| Error::Aborted)?;
            resume.recv().map_err(|_| Error::Aborted)
        })?;
        k.close()?;
        Ok::<_, Error>(keys)
    });
    let outcome = (|| -> Result<_> {
        wait.recv()?;
        let mut k = Kernels::open()?;
        let mut candidates = Vec::new();
        for index in 0..8 {
            let b = base.fork();
            let mut xyz = query(0);
            xyz[0] += index as i32 - 5;
            let payload = record(0x80000000 | index as u32, xyz);
            let mut t = b.begin();
            t.write(index * page, &payload)?;
            let candidate = t.commit()?;
            let [keys] = k.search::<1>(&candidate.map_cuda()?, false)?;
            let mut oracle = data.clone();
            oracle[index * page..index * page + 16].copy_from_slice(&payload);
            assert_eq!(keys, reference(&oracle));
            candidates.push((keys, candidate));
        }
        assert_eq!(d.stats().live_allocations, 16);
        let (keys, winner) = candidates
            .iter()
            .min_by_key(|(keys, _)| keys[0])
            .ok_or(Error::Aborted)?;
        assert_eq!(keys[0], 0x80000005);
        let selected = root.promote(winner)?;
        let [actual] = k.search::<1>(&selected.map_cuda()?, false)?;
        assert_eq!(actual, *keys);
        assert!(matches!(
            root.promote(&candidates[1].1),
            Err(Error::Conflict { .. })
        ));
        k.close()?;
        Ok(actual)
    })();
    drop(base);
    let _ = done.send(());
    let old_keys = reader.join().map_err(|_| "query thread panicked")??;
    let new_keys = outcome?;
    assert_eq!(old_keys, expected);
    assert_ne!(old_keys, new_keys);
    assert_eq!(d.stats().live_allocations, 8);
    drop(root);
    assert_eq!(d.stats().live_bytes, 0);
    println!("EXPERIMENT\tbranches=8\twinner=5\told_keys={old_keys:?}\tnew_keys={new_keys:?}\tpages=8,16,8,0");
    Ok(())
}
