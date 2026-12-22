//! A separate path-dependent application. The same query runs on host
//! snapshots and on data copied from a pinned, contiguous CUDA view.
use std::sync::mpsc;
use vram_mvcc::{Buffer, Diagnostics, Error, Result, Snapshot};

const N: usize = 12;
type Hit = (u32, u32); // squared distance to (0,0,0), then record ID

fn record(id: u32, x: u32) -> [u8; 16] {
    let mut bytes = [0; 16];
    for (field, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip([id, x, 1, 2]) {
        field.copy_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn initial(page: usize) -> Vec<u8> {
    let mut bytes = vec![0; N * page];
    for (i, p) in (0u32..).zip(bytes.chunks_exact_mut(page)) {
        p[..16].copy_from_slice(&record(i, 20 + i));
    }
    bytes
}

enum Reader {
    Host(Snapshot),
    #[cfg(feature = "cuda")]
    Cuda(vram_mvcc::cuda::View),
}

impl Reader {
    fn pin(s: &Snapshot, cuda: bool) -> Result<Self> {
        if cuda {
            #[cfg(feature = "cuda")]
            return Ok(Self::Cuda(s.map_cuda()?));
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Unsupported("enable the cuda feature"));
        }
        Ok(Self::Host(s.clone()))
    }
    fn hit(&self, pos: usize) -> Result<Hit> {
        let mut bytes = [0; 16];
        match self {
            Self::Host(s) => s.read(pos, &mut bytes)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(v) => v.read(pos, &mut bytes)?,
        }
        let [id, x, y, z] =
            std::array::from_fn(|i| u32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
        Ok((x * x + y * y + z * z, id))
    }
    fn query(&self, page: usize) -> Result<Hit> {
        (0..N).try_fold((u32::MAX, u32::MAX), |best, i| {
            Ok(best.min(self.hit(i * page)?))
        })
    }
}

fn open(d: &Diagnostics, cuda: bool) -> Result<Buffer> {
    if cuda {
        #[cfg(feature = "cuda")]
        {
            let device = vram_mvcc::cuda::Cuda::new_with_diagnostics(0, d)?;
            let p = device.granularity();
            return device.upload(&initial(p), p);
        }
        #[cfg(not(feature = "cuda"))]
        return Err(Error::Unsupported("run with --features cuda -- --cuda"));
    }
    Buffer::host_with_diagnostics(&initial(32), 32, d)
}

fn query_during_promotion(
    old: Reader,
    page_bytes: usize,
    promote: impl FnOnce() -> Result<Hit>,
) -> Result<(Hit, Hit)> {
    // The old query reads its first record now, and the rest after publication.
    let (started, wait) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let outstanding = std::thread::spawn(move || -> Result<Hit> {
        let first = old.hit(0)?;
        started.send(()).map_err(|_| Error::Aborted)?;
        resume.recv().map_err(|_| Error::Aborted)?;
        (1..N).try_fold(first, |best, i| Ok(best.min(old.hit(i * page_bytes)?)))
    });
    if wait.recv().is_err() {
        outstanding.join().map_err(|_| Error::Aborted)??;
        return Err(Error::Aborted);
    }
    let promoted = promote();
    let _ = release.send(());
    let finished = outstanding.join().map_err(|_| Error::Aborted)?;
    let winner = promoted?;
    Ok((finished?, winner))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let cuda = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(mode), None) if mode == "--cuda" => true,
        _ => return Err(Error::Unsupported("expected --cuda or no argument")),
    };
    let d = Diagnostics::new();
    let root = open(&d, cuda)?;
    let base = root.snapshot();
    let page = base.page_size();
    let old = Reader::pin(&base, cuda)?;
    let expected = old.query(page)?;
    assert_eq!(expected, (405, 0));
    let (observed, winner) = query_during_promotion(old, page, || {
        let mut choices = Vec::new();
        for index in 1..=8u32 {
            let branch = base.fork();
            let mut tx = branch.begin();
            tx.write(
                index as usize * page,
                &record(1000 + index, index.abs_diff(5)),
            )?;
            let candidate = tx.commit()?;
            let hit = Reader::pin(&candidate, cuda)?.query(page)?;
            choices.push((hit, candidate));
        }
        assert_eq!(d.stats().live_allocations, N + 8);
        let (winner, chosen) = choices
            .iter()
            .min_by_key(|(hit, _)| *hit)
            .ok_or(Error::Aborted)?;
        assert_eq!(*winner, (5, 1005));
        let promoted = root.promote(chosen)?;
        let diff = promoted.diff_pages(&base)?;
        assert_eq!(diff.as_slice(), std::slice::from_ref(&(5..6)));
        assert!(matches!(
            root.promote(&choices[0].1),
            Err(Error::Conflict { .. })
        ));
        assert_eq!(Reader::pin(&promoted, cuda)?.query(page)?, *winner);
        Ok(*winner)
    })?;
    assert_eq!(observed, expected);
    drop(base);
    assert_eq!(d.stats().live_allocations, N);
    drop(root);
    assert_eq!((d.stats().live_bytes, d.stats().cleanup_errors), (0, 0));
    println!("Eight branches, {N} + 8 pages. Pinned query {expected:?}, promoted query {winner:?}. All pages released.");
    Ok(())
}

#[test]
fn first_read_failure_prevents_promotion_and_keeps_its_cause() -> Result<()> {
    let old = Reader::Host(Buffer::host(&[0], 1)?.snapshot());
    let mut attempted = false;
    let result = query_during_promotion(old, 1, || {
        attempted = true;
        Ok((0, 0))
    });
    assert!(!attempted);
    assert_eq!(
        result,
        Err(Error::Bounds {
            offset: 0,
            count: 16,
            len: 1
        })
    );
    Ok(())
}
