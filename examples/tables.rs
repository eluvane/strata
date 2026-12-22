//! Isolate host page-table preparation from GPU work and data allocation.
//! The base stays pinned. Destruction of the previous table is outside time.
use std::time::Instant;
use vram_mvcc::{Buffer, Result};

fn main() -> Result<()> {
    for pages in [1, 100, 1000, 10000, 65536] {
        let b = Buffer::host(&vec![0; pages], 1)?;
        let base = b.snapshot();
        for iteration in 0..55 {
            let branch = base.fork();
            let start = Instant::now();
            let local = branch.snapshot();
            let snapshot_ns = start.elapsed().as_nanos();
            let mut t = branch.begin();
            t.write(0, &[1])?;
            let start = Instant::now();
            let edited = t.commit()?;
            let commit_ns = start.elapsed().as_nanos();
            let start = Instant::now();
            let restored = branch.restore(&local)?;
            let restore_ns = start.elapsed().as_nanos();
            assert_eq!(edited.version(), 1);
            assert_eq!(restored.version(), 2);
            let phase = if iteration < 5 { "warmup" } else { "sample" };
            println!("TABLE\tpages={pages}\titeration={iteration}\tphase={phase}\tsnapshot_ns={snapshot_ns}\tcommit_ns={commit_ns}\trestore_ns={restore_ns}");
        }
    }
    Ok(())
}
