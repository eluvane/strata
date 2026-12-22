//! Run with cargo run --release --example cuda --features cuda
use vram_mvcc::cuda::Cuda;
use vram_mvcc::Result;

fn main() -> Result<()> {
    let gpu = Cuda::new(0)?;
    let page = gpu.granularity();
    let buffer = gpu.zeroed(4 * page, page)?;
    let before = buffer.snapshot();
    let old_view = before.map_cuda()?;
    let mut tx = buffer.begin();
    tx.write(page + 32, b"hello")?;
    let after = tx.commit()?;
    let restored = buffer.restore(&before)?;
    assert_eq!(restored.version(), 2);
    assert_eq!(restored.shared_pages(&before), 4);
    let new_view = after.map_cuda()?;
    let mut old = [1; 5];
    let mut new = [0; 5];
    old_view.read(page + 32, &mut old)?;
    new_view.read(page + 32, &mut new)?;
    assert_eq!(old, [0; 5]);
    assert_eq!(&new, b"hello");
    assert_eq!(before.shared_pages(&after), 3);
    println!(
        "Verified generations {} and {}. Page size {page} bytes.",
        before.version(),
        after.version()
    );
    println!("Restored generation 0 as generation 2 using its existing page table.");
    println!("4 original pages + 1 private page, 3 pages shared. Counts exclude mapping overhead.");
    Ok(())
}
