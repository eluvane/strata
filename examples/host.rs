use vram_mvcc::{Buffer, Result};

fn main() -> Result<()> {
    let index = Buffer::host(b"AAAABBBBCCCCDDDD", 4)?;
    let before = index.snapshot();
    let mut tx = index.begin();
    tx.write(4, b"test")?;
    let after = tx.commit()?;
    for snapshot in [&before, &after] {
        let mut bytes = [0; 16];
        snapshot.read(0, &mut bytes)?;
        println!(
            "v{}  {}",
            snapshot.version(),
            String::from_utf8_lossy(&bytes)
        );
    }
    println!(
        "{} of {} pages shared",
        before.shared_pages(&after),
        before.page_count()
    );
    Ok(())
}
