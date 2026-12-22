//! Trusted multi-process demo. Do not expose the internal reader modes
//! to untrusted input. The owner pins both snapshots until all readers exit.
#![deny(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/transport.rs"]
mod transport;

use std::io::{self, Read, Write};
use transport::Peer;
use vram_mvcc::cuda::{Cuda, Descriptor, HEADER_BYTES};
use vram_mvcc::{Diagnostics, Snapshot};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn fixture(page: usize, version: u64) -> Vec<u8> {
    let mut data = vec![0; 2 * page + 37];
    for (i, chunk) in data.chunks_mut(page).enumerate() {
        chunk.fill(1 + i as u8);
        if version == 1 {
            chunk[3..7].copy_from_slice(b"edit");
        }
    }
    data
}

fn transfer(peer: &mut Peer, snap: &Snapshot, truncate: bool) -> Result<()> {
    let export = snap.export_cuda()?;
    peer.write(&export.descriptor().to_bytes())?;
    let count = snap.page_count() - usize::from(truncate);
    for (tag, handle) in export.into_pages().take(count) {
        peer.page(tag, handle)?;
    }
    if !truncate {
        peer.write(b"E")?;
        peer.ready()?;
    }
    Ok(())
}

fn read_frame(
    gpu: &Cuda,
    input: &mut transport::Input,
    expected: u64,
    owner: u32,
    truncated: bool,
) -> Result<Option<Snapshot>> {
    let mut header = [0; HEADER_BYTES];
    input.read_exact(&mut header)?;
    let meta = Descriptor::from_bytes(&header)?;
    if meta.source.generation != expected
        || meta.source.process != owner
        || meta.page_count != 3
        || meta.byte_len != 2 * gpu.granularity() + 37
        || meta.page_size != gpu.granularity()
    {
        return Err("unexpected generation, owner or dimensions".into());
    }
    let mut receiver = gpu.receive(meta)?;
    for index in 0..meta.page_count {
        match transport::receive(input) {
            Ok((tag, h)) => receiver.push(&tag, h)?,
            Err(e)
                if truncated
                    && index + 1 == meta.page_count
                    && e.kind() == io::ErrorKind::UnexpectedEof =>
            {
                assert!(receiver.finish().is_err());
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
    }
    let mut end = [0; 1];
    input.read_exact(&mut end)?;
    if end != *b"E" || truncated {
        return Err("invalid transfer boundary".into());
    }
    let export = receiver.finish()?;
    // SAFETY: this dedicated reader receives only our trusted owner's
    // immutable pages over its inherited private connection. The owner keeps
    // the source snapshot and allocation context alive until this child exits.
    let snap = unsafe { gpu.import(export)? };
    assert_eq!(snap.imported_from(), Some(meta.source));
    Ok(Some(snap))
}

fn reader(expected: u64, owner: u32, truncated: bool) -> Result<()> {
    let d = Diagnostics::new();
    let gpu = Cuda::shareable_with_diagnostics(0, &d)?;
    let mut input = transport::input()?;
    if let Some(snap) = read_frame(&gpu, &mut input, expected, owner, truncated)? {
        let view = snap.map_cuda()?;
        let mut observed = vec![0; snap.byte_len()];
        let p = snap.page_size();
        // Begin a query and signal that the first page was read. The parent
        // controls when it may finish reading the remaining two pages.
        view.read(0, &mut observed[..p])?;
        io::stdout().write_all(b"R")?;
        io::stdout().flush()?;
        let mut go = [0; 1];
        input.read_exact(&mut go)?;
        if go != *b"F" {
            return Err("unexpected reader command".into());
        }
        view.read(p, &mut observed[p..])?;
        assert_eq!(snap.version(), expected);
        if observed != fixture(p, expected) {
            return Err("mixed or corrupted generation".into());
        }
    }
    drop(gpu);
    let s = d.stats();
    assert_eq!(
        (s.mappings, s.reservations, s.live_imports, s.cleanup_errors),
        (0, 0, 0, 0)
    );
    Ok(())
}

fn finish(mut peer: Peer) -> Result<()> {
    peer.write(b"F")?;
    peer.wait()?;
    Ok(())
}

// A separate OS-only check works on Windows builders without a GPU. Each
// child receives three read-only file handles over the actual transport.
// No file is treated as CUDA memory. It also checks independent restart.
fn transport_test() -> Result<()> {
    fn send_files() -> Result<Peer> {
        let mut peer = Peer::start("--transport-reader", 0)?;
        for index in 0..3 {
            let file = std::fs::File::open(std::env::current_exe()?)?;
            peer.page([index; vram_mvcc::cuda::TAG_BYTES], file.into())?;
        }
        peer.ready()?;
        Ok(peer)
    }
    let survivor = send_files()?;
    finish(send_files()?)?;
    let restarted = send_files()?;
    finish(survivor)?;
    finish(restarted)?;
    println!("OS transport verified with three file handles and two readers (no CUDA).");
    Ok(())
}

fn transport_reader() -> Result<()> {
    let mut input = transport::input()?;
    let mut files = Vec::new();
    for index in 0..3 {
        let (tag, handle) = transport::receive(&mut input)?;
        if tag != [index; vram_mvcc::cuda::TAG_BYTES] {
            return Err("unexpected file order".into());
        }
        files.push(std::fs::File::from(handle));
    }
    io::stdout().write_all(b"R")?;
    io::stdout().flush()?;
    let mut go = [0; 1];
    input.read_exact(&mut go)?;
    if go != *b"F" {
        return Err("unexpected transport command".into());
    }
    let mut expected = [0; 64];
    std::fs::File::open(std::env::current_exe()?)?.read_exact(&mut expected)?;
    for mut file in files {
        let mut actual = [0; 64];
        file.read_exact(&mut actual)?;
        assert_eq!(expected, actual);
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    if let Some(mode) = args.next() {
        let mode = mode.to_str().ok_or("invalid option")?;
        match mode {
            "--transport-test" if args.next().is_none() => return transport_test(),
            "--reader" | "--truncated" | "--transport-reader" => {
                let generation = args.next().ok_or("missing generation")?;
                let owner = args.next().ok_or("missing owner")?;
                let generation = generation.to_str().ok_or("invalid generation")?.parse()?;
                let owner = owner.to_str().ok_or("invalid owner")?.parse()?;
                if args.next().is_some() {
                    return Err("unexpected reader argument".into());
                }
                if mode == "--transport-reader" {
                    return transport_reader();
                }
                return reader(generation, owner, mode == "--truncated");
            }
            _ => return Err("unexpected option".into()),
        }
    }
    let gpu = Cuda::shareable(0)?;
    let p = gpu.granularity();
    let b = gpu.upload(&fixture(p, 0), p)?;
    let original = b.snapshot();

    let mut partial = Peer::start("--truncated", 0)?;
    transfer(&mut partial, &original, true)?;
    partial.wait()?;
    println!("Interrupted transfer rejected after two of three pages.");

    let mut survivor = Peer::start("--reader", 0)?;
    transfer(&mut survivor, &original, false)?;
    let mut restart = Peer::start("--reader", 0)?;
    transfer(&mut restart, &original, false)?;
    let mut t = b.begin();
    t.write(3, b"edit")?;
    finish(restart)?;
    // The replacement is already running and waiting for a frame when we commit.
    let mut replacement = Peer::start("--reader", 1)?;
    for i in 1..3 {
        t.write(i * p + 3, b"edit")?;
    }
    let current = t.commit()?;
    transfer(&mut replacement, &current, false)?;
    finish(survivor)?;
    finish(replacement)?;
    println!("Surviving query finished v0. Restarted reader verified v1. Owner stayed alive.");
    drop((original, current));
    Ok(())
}
