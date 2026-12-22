//! Explicit, machine-readable driver probe, two-generation demo and benchmark.
//! Use tools/run.py for attribution, independent telemetry and saved results.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[path = "support/bench.rs"]
mod bench;
#[path = "support/kernels.rs"]
mod kernels;

use kernels::Kernels;
use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;
use vram_mvcc::cuda::Cuda;
use vram_mvcc::{Diagnostics, Error};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str =
    "usage: lab probe | experiment | demo [pages [page_bytes]] | bench [samples [warmup]]";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Command {
    Probe,
    Experiment,
    Demo { pages: usize, page_bytes: usize },
    Bench { samples: usize, warmup: usize },
}

impl Command {
    fn parse(args: impl Iterator<Item = OsString>) -> Result<Self> {
        let mut args = args.map(|a| a.into_string().map_err(|_| USAGE));
        let mode = args.next().transpose()?;
        let mut number = |default: usize| -> Result<usize> {
            match args.next().transpose()? {
                Some(value) => Ok(value.parse()?),
                None => Ok(default),
            }
        };
        let command = match mode.as_deref() {
            None | Some("probe") => Self::Probe,
            Some("experiment") => Self::Experiment,
            Some("demo") => {
                let pages = number(96)?;
                let page_bytes = number(64 << 20)?;
                if !(2..=65535).contains(&pages)
                    || !page_bytes.is_multiple_of(4)
                    || page_bytes.checked_mul(pages + 1).is_none()
                {
                    return Err(Error::Layout.into());
                }
                Self::Demo { pages, page_bytes }
            }
            Some("bench") => {
                let samples = number(20)?;
                let warmup = number(3)?;
                if samples == 0 || warmup == 0 {
                    return Err("both warmup and measurement counts must be positive".into());
                }
                samples
                    .checked_add(warmup)
                    .ok_or("iteration count overflow")?;
                Self::Bench { samples, warmup }
            }
            _ => return Err(USAGE.into()),
        };
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        Ok(command)
    }

    fn can_skip(self, error: &Error) -> bool {
        match error {
            Error::DriverUnavailable(_)
            | Error::Unsupported(_)
            | Error::Driver {
                call: "cuInit",
                code: 100,
            }
            | Error::Driver {
                call: "cuDeviceGet",
                code: 101,
            } => true,
            Error::Alignment { .. }
            | Error::Driver {
                call:
                    "cuDevicePrimaryCtxRetain"
                    | "cuModuleLoadData"
                    | "cuMemAlloc_v2"
                    | "cuMemCreate"
                    | "cuMemAddressReserve"
                    | "cuMemMap"
                    | "cuMemSetAccess",
                code: 2,
            } => matches!(self, Self::Demo { .. }),
            _ => false,
        }
    }
}

fn acknowledge(input: impl BufRead) -> Result<()> {
    let mut line = Vec::new();
    input.take(6).read_until(b'\n', &mut line)?;
    if line != b"next\n" && line != b"next\r\n" {
        return Err("missing measurement acknowledgment".into());
    }
    Ok(())
}

fn point(name: &str, gpu: Option<&Cuda>, d: &Diagnostics) -> Result<()> {
    let (free, total) = match gpu {
        Some(gpu) => gpu.memory_info()?,
        None => (0, 0),
    };
    let stats = d.stats();
    println!(
        "POINT\t{name}\tlive_pages={live_pages}\tdata_bytes={data_bytes}\
         \tpeak_data_bytes={peak_data_bytes}\tviews={views}\tsnapshots={snapshots}\
         \tmappings={mappings}\tmapped_bytes={mapped_bytes}\treserved_bytes={reserved_bytes}\
         \tcuda_free={free}\tcuda_total={total}\td2d_bytes={d2d_bytes}\tcleanup_errors={cleanup_errors}",
        live_pages = stats.live_allocations,
        data_bytes = stats.live_bytes,
        peak_data_bytes = stats.peak_bytes,
        views = stats.views,
        snapshots = stats.snapshots,
        mappings = stats.mappings,
        mapped_bytes = stats.mapped_bytes,
        reserved_bytes = stats.reserved_bytes,
        d2d_bytes = stats.d2d_bytes,
        cleanup_errors = stats.cleanup_errors,
    );
    // Keep resources pinned until the independent observer has sampled them.
    if std::env::var_os("MVCC_CHECKPOINT_ACK").is_some() {
        io::stdout().flush()?;
        acknowledge(io::stdin().lock())?;
    }
    Ok(())
}

fn fill(page: usize, bytes: &mut [u8], invert: bool) {
    for (i, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = ((page as u32 + 1).wrapping_mul(0x9e3779b1)) ^ (i as u32).wrapping_mul(0x85ebca77);
        word.copy_from_slice(&if invert { !v } else { v }.to_le_bytes());
    }
}

fn demo(gpu: &Cuda, diagnostics: &Diagnostics, pages: usize, page_bytes: usize) -> Result<()> {
    if !page_bytes.is_multiple_of(gpu.granularity()) {
        return Err(Error::Alignment {
            granularity: gpu.granularity(),
        }
        .into());
    }
    let needed = page_bytes.checked_mul(pages + 1).ok_or(Error::Layout)?;
    let (free, _) = gpu.memory_info()?;
    if needed > free {
        return Err(Error::Unsupported("not enough CUDA free memory for N + 1 data pages").into());
    }
    let mut kernels = Kernels::open()?;
    point("jit_and_scratch", Some(gpu), diagnostics)?;
    let buffer = gpu.from_pages(pages * page_bytes, page_bytes, |page, bytes| {
        fill(page, bytes, false);
        Ok(())
    })?;
    let old = buffer.snapshot();
    point("initial_unmapped_view", Some(gpu), diagnostics)?;
    let old_view = old.map_cuda()?;
    assert_eq!(diagnostics.stats().live_allocations, pages);
    point("initial", Some(gpu), diagnostics)?;
    let changed = pages / 2;
    let mut transaction = buffer.begin();
    {
        let mut bytes = vec![0; page_bytes];
        fill(changed, &mut bytes, true);
        transaction.write(changed * page_bytes, &bytes)?;
    }
    let next = transaction.commit()?;
    assert_eq!(old.shared_pages(&next), pages - 1);
    let diff = old.diff_pages(&next)?;
    assert_eq!(
        diff.as_slice(),
        std::slice::from_ref(&(changed..changed + 1))
    );
    assert_eq!(diagnostics.stats().d2d_copies, 0);
    point("committed", Some(gpu), diagnostics)?;
    let new_view = next.map_cuda()?;
    assert_eq!(diagnostics.stats().live_allocations, pages + 1);
    assert_eq!(diagnostics.stats().peak_bytes, needed);
    point("both_pinned", Some(gpu), diagnostics)?;
    let before = kernels.verify(&old_view, pages, changed)?;
    let after = kernels.verify(&new_view, pages, changed)?;
    for page in 0..pages {
        let expected = if page == changed { (2, 1) } else { (0, 0) };
        if (before[page], after[page]) != expected {
            return Err(format!(
                "reference mismatch on page {page}, flags {}/{}",
                before[page], after[page]
            )
            .into());
        }
    }
    println!(
        "VERIFIED\tpages={pages}\tpage_bytes={page_bytes}\tchanged={changed}\
         \tshared={shared}\twords_checked={words_checked}\tlaunches=2",
        shared = pages - 1,
        words_checked = pages * page_bytes / 2,
    );
    drop((old, old_view));
    let s = diagnostics.stats();
    assert_eq!(
        (s.live_allocations, s.views, s.snapshots, s.heads),
        (pages, 1, 1, 1)
    );
    point("new_only", Some(gpu), diagnostics)?;
    drop((new_view, next, buffer));
    kernels.close()?;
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
    point("released", Some(gpu), diagnostics)
}

fn run(command: Command) -> Result<()> {
    let expected = std::env::var_os("MVCC_EXPECT_BACKEND");
    if let Some(value) = &expected {
        if value != "model" && value != "hardware" {
            return Err("MVCC_EXPECT_BACKEND must be model or hardware".into());
        }
    }
    let d = Diagnostics::new();
    if matches!(command, Command::Demo { .. }) {
        point("before_context", None, &d)?;
    }
    let gpu = Cuda::new_with_diagnostics(0, &d)?;
    let info = gpu.device_info()?;
    let backend = if info.model { "model" } else { "hardware" };
    let uuid = info
        .uuid
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let (free, total) = gpu.memory_info()?;
    println!(
        "DEVICE\tbackend={backend}\tname={name}\tuuid={uuid}\tdriver_api={driver_api}\
         \tgranularity={granularity}\tfree={free}\ttotal={total}",
        name = info.name,
        driver_api = info.driver_api,
        granularity = info.granularity,
    );
    if let Some(expected) = expected {
        if expected != backend {
            return Err(format!(
                "backend mismatch ({backend} vs {})",
                expected.to_string_lossy()
            )
            .into());
        }
    }
    match command {
        Command::Probe => (),
        Command::Experiment => bench::experiment(&gpu, &d)?,
        Command::Demo { pages, page_bytes } => {
            point("context", Some(&gpu), &d)?;
            let size = if page_bytes == 0 {
                info.granularity
            } else {
                page_bytes
            };
            demo(&gpu, &d, pages, size)?;
        }
        Command::Bench { samples, warmup } => bench::run(&gpu, samples, warmup)?,
    }
    drop(gpu);
    if d.stats().cleanup_errors != 0 {
        return Err(format!("cleanup errors {:?}", d.take_cleanup_errors()).into());
    }
    Ok(())
}

fn main() -> ExitCode {
    let command = match Command::parse(std::env::args_os().skip(1)) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("FAIL\t{error}");
            return ExitCode::FAILURE;
        }
    };
    match run(command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e)
            if e.downcast_ref::<Error>()
                .is_some_and(|err| command.can_skip(err)) =>
        {
            eprintln!("SKIP\t{e}");
            ExitCode::from(77)
        }
        Err(e) => {
            eprintln!("FAIL\t{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command> {
        Command::parse(args.iter().map(OsString::from))
    }

    #[test]
    fn command_defaults_and_limits() -> Result<()> {
        assert_eq!(parse(&[])?, Command::Probe);
        assert_eq!(
            parse(&["demo"])?,
            Command::Demo {
                pages: 96,
                page_bytes: 64 << 20
            }
        );
        assert_eq!(
            parse(&["bench"])?,
            Command::Bench {
                samples: 20,
                warmup: 3
            }
        );
        for pages in [2, 65535] {
            assert_eq!(
                parse(&["demo", &pages.to_string(), "0"])?,
                Command::Demo {
                    pages,
                    page_bytes: 0
                }
            );
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_commands_before_opening_cuda() {
        let max = usize::MAX.to_string();
        let size = (usize::MAX - 3).to_string();
        for args in [
            &["unknown"][..],
            &["probe", "extra"],
            &["experiment", "extra"],
            &["demo", "1"],
            &["demo", "65536"],
            &["demo", "8", "3"],
            &["demo", "8", &size],
            &["demo", "8", "0", "extra"],
            &["bench", "0"],
            &["bench", "1", "0"],
            &["bench", &max, "1"],
            &["bench", "1", "1", "extra"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn reject_non_unicode_arguments() {
        #[cfg(windows)]
        let invalid = {
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[0xd800])
        };
        #[cfg(target_os = "linux")]
        let invalid = {
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(vec![0xff])
        };
        assert!(Command::parse([OsString::from("demo"), invalid].into_iter()).is_err());
    }

    #[test]
    fn skip_only_unavailable_resources() -> Result<()> {
        let demo = parse(&["demo"])?;
        let oom = Error::Driver {
            call: "cuMemCreate",
            code: 2,
        };
        assert!(demo.can_skip(&oom));
        assert!(!Command::Experiment.can_skip(&oom));
        assert!(!demo.can_skip(&Error::Driver {
            call: "cuMemFree_v2",
            code: 2
        }));
        assert!(Command::Probe.can_skip(&Error::DriverUnavailable("absent".into())));
        assert!(!Command::Probe.can_skip(&Error::Loader("driver library unavailable".into())));
        Ok(())
    }

    #[test]
    fn consume_one_bounded_acknowledgment() -> Result<()> {
        let mut input = &b"next\nnext\r\n"[..];
        acknowledge(&mut input)?;
        acknowledge(&mut input)?;
        assert!(acknowledge(input).is_err());
        assert!(acknowledge(&b"next"[..]).is_err());
        let mut excess = &b"next  \nextra"[..];
        assert!(acknowledge(&mut excess).is_err());
        assert_eq!(excess, b"\nextra");
        Ok(())
    }
}
