#![cfg(feature = "cuda")]

use libloading::Library;
use vram_mvcc::cuda::Cuda;
use vram_mvcc::{Buffer, Error, Result};

#[test]
fn host_does_not_silently_emulate_cuda() {
    let b = Buffer::host(b"cpu", 3).unwrap();
    assert!(matches!(b.snapshot().map_cuda(), Err(Error::HostBuffer)));
    assert!(matches!(b.snapshot().export_cuda(), Err(Error::HostBuffer)));
}

#[test]
fn transfer_header_round_trip_without_driver() -> Result<()> {
    use vram_mvcc::cuda::{Descriptor, FORMAT_VERSION, HEADER_BYTES};
    let meta = Descriptor {
        format: FORMAT_VERSION,
        device_uuid: *b"mvcc-model-00001",
        source: vram_mvcc::Identity {
            process: 42,
            family: 1 << 40,
            branch: 3,
            generation: 4,
        },
        byte_len: (1 << 33) + 1,
        page_size: 65536,
        page_count: (1 << 17) + 1,
        transfer: u64::MAX,
    };
    let mut bytes = meta.to_bytes();
    assert_eq!(Descriptor::from_bytes(&bytes)?, meta);
    for n in 0..HEADER_BYTES {
        assert!(Descriptor::from_bytes(&bytes[..n]).is_err());
    }
    bytes[72] ^= 1;
    assert!(matches!(
        Descriptor::from_bytes(&bytes),
        Err(Error::Transfer(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn aliases_are_pinned_across_commit() -> Result<()> {
    let device = Cuda::new(0)?;
    let p = device.granularity();
    assert!(matches!(device.zeroed(1, 0), Err(Error::Alignment { .. })));
    let buf = device.zeroed(3 * p + 5, p)?;
    let first = buf.snapshot();
    let old = first.map_cuda()?;
    assert!(matches!(first.export_cuda(), Err(Error::Unsupported(_))));
    let mut tx = buf.begin();
    tx.write(p - 1, b"abcdef")?;
    tx.write(p + 1, b"X")?;
    let after = tx.commit()?;
    assert_eq!(after.shared_pages(&first), 2);
    let next = after.map_cuda()?;
    drop((device, buf, after, first));
    let mut bytes = [255; 8];
    old.read(p - 2, &mut bytes)?;
    assert_eq!(bytes, [0; 8]);
    next.read(p - 2, &mut bytes)?;
    assert_eq!(&bytes, b"\0abXdef\0");
    assert!(matches!(
        next.read(3 * p, &mut bytes),
        Err(Error::Bounds { .. })
    ));
    // SAFETY: this callback only inspects the supplied metadata.
    unsafe {
        next.with_stream(|arg| {
            assert_eq!(arg.len, 3 * p + 5);
            assert_ne!(arg.ptr, 0);
            assert!(!arg.stream.is_null());
            Ok(())
        })
    }
}

#[test]
#[ignore = "requires CUDA VMM and exportable handles"]
fn ipc_roundtrip_keeps_the_old_generation() -> Result<()> {
    let observer = vram_mvcc::Diagnostics::new();
    let device = Cuda::shareable_with_diagnostics(0, &observer)?;
    let p = device.granularity();
    let data = device.upload(&vec![9; p + 5], p)?;
    let first = data.snapshot();
    let mut tx = data.begin();
    tx.write(p, &[1; 5])?;
    let export = first.export_cuda()?;
    let current = tx.commit()?;
    // SAFETY: the unmodified export stays on this GPU. The owner and
    // immutable source snapshot outlive the imported snapshot and view.
    let pinned = unsafe { device.import(export)? };
    assert_eq!(observer.stats().live_allocations, 3);
    assert_eq!(observer.stats().live_imports, 2);
    let mut tmp = [0; 6];
    pinned.map_cuda()?.read(p - 1, &mut tmp)?;
    assert_eq!(tmp, [9; 6]);
    drop(pinned);
    assert_eq!(observer.stats().live_imports, 0);
    drop(first);
    assert_eq!(observer.stats().live_allocations, 2);
    current.read(p - 1, &mut tmp)?;
    assert_eq!(tmp, [9, 1, 1, 1, 1, 1]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn cuda_snapshot_can_move_to_another_thread() -> Result<()> {
    let gpu = Cuda::new(0)?;
    let p = gpu.granularity();
    let data = gpu.zeroed(2 * p, p)?;
    let snap = data.snapshot();
    let job = std::thread::spawn(move || {
        let view = snap.map_cuda()?;
        let mut tmp = [1; 2];
        view.read(p - 1, &mut tmp)?;
        Ok::<_, Error>(tmp)
    });
    let mut tx = data.begin();
    tx.write(p - 1, &[3, 4])?;
    tx.commit()?;
    assert_eq!(job.join().unwrap()?, [0, 0]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn kernel_callback_failure_cannot_publish() -> Result<()> {
    let gpu = Cuda::new(0)?;
    let buf = gpu.upload(b"secret", gpu.granularity())?;
    let mut tx = buf.begin();
    // SAFETY: no device work or resources escape this callback.
    let result = unsafe { tx.with_cuda_page::<()>(0, |_| Err(Error::Aborted)) };
    assert_eq!(result, Err(Error::Aborted));
    assert!(matches!(tx.commit(), Err(Error::Aborted)));
    assert_eq!(buf.snapshot().version(), 0);
    Ok(())
}

fn library() -> Library {
    #[cfg(target_os = "linux")]
    // SAFETY: the test loader selects the NVIDIA driver or the compatible model.
    unsafe {
        Library::new("libcuda.so.1").unwrap()
    }
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
        // SAFETY: load only the NVIDIA driver from System32.
        unsafe {
            WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                .unwrap()
                .into()
        }
    }
}

#[test]
#[ignore = "requires CUDA VMM"]
fn stream_writes_only_the_tail_of_a_private_page() -> Result<()> {
    type Fill = unsafe extern "system" fn(u64, u8, usize, *mut std::ffi::c_void) -> i32;
    let gpu = Cuda::new(0)?;
    let lib = library();
    let p = gpu.granularity();
    let buf = gpu.zeroed(p + 3, p)?;
    let mut tx = buf.begin();
    // SAFETY: use the CUDA Driver API signature for cuMemsetD8Async and
    // submit exactly one operation in the provided page bounds and stream.
    unsafe {
        let fill = lib.get::<Fill>(b"cuMemsetD8Async\0").unwrap();
        tx.with_cuda_page(1, |arg| {
            assert_eq!(arg.len, 3);
            let code = fill(arg.ptr, 123, arg.len, arg.stream);
            if code != 0 {
                return Err(Error::Driver {
                    call: "cuMemsetD8Async",
                    code,
                });
            }
            Ok(())
        })?;
    }
    let mut bytes = [0; 4];
    tx.read(p - 1, &mut bytes)?;
    assert_eq!(bytes, [0, 123, 123, 123]);
    buf.snapshot().read(p - 1, &mut bytes)?;
    assert_eq!(bytes, [0; 4]);
    tx.commit()?.read(p - 1, &mut bytes)?;
    assert_eq!(bytes, [0, 123, 123, 123]);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "Linux driver model only, see tests/model/run.sh"]
fn model_faults_abort_and_free_pages() -> Result<()> {
    let gpu = Cuda::new(0)?;
    assert!(gpu.device_info()?.model);
    let p = gpu.granularity();
    let lib = library();
    // SAFETY: these model-only functions are defined by tests/model/driver.c.
    unsafe {
        let live = lib
            .get::<unsafe extern "C" fn() -> i32>(b"model_live_handles\0")
            .unwrap();
        let allocation = lib
            .get::<unsafe extern "C" fn(i32)>(b"model_fail_alloc\0")
            .unwrap();
        let mapping = lib
            .get::<unsafe extern "C" fn(i32)>(b"model_fail_map\0")
            .unwrap();
        assert_eq!(live(), 0);
        let buf = gpu.zeroed(4 * p, p)?;
        let old = buf.snapshot();
        assert_eq!(live(), 4);
        mapping(2);
        assert!(matches!(
            old.map_cuda(),
            Err(Error::Driver {
                call: "cuMemMap",
                code: 2
            })
        ));
        let mut failed = buf.begin();
        allocation(2);
        assert!(matches!(
            failed.write(p - 1, b"ab"),
            Err(Error::Driver {
                call: "cuMemCreate",
                code: 2
            })
        ));
        assert!(matches!(failed.commit(), Err(Error::Aborted)));
        assert_eq!(live(), 4);
        let mut tx = buf.begin();
        tx.write(p, &vec![12; p])?;
        let new = tx.commit()?;
        assert_eq!(live(), 5);
        let mut b = [9; 2];
        old.read(p - 1, &mut b)?;
        assert_eq!(b, [0, 0]);
        drop(old);
        assert_eq!(live(), 4);
        drop((new, buf));
        assert_eq!(live(), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn accounting_copies_reclamation_and_branches() -> Result<()> {
    let d = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::new_with_diagnostics(0, &d)?;
    let p = gpu.granularity();
    let n = 8;
    let b = gpu.zeroed(n * p, p)?;
    let first = b.snapshot();
    let old = first.map_cuda()?;
    let mut t = b.begin();
    t.write(0, b"1")?;
    t.write(1, b"2")?;
    assert_eq!(d.stats().live_allocations, n + 1);
    assert_eq!(d.stats().d2d_copies, 1);
    assert_eq!(d.stats().d2d_bytes, p as u64);
    assert_eq!(d.stats().transactions, 1);
    let next = t.commit()?;
    let view = next.map_cuda()?;
    let stats = d.stats();
    assert_eq!(
        (stats.views, stats.snapshots, stats.transactions),
        (2, 2, 0)
    );
    assert_eq!(stats.mappings, 3 * n + 1);
    assert_eq!(stats.reservations, n + 3);
    assert_eq!(stats.live_bytes, (n + 1) * p);
    assert_eq!(stats.peak_bytes, stats.live_bytes);
    assert_eq!(stats.mapped_bytes, (3 * n + 1) * p);
    assert_eq!(stats.h2d_bytes, 2);
    drop(first);
    assert_eq!(d.stats().live_allocations, n + 1);
    let mut bytes = [7; 2];
    old.read(0, &mut bytes)?;
    assert_eq!(bytes, [0; 2]);
    drop(old);
    assert_eq!(d.stats().live_allocations, n);
    view.read(0, &mut bytes)?;
    assert_eq!(&bytes, b"12");
    let mut experiments = vec![];
    for i in 0..8 {
        let branch = next.fork();
        let mut t = branch.begin();
        t.write(i * p, &vec![i as u8 + 1; p])?;
        t.commit()?;
        experiments.push(branch);
    }
    assert_eq!(d.stats().d2d_copies, 1);
    assert_eq!(d.stats().live_allocations, n + 8);
    let promoted = b.promote(&experiments[5].snapshot())?;
    promoted.read(5 * p, &mut bytes)?;
    assert_eq!(bytes, [6; 2]);
    let restored = b.restore(&next)?;
    restored.read(0, &mut bytes)?;
    assert_eq!(&bytes, b"12");
    drop((experiments, promoted, next, view));
    assert_eq!(d.stats().live_allocations, n);
    drop((b, restored, gpu));
    let end = d.stats();
    assert_eq!(
        (
            end.live_allocations,
            end.mappings,
            end.reservations,
            end.views,
            end.cleanup_errors
        ),
        (0, 0, 0, 0, 0)
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM and exportable handles"]
fn validate_all_frames_before_import_and_isolate_reimports() -> Result<()> {
    use vram_mvcc::cuda::Descriptor;
    let d = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::shareable_with_diagnostics(0, &d)?;
    let p = gpu.granularity();
    let b = gpu.zeroed(3 * p - 9, p)?;
    let mut t = b.begin();
    t.write(p, b"abc")?;
    let first = t.commit()?;
    let export = first.export_cuda()?;
    let meta = export.descriptor();
    assert_eq!(meta.source, first.identity());
    assert_eq!(Descriptor::from_bytes(&meta.to_bytes())?, meta);
    let mut bad = meta;
    bad.device_uuid[0] ^= 1;
    assert!(gpu.receive(bad).is_err());
    bad = meta;
    bad.page_count += 1;
    assert!(gpu.receive(bad).is_err());
    bad = meta;
    bad.format += 1;
    assert!(gpu.receive(bad).is_err());
    bad = meta;
    bad.byte_len = usize::MAX;
    assert!(gpu.receive(bad).is_err());
    let mut r = gpu.receive(meta)?;
    let (tag, h) = export.into_pages().nth(1).unwrap();
    assert!(r.push(&tag, h).is_err());
    assert!(r.finish().is_err());
    let mut r = gpu.receive(meta)?;
    let (tag, h) = first.export_cuda()?.into_pages().next().unwrap();
    assert!(r.push(&tag, h).is_err());
    for take in 0..3 {
        let e = first.export_cuda()?;
        let mut r = gpu.receive(e.descriptor())?;
        for (tag, h) in e.into_pages().take(take) {
            r.push(&tag, h)?;
        }
        assert!(r.finish().is_err());
    }
    assert_eq!(d.stats().live_imports, 0);
    let e = first.export_cuda()?;
    let mut r = gpu.receive(e.descriptor())?;
    for (tag, h) in e.into_pages() {
        r.push(&tag, h)?;
    }
    // SAFETY: unaltered local export, pinned and immutable for the entire import.
    let imported = unsafe { gpu.import(r.finish()?)? };
    assert_eq!(imported.imported_from(), Some(first.identity()));
    assert_eq!(imported.version(), first.version());
    assert_ne!(imported.identity().family, first.identity().family);
    assert_eq!(d.stats().live_imports, 3);
    assert_eq!(d.stats().imported_bytes, 3 * p);
    assert_eq!(d.stats().live_allocations, 3);
    assert_eq!(d.pages().iter().filter(|x| x.imported).count(), 3);
    assert!(matches!(b.promote(&imported), Err(Error::ForeignSnapshot)));
    assert!(matches!(
        b.promote(&imported.fork().snapshot()),
        Err(Error::ForeignSnapshot)
    ));
    assert!(matches!(b.restore(&imported), Err(Error::ForeignSnapshot)));
    let mut bytes = [0; 3];
    imported.read(p, &mut bytes)?;
    assert_eq!(&bytes, b"abc");
    drop(imported);
    assert_eq!(d.stats().live_imports, 0);
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn preserves_a_different_callers_context_on_success_error_and_unwind() -> Result<()> {
    use std::ffi::c_void;
    type Raw = *mut c_void;
    type Create = unsafe extern "system" fn(*mut Raw, u32, i32) -> i32;
    type Get = unsafe extern "system" fn(*mut Raw) -> i32;
    type Destroy = unsafe extern "system" fn(Raw) -> i32;
    let gpu = Cuda::new(0)?;
    let api = library();
    struct Caller(Raw, Destroy);
    impl Drop for Caller {
        fn drop(&mut self) {
            // SAFETY: we created and own this separate test context.
            unsafe {
                (self.1)(self.0);
            }
        }
    }
    // SAFETY: CUDA API signatures for the versioned entry points. The caller
    // context is separate from the primary one and survives all test objects.
    let (create, get, destroy) = unsafe {
        (
            *api.get::<Create>(b"cuCtxCreate_v2\0").unwrap(),
            *api.get::<Get>(b"cuCtxGetCurrent\0").unwrap(),
            *api.get::<Destroy>(b"cuCtxDestroy_v2\0").unwrap(),
        )
    };
    let current = || {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the driver writes one context handle.
        assert_eq!(unsafe { get(&mut ptr) }, 0);
        ptr
    };
    let before = current();
    let mut ptr = std::ptr::null_mut();
    // SAFETY: live output location and initialized device zero.
    assert_eq!(unsafe { create(&mut ptr, 0, 0) }, 0);
    let caller = Caller(ptr, destroy);
    assert_eq!(current(), ptr);
    let b = gpu.zeroed(gpu.granularity(), gpu.granularity())?;
    assert_eq!(current(), ptr);
    let view = b.snapshot().map_cuda()?;
    assert_eq!(current(), ptr);
    // SAFETY: inspect context, submit no work, and retain no pointer or stream.
    let result = unsafe {
        view.with_stream::<()>(|_| {
            assert_ne!(current(), ptr);
            Err(Error::Aborted)
        })
    };
    assert_eq!(result, Err(Error::Aborted));
    assert_eq!(current(), ptr);
    let mut t = b.begin();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: no work is submitted before this deliberate unwind.
        unsafe { t.with_cuda_page::<()>(0, |_| panic!("test unwind")) }
    }));
    assert!(unwind.is_err());
    assert!(matches!(t.commit(), Err(Error::Aborted)));
    assert_eq!(current(), ptr);
    drop((view, b, gpu));
    assert_eq!(current(), ptr);
    drop(caller);
    assert_eq!(current(), before);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "Linux driver model only, see tests/model/run.sh"]
fn model_faults_thousand_cycles_return_to_baseline() -> Result<()> {
    use std::ffi::{c_char, CString};
    let d = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::shareable_with_diagnostics(0, &d)?;
    assert!(gpu.device_info()?.model);
    let lib = library();
    // SAFETY: symbols have these exact signatures in the test fixture.
    let (inject, counts) = unsafe {
        (
            *lib.get::<unsafe extern "C" fn(*const c_char, i32)>(b"model_fail\0")
                .unwrap(),
            *lib.get::<unsafe extern "C" fn(*mut i32)>(b"model_counts\0")
                .unwrap(),
        )
    };
    let fail = |name: &str, n| {
        let name = CString::new(name).unwrap();
        // SAFETY: the model copies this string before returning.
        unsafe { inject(name.as_ptr(), n) }
    };
    let live = || {
        let mut result = [0; 6];
        // SAFETY: model_counts writes six counters.
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let fds = || std::fs::read_dir("/proc/self/fd").unwrap().count();
    let p = gpu.granularity();
    let root = gpu.zeroed(3 * p, p)?;
    let base = root.snapshot();
    let before = live();
    let initial_fds = fds();
    assert_eq!(before, [1, 3, 3, 3, 0, 0]);
    for cycle in 0..1000 {
        for name in ["create", "reserve", "map", "access", "d2d", "h2d", "sync"] {
            let branch = base.fork();
            let mut t = branch.begin();
            fail(name, if name == "sync" { 4 } else { 2 });
            assert!(
                matches!(t.write(p - 1, b"ab"), Err(Error::Driver { .. })),
                "{name}"
            );
            assert!(matches!(t.commit(), Err(Error::Aborted)));
            assert_eq!(branch.snapshot().version(), 0);
        }
        fail("d2h", 1);
        assert!(base.read(0, &mut [0]).is_err());
        fail("access", 1);
        assert!(base.map_cuda().is_err());
        fail("export", 2);
        assert!(base.export_cuda().is_err());
        for name in ["import", "properties", "access", "map"] {
            let frame = base.export_cuda()?;
            fail(name, 2);
            // SAFETY: same immutable pages, unmodified handles and metadata.
            let imported = unsafe { gpu.import(frame) };
            assert!(matches!(imported, Err(Error::Driver { .. })));
        }
        let frame = base.export_cuda()?;
        let mut r = gpu.receive(frame.descriptor())?;
        for (tag, handle) in frame.into_pages().take(2) {
            r.push(&tag, handle)?;
        }
        assert!(r.finish().is_err());
        for name in ["stream", "sync"] {
            let mut t = root.begin();
            fail(name, if name == "sync" { 2 } else { 1 });
            // SAFETY: the callback does not submit work or access a pointer.
            assert!(unsafe { t.with_cuda_page(0, |_| Ok(())) }.is_err());
            assert!(matches!(t.commit(), Err(Error::Aborted)));
        }
        let mut old = [1; 2];
        root.snapshot().read(p - 1, &mut old)?;
        assert_eq!(old, [0; 2]);
        assert_eq!(root.snapshot().identity(), base.identity());
        assert_eq!(live(), before, "driver resources at cycle {cycle}");
        assert_eq!(fds(), initial_fds, "OS handles at cycle {cycle}");
        let s = d.stats();
        assert_eq!(
            (
                s.live_allocations,
                s.live_imports,
                s.mappings,
                s.reservations,
                s.streams
            ),
            (3, 0, 3, 3, 0)
        );
        assert_eq!(
            (
                s.transactions,
                s.views,
                s.heads,
                s.snapshots,
                s.cleanup_errors
            ),
            (0, 0, 1, 1, 0)
        );
    }
    for (name, call) in [
        ("unmap", "cuMemUnmap"),
        ("release", "cuMemRelease"),
        ("free", "cuMemAddressFree"),
        ("pop", "cuCtxPopCurrent_v2"),
    ] {
        let temp = gpu.zeroed(p, p)?;
        fail(name, 1);
        drop(temp);
        assert_eq!(
            d.take_cleanup_errors(),
            vec![Error::Driver { call, code: 999 }]
        );
        assert_eq!(live(), before);
    }
    let view = base.map_cuda()?;
    fail("destroy", 1);
    // SAFETY: no device work or borrowed resources escape this callback.
    unsafe {
        view.with_stream(|_| Ok(()))?;
    }
    assert_eq!(
        d.take_cleanup_errors(),
        vec![Error::Driver {
            call: "cuStreamDestroy_v2",
            code: 999
        }]
    );
    assert_eq!(d.stats().cleanup_errors, 5);
    drop(view);
    let frame = base.export_cuda()?;
    // A second-page map failure and an independent failure during cleanup
    // must not mask each other or strand the earlier imported page.
    fail("unmap", 1);
    // SAFETY: model_fail_map independently fails a numbered map. The frame
    // still comes from a pinned, immutable export on this exact device.
    unsafe {
        let map = lib
            .get::<unsafe extern "C" fn(i32)>(b"model_fail_map\0")
            .unwrap();
        map(2);
        assert!(matches!(
            gpu.import(frame),
            Err(Error::Driver {
                call: "cuMemMap",
                code: 2
            })
        ));
    }
    assert_eq!(
        d.take_cleanup_errors(),
        vec![Error::Driver {
            call: "cuMemUnmap",
            code: 999
        }]
    );
    assert_eq!(live(), before);
    assert_eq!(fds(), initial_fds);
    assert_eq!(d.stats().live_imports, 0);
    assert_eq!(d.stats().cleanup_errors, 6);
    println!("FAULTS\tcycles=1000\trecoverable_per_cycle=16\tcleanup_errors=6\tfd_delta=0\tresource_delta=0");
    drop((base, root, gpu));
    assert_eq!(live(), [0; 6]);
    assert_eq!(d.stats().live_bytes, 0);
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM"]
fn overwrite_of_a_short_final_page_skips_the_copy() -> Result<()> {
    let d = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::new_with_diagnostics(0, &d)?;
    let p = gpu.granularity();
    let failed = gpu.from_pages(p * 3, p, |i, _| {
        if i == 2 {
            return Err(Error::Aborted);
        }
        Ok(())
    });
    assert!(matches!(failed, Err(Error::Aborted)));
    assert_eq!(d.stats().live_allocations, 0);
    let b = gpu.from_pages(p + 7, p, |i, bytes| {
        assert_eq!(bytes.len(), if i == 0 { p } else { 7 });
        assert!(bytes.iter().all(|b| *b == 0));
        bytes.fill(9);
        Ok(())
    })?;
    let old = b.snapshot();
    let mut t = b.begin();
    t.write(p, b"rewrite")?;
    let next = t.commit()?;
    assert_eq!(d.stats().d2d_bytes, 0);
    let mut bytes = [0; 7];
    old.read(p, &mut bytes)?;
    assert_eq!(bytes, [9; 7]);
    next.read(p, &mut bytes)?;
    assert_eq!(&bytes, b"rewrite");
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "Linux driver model only, see tests/model/run.sh"]
fn model_faults_short_tail_is_cleared_even_on_replacement() -> Result<()> {
    use std::os::unix::fs::FileExt;
    let d = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::shareable_with_diagnostics(0, &d)?;
    assert!(gpu.device_info()?.model);
    let p = gpu.granularity();
    let b = gpu.upload(b"abc", p)?;
    let mut t = b.begin();
    t.write(0, b"xyz")?;
    let new = t.commit()?;
    let (_, handle) = new.export_cuda()?.into_pages().next().unwrap();
    // Model handles are memfds. Real CUDA handles must never be treated as files.
    let mut bytes = vec![0xff; p];
    std::fs::File::from(handle)
        .read_exact_at(&mut bytes, 0)
        .unwrap();
    assert_eq!(&bytes[..3], b"xyz");
    assert!(bytes[3..].iter().all(|byte| *byte == 0));
    let api = library();
    // SAFETY: this test is restricted to the named fixture, which copies the C string.
    let inject = unsafe {
        api.get::<unsafe extern "C" fn(*const std::ffi::c_char, i32)>(b"model_fail\0")
            .unwrap()
    };
    // SAFETY: the model copies the static, NUL-terminated name.
    unsafe {
        inject(c"fill".as_ptr(), 1);
    }
    let mut t = b.begin();
    assert!(matches!(
        t.write(0, b"123"),
        Err(Error::Driver {
            call: "cuMemsetD8_v2",
            ..
        })
    ));
    assert!(matches!(t.commit(), Err(Error::Aborted)));
    assert_eq!(b.snapshot().identity(), new.identity());
    assert_eq!(d.stats().live_allocations, 1);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "Linux driver model only, see tests/model/run.sh"]
fn model_faults_preserve_callback_error_when_stream_cleanup_fails() -> Result<()> {
    let observer = vram_mvcc::Diagnostics::new();
    let gpu = Cuda::new_with_diagnostics(0, &observer)?;
    assert!(gpu.device_info()?.model);
    let buffer = gpu.zeroed(1, gpu.granularity())?;
    let view = buffer.snapshot().map_cuda()?;
    let model = library();
    // SAFETY: the model copies the name. The callback submits no work.
    let result = unsafe {
        let inject = model
            .get::<unsafe extern "C" fn(*const std::ffi::c_char, i32)>(b"model_fail\0")
            .unwrap();
        inject(c"sync".as_ptr(), 1);
        view.with_stream::<()>(|_| Err(Error::Aborted))
    };
    assert_eq!(result, Err(Error::Aborted));
    assert_eq!(
        observer.take_cleanup_errors(),
        vec![Error::Driver {
            call: "cuStreamSynchronize",
            code: 999,
        }]
    );
    assert_eq!(observer.stats().streams, 0);
    Ok(())
}
