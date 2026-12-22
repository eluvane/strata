//! CUDA VMM backend for 64-bit Windows and Linux.
//!
//! The driver is loaded on first use. Calls retain the primary context and
//! restore the caller's context on return. Do not reset the device or primary
//! context while any objects or exported resources are live.
//!
//! ```no_run
//! use vram_mvcc::cuda::Cuda;
//! # fn main() -> vram_mvcc::Result<()> {
//! let gpu = Cuda::new(0)?;
//! let page = gpu.granularity();
//! let data = gpu.zeroed(4 * page, page)?;
//! let first = data.snapshot();
//! let mut tx = data.begin();
//! tx.write(page + 32, b"xyz")?;
//! let next = tx.commit()?;
//! assert_eq!(next.shared_pages(&first), 3);
//! let view = next.map_cuda()?;
//! assert_eq!(view.byte_len(), page * 4);
//! # Ok(()) }
//! ```
#![deny(clippy::expect_used)]

#[cfg(not(all(target_pointer_width = "64", any(windows, target_os = "linux"))))]
compile_error!("the cuda feature requires 64-bit Windows or Linux");

mod driver;
mod ipc;
mod memory;
mod transfer;

use crate::diagnostics::Tracker;
use crate::{Buffer, Diagnostics, Error, Owner, Result, Snapshot, Transaction};
use driver::{call, driver, with_properties, Driver, Raw};
pub use ipc::OsHandle;
pub(super) use memory::Page;
use memory::Span;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::{null_mut, NonNull};
use std::sync::Arc;
pub use transfer::{Descriptor, Export, Receiver, FORMAT_VERSION, HEADER_BYTES, TAG_BYTES};

struct Context {
    api: &'static Driver,
    device: i32,
    raw: NonNull<c_void>,
    alignment: usize,
    shared: bool,
    uuid: [u8; 16],
    tracker: Tracker,
}

// SAFETY: the retained primary context can be made current on any thread.
unsafe impl Send for Context {}
// SAFETY: CUDA permits concurrent use. Each operation restores the caller's context.
unsafe impl Sync for Context {}

impl Context {
    fn open(ordinal: i32, shared: bool, tracker: Tracker) -> Result<Self> {
        let api = driver()?;
        let mut device = 0;
        let mut uuid = [0; 16];
        let mut alignment = 0;
        let mut ctx = null_mut();
        // SAFETY: the driver requires zero initialization flags.
        unsafe { call!(api, cuInit, 0)? };
        // SAFETY: the driver checks the ordinal and writes one device ID.
        unsafe { call!(api, cuDeviceGet, &mut device, ordinal)? };
        // SAFETY: the output holds the full 16-byte UUID of this device.
        unsafe { call!(api, cuDeviceGetUuid_v2, &mut uuid, device)? };
        let supports = |attr| -> Result<bool> {
            let mut value = 0;
            // SAFETY: these device attributes each return one C int.
            unsafe { call!(api, cuDeviceGetAttribute, &mut value, attr, device)? };
            Ok(value != 0)
        };
        if !supports(102)? {
            return Err(Error::Unsupported(
                "device lacks CUDA virtual memory management",
            ));
        }
        let handle_attr = if cfg!(windows) { 104 } else { 103 };
        if shared && !supports(handle_attr)? {
            return Err(Error::Unsupported(
                "device lacks shareable CUDA VMM handles",
            ));
        }
        with_properties(device, shared, |prop| {
            // SAFETY: the property storage and size output outlive the call.
            unsafe { call!(api, cuMemGetAllocationGranularity, &mut alignment, prop, 0) }
        })?;
        if alignment == 0 {
            return Err(Error::Layout);
        }
        // SAFETY: the output receives one retained context for the selected device.
        unsafe { call!(api, cuDevicePrimaryCtxRetain, &mut ctx, device)? };
        let raw = NonNull::new(ctx).ok_or(Error::Unsupported("driver returned a null context"))?;
        Ok(Self {
            api,
            device,
            raw,
            alignment,
            shared,
            uuid,
            tracker,
        })
    }

    fn enter(&self) -> Result<Current<'_>> {
        // SAFETY: self retains the context until after the guard is dropped.
        unsafe {
            call!(self.api, cuCtxPushCurrent_v2, self.raw.as_ptr())?;
        }
        Ok(Current(self, PhantomData))
    }

    fn sync(&self, stream: Raw) -> Result<()> {
        let start = self.tracker.0.as_ref().map(|_| std::time::Instant::now());
        // SAFETY: callers hold a Current guard for this context and supply
        // its stream or the legacy default stream.
        let result = unsafe { call!(self.api, cuStreamSynchronize, stream) };
        if let Some(start) = start {
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.tracker.update(|s| {
                s.waits += 1;
                s.wait_ns = s.wait_ns.saturating_add(ns);
            });
        }
        result
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: exactly one retain was acquired at construction.
        unsafe {
            self.tracker
                .cleanup(call!(self.api, cuDevicePrimaryCtxRelease_v2, self.device));
        }
    }
}

// The thread-local CUDA context stack must be popped on the pushing thread.
struct Current<'a>(&'a Context, PhantomData<*mut ()>);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut prev = null_mut();
        // SAFETY: every successful enter creates exactly one guard.
        unsafe {
            self.0
                .tracker
                .cleanup(call!(self.0.api, cuCtxPopCurrent_v2, &mut prev));
        }
    }
}

/// Driver and device metadata for reproducible measurements.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Driver-reported device name.
    pub name: String,
    /// CUDA device UUID, including MIG instance identity where applicable.
    pub uuid: [u8; 16],
    /// CUDA Driver API version, e.g. 12080. The installed package version
    /// should also be recorded separately by the measurement harness.
    pub driver_api: i32,
    /// True for the bundled Linux driver model.
    pub model: bool,
    /// Minimum allocation granularity in bytes in the selected mode.
    pub granularity: usize,
}

/// A retained primary context with optional exportable VMM allocations.
#[derive(Clone)]
pub struct Cuda(Arc<Context>);

impl Cuda {
    /// Select a device by CUDA ordinal. Allocations stay local to the process.
    ///
    /// # Errors
    /// Returns [`Error::DriverUnavailable`] if the library cannot be opened and
    /// [`Error::Loader`] for a missing entry point. Device selection, VMM support,
    /// allocation granularity and primary context retention must all succeed.
    pub fn new(ordinal: i32) -> Result<Self> {
        Context::open(ordinal, false, Tracker::default()).map(|ctx| Self(Arc::new(ctx)))
    }

    /// Opt in to exporting snapshot allocations to cooperating processes.
    ///
    /// # Errors
    /// In addition to [`Self::new`] errors, returns [`Error::Unsupported`] if
    /// the device cannot export the platform handle type.
    pub fn shareable(ordinal: i32) -> Result<Self> {
        Context::open(ordinal, true, Tracker::default()).map(|ctx| Self(Arc::new(ctx)))
    }

    /// Open a local CUDA device with resource accounting.
    ///
    /// # Errors
    /// Device selection and context creation can fail as in [`Self::new`].
    pub fn new_with_diagnostics(ordinal: i32, observer: &Diagnostics) -> Result<Self> {
        Context::open(ordinal, false, Tracker(Some(observer.clone())))
            .map(|ctx| Self(Arc::new(ctx)))
    }

    /// Open an export-capable CUDA device with resource accounting.
    ///
    /// # Errors
    /// Device and handle support checks can fail as in [`Self::shareable`].
    pub fn shareable_with_diagnostics(ordinal: i32, observer: &Diagnostics) -> Result<Self> {
        Context::open(ordinal, true, Tracker(Some(observer.clone()))).map(|ctx| Self(Arc::new(ctx)))
    }

    /// Query the device and driver without changing the caller's context.
    ///
    /// # Errors
    /// Returns [`Error::Driver`] if the device name or driver version query fails.
    pub fn device_info(&self) -> Result<DeviceInfo> {
        let ctx = &self.0;
        let mut name = [0u8; 256];
        let mut driver_api = 0;
        // SAFETY: the name buffer is writable for exactly the requested size.
        unsafe {
            call!(
                ctx.api,
                cuDeviceGetName,
                name.as_mut_ptr().cast(),
                i32::try_from(name.len()).map_err(|_| Error::Layout)?,
                ctx.device
            )?;
        }
        // SAFETY: the initialized driver writes one C int.
        unsafe { call!(ctx.api, cuDriverGetVersion, &mut driver_api)? };
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        Ok(DeviceInfo {
            name: String::from_utf8_lossy(&name[..end]).into_owned(),
            uuid: ctx.uuid,
            driver_api,
            model: ctx.api.model,
            granularity: ctx.alignment,
        })
    }

    /// Return CUDA's free and total byte estimates for this device. These
    /// estimates are not per-process residency or dedicated memory usage.
    ///
    /// # Errors
    /// Returns [`Error::Driver`] if context entry or the memory query fails.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let _current = self.0.enter()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: both size_t outputs are live in the current context.
        unsafe {
            call!(self.0.api, cuMemGetInfo_v2, &mut free, &mut total)?;
        }
        Ok((free, total))
    }

    /// Minimum physical page size in bytes for this allocation mode.
    pub fn granularity(&self) -> usize {
        self.0.alignment
    }

    fn check(&self, page_size: usize) -> Result<()> {
        let granularity = self.granularity();
        if page_size == 0 || !page_size.is_multiple_of(granularity) {
            return Err(Error::Alignment { granularity });
        }
        Ok(())
    }

    /// Allocate a positive logical length and initialize all bytes to zero.
    ///
    /// # Errors
    /// The length must be nonzero and the page size a positive multiple of
    /// [`Self::granularity`]. An oversized layout, a failed table reservation or
    /// a CUDA allocation, mapping or initialization failure returns an error.
    pub fn zeroed(&self, len: usize, page_size: usize) -> Result<Buffer> {
        self.check(page_size)?;
        Buffer::create(len, page_size, self.0.tracker.clone(), |_| {
            Page::create(&self.0, page_size, &[]).map(crate::Page::Cuda)
        })
    }

    /// Initialize generation zero a page at a time using a reusable,
    /// zero-initialized host slice. The callback receives the page index and
    /// logical bytes only. An error drops the partially constructed buffer.
    ///
    /// # Errors
    /// Propagates callback errors and the layout and CUDA errors of [`Self::zeroed`].
    /// Returns [`Error::Capacity`] if host scratch storage cannot be reserved.
    pub fn from_pages(
        &self,
        len: usize,
        page_size: usize,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<Buffer> {
        self.check(page_size)?;
        crate::count_pages(len, page_size)?;
        let mut scratch = crate::host_page(page_size.min(len))?;
        Buffer::create(len, page_size, self.0.tracker.clone(), |start| {
            let bytes = &mut scratch[..(len - start).min(page_size)];
            bytes.fill(0);
            fill(start / page_size, bytes)?;
            Page::create(&self.0, page_size, bytes).map(crate::Page::Cuda)
        })
    }

    /// Upload host data directly as generation zero. The tail of a partial
    /// final page is cleared before a mapping or IPC handle can be exposed.
    ///
    /// # Errors
    /// The input must be nonempty. The layout and allocation limits of
    /// [`Self::zeroed`] apply. A failed transfer discards the entire upload.
    pub fn upload(&self, bytes: &[u8], page_size: usize) -> Result<Buffer> {
        self.check(page_size)?;
        Buffer::create(bytes.len(), page_size, self.0.tracker.clone(), |start| {
            let n = (bytes.len() - start).min(page_size);
            Page::create(&self.0, page_size, &bytes[start..start + n]).map(crate::Page::Cuda)
        })
    }
}

/// A contiguous read-only mapping that pins the snapshot and its context.
/// The mapping is virtual. Creating it does not duplicate physical pages.
pub struct View {
    mapping: Span,
    snapshot: Snapshot,
}

impl Snapshot {
    fn cuda_page(&self, i: usize) -> Result<&Page> {
        match self.0.pages[i].as_ref() {
            crate::Page::Cuda(p) => Ok(p),
            crate::Page::Host(..) => Err(Error::HostBuffer),
        }
    }

    /// Map all pages into a contiguous read-only device address range.
    /// Keep the view and reuse it across launches to avoid repeated VMM work.
    ///
    /// # Errors
    /// Returns [`Error::HostBuffer`] for host memory. A CUDA reservation, mapping
    /// or access failure discards the partial view.
    pub fn map_cuda(&self) -> Result<View> {
        let first = self.cuda_page(0)?;
        let mut mapping = Span::reserve(first.context(), self.page_size(), self.page_count())?;
        for i in 0..self.page_count() {
            mapping.append(&self.cuda_page(i)?.allocation)?;
        }
        mapping.grant(false)?;
        Ok(View {
            mapping,
            snapshot: Self::pin(self.0.clone(), Owner::View),
        })
    }
}

/// Arguments for a kernel launch on the current thread. The numerical address
/// is in the device address space. The stream is a CUDA CUstream. Neither
/// is an owned resource. Copies of these arguments expire with the callback.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    /// CUDA device pointer to the start of the supplied range.
    pub ptr: u64,
    /// Number of valid bytes, excluding any tail padding.
    pub len: usize,
    /// Dedicated non-blocking CUDA stream, valid only inside the callback.
    pub stream: *mut c_void,
}

struct Stream<'a> {
    ctx: &'a Context,
    raw: Raw,
    pending: bool,
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        if self.pending {
            self.ctx.tracker.cleanup(self.ctx.sync(self.raw));
        }
        // SAFETY: the stream belongs to this call. Its context guard remains live.
        unsafe {
            self.ctx
                .tracker
                .cleanup(call!(self.ctx.api, cuStreamDestroy_v2, self.raw));
            self.ctx.tracker.update(|s| s.streams -= 1);
        }
    }
}

fn launch<T>(
    ctx: &Context,
    ptr: u64,
    len: usize,
    f: impl FnOnce(Launch) -> Result<T>,
) -> Result<T> {
    let _current = ctx.enter()?;
    let mut raw = null_mut();
    // SAFETY: creates a new CU_STREAM_NON_BLOCKING stream under the current context.
    unsafe {
        call!(ctx.api, cuStreamCreate, &mut raw, 1)?;
    }
    ctx.tracker.update(|s| s.streams += 1);
    let mut stream = Stream {
        ctx,
        raw,
        pending: true,
    };
    let result = f(Launch {
        ptr,
        len,
        stream: raw,
    })?;
    ctx.sync(raw)?;
    stream.pending = false;
    Ok(result)
}

impl View {
    /// Logical length of the mapped snapshot in bytes.
    pub fn byte_len(&self) -> usize {
        self.snapshot.byte_len()
    }

    /// Read directly from the contiguous mapping into host memory.
    ///
    /// # Errors
    /// Returns [`Error::Bounds`] for an invalid range or [`Error::Driver`] on CUDA failure.
    pub fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.snapshot.0.check(offset, dst.len())?;
        self.mapping.read(offset, dst)
    }

    /// Run a consumer on a fresh non-blocking stream, then synchronize that
    /// stream before returning. The view can be reused across calls.
    /// A callback error takes precedence over errors during stream cleanup.
    /// With diagnostics enabled, [`Diagnostics::take_cleanup_errors`] reports the latter.
    ///
    /// # Errors
    /// Propagates context, stream creation, callback and synchronization failures.
    ///
    /// # Safety
    /// The device address is read-only for exactly `len` bytes. Enqueue all
    /// uses on the borrowed stream and report any submission error. Neither
    /// pointer nor stream may escape the callback, including via its return
    /// value, another stream, a graph, or a deferred host callback. Do not
    /// free the borrowed resources, reset the device or change the context
    /// stack. Keep all other inputs, outputs and modules alive until the wait
    /// completes, including on unwind. A failed synchronization cannot
    /// establish completion of outstanding device work.
    pub unsafe fn with_stream<T>(&self, f: impl FnOnce(Launch) -> Result<T>) -> Result<T> {
        launch(self.mapping.context(), self.mapping.ptr, self.byte_len(), f)
    }
}

impl Transaction {
    /// Fork one page if needed, submit a kernel to modify the private copy and
    /// wait for its stream.
    /// A callback error takes precedence over errors during stream cleanup.
    ///
    /// # Errors
    /// An invalid page index, host buffer, failed page copy, callback error or
    /// CUDA failure aborts the transaction. Further edits return [`Error::Aborted`].
    ///
    /// # Safety
    /// The private device pointer is writable for exactly `len` logical bytes
    /// of this page. Access it only on the supplied stream. Report submission
    /// errors and avoid data races between kernels. Neither pointer nor stream
    /// may escape the callback, including via returned values or graphs.
    /// Do not free borrowed resources, reset the device or change the context
    /// stack. Keep other inputs, outputs and modules alive until synchronization
    /// completes, including on unwind. If synchronization fails, completion is
    /// unknown and the transaction cannot publish.
    pub unsafe fn with_cuda_page<T>(
        &mut self,
        index: usize,
        f: impl FnOnce(Launch) -> Result<T>,
    ) -> Result<T> {
        if self.failed {
            return Err(Error::Aborted);
        }
        self.failed = true;
        let size = self.base.page_size();
        let offset = index.checked_mul(size).ok_or(Error::Layout)?;
        self.base.0.check(offset, 1)?;
        self.base.cuda_page(index)?;
        let len = (self.base.byte_len() - offset).min(size);
        let crate::Page::Cuda(p) = self.private(index, None)? else {
            return Err(Error::HostBuffer);
        };
        let result = launch(p.context(), p.ptr(), len, f)?;
        self.failed = false;
        Ok(result)
    }
}
