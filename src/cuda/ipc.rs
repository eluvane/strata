use super::driver::{call, Properties, Raw, HANDLE_TYPE};
use super::memory::{Allocation, Page};
use super::{Cuda, Descriptor, Error, Export, Result, Snapshot, FORMAT_VERSION};
use crate::{next_id, Identity, Owner, Version};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::Arc;

/// An exportable POSIX file descriptor. Transfer via SCM_RIGHTS.
#[cfg(target_os = "linux")]
pub type OsHandle = OwnedFd;
/// An exportable Win32 NT handle. Duplicate it into the receiving process.
#[cfg(windows)]
pub type OsHandle = OwnedHandle;

fn export_one(a: &Allocation) -> Result<OsHandle> {
    let _current = a.ctx.enter()?;
    #[cfg(target_os = "linux")]
    let mut raw: i32 = -1;
    #[cfg(windows)]
    let mut raw: Raw = std::ptr::null_mut();
    // SAFETY: the OS-specific output slot has the expected size and type.
    unsafe {
        call!(
            a.ctx.api,
            cuMemExportToShareableHandle,
            std::ptr::addr_of_mut!(raw).cast(),
            a.handle,
            HANDLE_TYPE,
            0
        )?;
    }
    #[cfg(target_os = "linux")]
    {
        if raw < 0 {
            return Err(Error::Layout);
        }
        // SAFETY: after a successful export the caller owns this descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    }
    #[cfg(windows)]
    {
        if raw.is_null() || raw as isize == -1 {
            return Err(Error::Layout);
        }
        // SAFETY: after a successful export the caller owns this NT handle.
        Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
    }
}

impl Snapshot {
    /// Export the current snapshot, not future commits. Only transfer to
    /// trusted cooperating peers. CUDA handles can confer write access even
    /// though this crate's import path maps every page read-only.
    ///
    /// # Errors
    /// Returns [`Error::HostBuffer`] for host memory or [`Error::Unsupported`] for
    /// a local allocation. If handle storage or export fails, all handles already
    /// obtained for this transfer are closed.
    pub fn export_cuda(&self) -> Result<Export> {
        if !self.cuda_page(0)?.context().shared {
            return Err(Error::Unsupported(
                "create the buffer with Cuda::shareable to export it",
            ));
        }
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(self.page_count())
            .map_err(|_| Error::Capacity)?;
        for i in 0..self.page_count() {
            handles.push(export_one(&self.cuda_page(i)?.allocation)?);
        }
        Ok(Export {
            meta: Descriptor {
                format: FORMAT_VERSION,
                device_uuid: self.cuda_page(0)?.context().uuid,
                source: self.identity(),
                byte_len: self.byte_len(),
                page_size: self.page_size(),
                page_count: self.page_count(),
                transfer: next_id(),
            },
            handles,
        })
    }
}

impl Cuda {
    /// Import a fixed version as read-only pages. All provided OS handles
    /// are closed on success or error. The imported pages hold CUDA references.
    ///
    /// # Errors
    /// Rejects invalid metadata, incomplete transfers and incompatible devices.
    /// Page table reservation, CUDA import and read-only mapping can also fail.
    ///
    /// # Safety
    /// Pass only matching metadata and handles from a trusted export of this
    /// library on the same physical GPU. All peers must keep the exported data
    /// immutable and respect GPU completion before sharing. Keep the exporting
    /// owner, its context and the source snapshot alive until every imported
    /// snapshot, fork and view is gone and all associated GPU work has finished.
    /// Transport exactly the owned OS handle for each page tag. The driver
    /// cannot authenticate the correspondence between a tag and a handle.
    /// Do not transfer a device pointer or stream between processes. Use a
    /// fresh local view and a callback-scoped stream after import.
    pub unsafe fn import(&self, export: Export) -> Result<Snapshot> {
        let meta = export.meta;
        self.validate(&meta)?;
        if export.handles.len() != meta.page_count {
            return Err(Error::Transfer("incomplete transfer"));
        }
        let ctx = &self.0;
        let _current = ctx.enter()?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(meta.page_count)
            .map_err(|_| Error::Capacity)?;
        for handle in export.handles {
            #[cfg(target_os = "linux")]
            let raw = usize::try_from(handle.as_raw_fd()).map_err(|_| Error::Layout)? as Raw;
            #[cfg(windows)]
            let raw = handle.as_raw_handle();
            let mut imported = 0;
            // SAFETY: caller provides a live handle of the right OS type.
            unsafe {
                call!(
                    ctx.api,
                    cuMemImportFromShareableHandle,
                    &mut imported,
                    raw,
                    HANDLE_TYPE
                )?;
            }
            let alloc = Allocation {
                ctx: ctx.clone(),
                handle: imported,
                size: meta.page_size,
                ticket: ctx.tracker.allocate(meta.page_size, true),
            };
            let mut props = Properties::default();
            // SAFETY: the driver fills this C structure and the handle is live.
            unsafe {
                call!(
                    ctx.api,
                    cuMemGetAllocationPropertiesFromHandle,
                    &mut props,
                    imported
                )?;
            }
            if props.kind != 1 || props.location.kind != 1 || props.location.id != ctx.device {
                return Err(Error::Unsupported(
                    "snapshot allocation belongs to another device",
                ));
            }
            let page = Page::map(alloc, false)?;
            pages.push(Arc::new(crate::Page::Cuda(page)));
        }
        Ok(Snapshot::pin(
            Arc::new(Version {
                identity: Identity::root(meta.source.generation),
                imported_from: Some(meta.source),
                parent: None,
                tracker: ctx.tracker.clone(),
                len: meta.byte_len,
                size: meta.page_size,
                pages: Arc::new(pages),
            }),
            Owner::Snapshot,
        ))
    }
}
