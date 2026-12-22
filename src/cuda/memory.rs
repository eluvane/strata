use super::driver::{call, with_properties, Access, Handle, Location};
use super::Context;
use crate::diagnostics::Ticket;
use crate::{Error, Result};
use std::ptr::null_mut;
use std::sync::Arc;

/// Own one generic allocation handle. No implicit virtual address.
pub(super) struct Allocation {
    pub ctx: Arc<Context>,
    pub handle: Handle,
    pub size: usize,
    pub ticket: Ticket,
}

impl Allocation {
    fn new(ctx: &Arc<Context>, size: usize) -> Result<Self> {
        let _current = ctx.enter()?;
        let mut handle = 0;
        // SAFETY: size passed the device granularity check, prop lives
        // through cuMemCreate and the returned handle has this single owner.
        with_properties(ctx.device, ctx.shared, |prop| unsafe {
            call!(ctx.api, cuMemCreate, &mut handle, size, prop, 0)
        })?;
        Ok(Self {
            ctx: ctx.clone(),
            handle,
            size,
            ticket: ctx.tracker.allocate(size, false),
        })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let _current = match self.ctx.enter() {
            Ok(guard) => guard,
            Err(e) => {
                self.ctx.tracker.cleanup(Err(e));
                return;
            }
        };
        // SAFETY: this is our owned reference, distinct from VA mappings.
        unsafe {
            self.ctx
                .tracker
                .cleanup(call!(self.ctx.api, cuMemRelease, self.handle));
        }
    }
}

/// A partially constructed reservation is also a valid drop state. Each call
/// to cuMemMap has a corresponding cuMemUnmap of exactly the same extent.
pub(super) struct Span {
    ctx: Arc<Context>,
    pub ptr: u64,
    size: usize,
    extent: usize,
    mapped: usize,
}
impl Span {
    pub(super) fn context(&self) -> &Context {
        &self.ctx
    }

    pub(super) fn reserve(ctx: &Arc<Context>, size: usize, count: usize) -> Result<Self> {
        let extent = size.checked_mul(count).ok_or(Error::Layout)?;
        let _current = ctx.enter()?;
        let mut ptr = 0;
        // SAFETY: let the driver choose the VA and alignment.
        unsafe {
            call!(ctx.api, cuMemAddressReserve, &mut ptr, extent, 0, 0, 0)?;
        }
        ctx.tracker.update(|s| {
            s.reservations += 1;
            s.reserved_bytes += extent;
        });
        Ok(Self {
            ctx: ctx.clone(),
            ptr,
            size,
            extent,
            mapped: 0,
        })
    }

    pub(super) fn append(&mut self, alloc: &Allocation) -> Result<()> {
        if self.mapped >= self.extent
            || self.size != alloc.size
            || !Arc::ptr_eq(&self.ctx, &alloc.ctx)
        {
            return Err(Error::Layout);
        }
        let _current = self.ctx.enter()?;
        // SAFETY: consecutive, disjoint, aligned slots backed by a live allocation.
        unsafe {
            call!(
                self.ctx.api,
                cuMemMap,
                self.ptr + self.mapped as u64,
                self.size,
                0,
                alloc.handle,
                0
            )?;
        }
        self.mapped += self.size;
        self.ctx.tracker.update(|s| {
            s.mappings += 1;
            s.mapped_bytes += self.size;
            s.peak_mapped_bytes = s.peak_mapped_bytes.max(s.mapped_bytes);
        });
        Ok(())
    }

    pub(super) fn grant(&self, write: bool) -> Result<()> {
        if self.mapped != self.extent {
            return Err(Error::Layout);
        }
        let _current = self.ctx.enter()?;
        let access = Access {
            location: Location::device(self.ctx.device),
            flags: if write { 3 } else { 1 },
        };
        // SAFETY: the entire reservation has physical backing.
        unsafe {
            call!(
                self.ctx.api,
                cuMemSetAccess,
                self.ptr,
                self.extent,
                &access,
                1
            )
        }
    }

    pub(super) fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        debug_assert!(offset <= self.extent && dst.len() <= self.extent - offset);
        let _current = self.ctx.enter()?;
        // SAFETY: caller validated bounds and the synchronous DtoH copy
        // completes before returning control to the owner of the host slice.
        unsafe {
            call!(
                self.ctx.api,
                cuMemcpyDtoH_v2,
                dst.as_mut_ptr().cast(),
                self.ptr + offset as u64,
                dst.len()
            )?;
        }
        self.ctx.tracker.update(|s| s.d2h_bytes += dst.len() as u64);
        Ok(())
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        self.ctx.tracker.update(|s| {
            s.reservations -= 1;
            s.reserved_bytes -= self.extent;
            s.mappings -= self.mapped / self.size;
            s.mapped_bytes -= self.mapped;
        });
        let _current = match self.ctx.enter() {
            Ok(guard) => guard,
            Err(e) => {
                self.ctx.tracker.cleanup(Err(e));
                return;
            }
        };
        for offset in (0..self.mapped).step_by(self.size) {
            let ptr = self.ptr + offset as u64;
            // SAFETY: mapped counts only complete slots in this reservation.
            let result = unsafe { call!(self.ctx.api, cuMemUnmap, ptr, self.size) };
            self.ctx.tracker.cleanup(result);
        }
        // SAFETY: release the original range after all unmap attempts.
        let result = unsafe { call!(self.ctx.api, cuMemAddressFree, self.ptr, self.extent) };
        self.ctx.tracker.cleanup(result);
    }
}

pub(crate) struct Page {
    // Drop the mapping before releasing the physical handle.
    mapping: Span,
    pub(super) allocation: Allocation,
}

impl Page {
    pub(crate) fn ticket(&self) -> &Ticket {
        &self.allocation.ticket
    }

    pub(super) fn context(&self) -> &Arc<Context> {
        &self.allocation.ctx
    }
    pub(super) fn ptr(&self) -> u64 {
        self.mapping.ptr
    }

    pub(super) fn map(allocation: Allocation, write: bool) -> Result<Self> {
        let mut mapping = Span::reserve(&allocation.ctx, allocation.size, 1)?;
        mapping.append(&allocation)?;
        mapping.grant(write)?;
        Ok(Self {
            mapping,
            allocation,
        })
    }

    fn clear_padding(&mut self, valid: usize) -> Result<()> {
        let ctx = self.context();
        let size = self.allocation.size;
        if valid < size {
            let _current = ctx.enter()?;
            // SAFETY: this new page has a private writable mapping. Clear
            // all tail padding before a snapshot or IPC handle is exposed.
            unsafe {
                call!(
                    ctx.api,
                    cuMemsetD8_v2,
                    self.ptr() + valid as u64,
                    0,
                    size - valid
                )?;
            }
            ctx.sync(null_mut())?;
        }
        Ok(())
    }

    pub(super) fn create(ctx: &Arc<Context>, size: usize, initial: &[u8]) -> Result<Self> {
        let mut page = Self::map(Allocation::new(ctx, size)?, true)?;
        page.clear_padding(initial.len())?;
        if !initial.is_empty() {
            page.write(0, initial)?;
        }
        Ok(page)
    }

    pub(crate) fn fork(&self, overwrite: Option<usize>) -> Result<Self> {
        let ctx = self.context();
        let size = self.allocation.size;
        let mut copy = Self::map(Allocation::new(ctx, size)?, true)?;
        if let Some(valid) = overwrite {
            copy.clear_padding(valid)?;
        } else {
            let _current = ctx.enter()?;
            // SAFETY: two distinct full pages. DtoD need not block the host,
            // so wait before exposing this page to other threads or streams.
            unsafe {
                call!(ctx.api, cuMemcpyDtoD_v2, copy.ptr(), self.ptr(), size)?;
            }
            ctx.tracker.update(|s| {
                s.d2d_copies += 1;
                s.d2d_bytes += size as u64;
            });
            ctx.sync(null_mut())?;
        }
        Ok(copy)
    }

    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        debug_assert!(
            offset <= self.allocation.size && bytes.len() <= self.allocation.size - offset
        );
        let ctx = self.context();
        let _current = ctx.enter()?;
        // SAFETY: writes only target unique, writable pages. Keep the host
        // slice alive and wait for device visibility before publication.
        unsafe {
            call!(
                ctx.api,
                cuMemcpyHtoD_v2,
                self.ptr() + offset as u64,
                bytes.as_ptr().cast(),
                bytes.len()
            )?;
        }
        ctx.tracker.update(|s| s.h2d_bytes += bytes.len() as u64);
        ctx.sync(null_mut())
    }

    pub(crate) fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.mapping.read(offset, dst)
    }
}
