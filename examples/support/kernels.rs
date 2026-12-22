//! Minimal JIT and scratch storage for the two bundled, read-only kernels.
//! The program is thread-local and is always dropped on its creating thread.
use libloading::Library;
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;
use std::time::Instant;
use vram_mvcc::cuda::{Launch, View};
use vram_mvcc::{Error, Result};

type Raw = *mut c_void;
const SCRATCH: usize = 256 * 1024;
pub(crate) const QUERIES: usize = 4;
pub(crate) const REPEATS: usize = 4;

macro_rules! driver {
    ($($field:ident: $name:ident($($arg:ty),*);)*) => {
        struct Api {
            _lib:Library,
            $($field:unsafe extern "system" fn($($arg),*)->i32,)*
        }
        macro_rules! entry {
            $(($api:expr, $name) => { ($api).$field };)+
        }
        impl Api {
            fn open() -> std::result::Result<Self,libloading::Error> {
                // SAFETY: resolve the CUDA Driver API in the same system
                // library as the crate. All pointers are kept with the library.
                unsafe {
                    #[cfg(target_os="linux")]
                    let lib=Library::new("libcuda.so.1")?;
                    #[cfg(windows)]
                    let lib:Library=libloading::os::windows::Library::load_with_flags(
                        "nvcuda.dll",libloading::os::windows::LOAD_LIBRARY_SEARCH_SYSTEM32
                    )?.into();
                    Ok(Self {
                        $($field:*lib.get(concat!(stringify!($name),"\0").as_bytes())?,)*
                        _lib:lib,
                    })
                }
            }
        }
    };
}

driver! {
    device_get: cuDeviceGet(*mut i32,i32);
    device_primary_ctx_retain: cuDevicePrimaryCtxRetain(*mut Raw,i32);
    device_primary_ctx_release_v2: cuDevicePrimaryCtxRelease_v2(i32);
    ctx_push_current_v2: cuCtxPushCurrent_v2(Raw);
    ctx_pop_current_v2: cuCtxPopCurrent_v2(*mut Raw);
    module_load_data: cuModuleLoadData(*mut Raw,*const c_void);
    module_get_function: cuModuleGetFunction(*mut Raw,Raw,*const c_char);
    module_unload: cuModuleUnload(Raw);
    mem_alloc_v2: cuMemAlloc_v2(*mut u64,usize);
    mem_free_v2: cuMemFree_v2(u64);
    memset_d8_v2: cuMemsetD8_v2(u64,u8,usize);
    stream_synchronize: cuStreamSynchronize(Raw);
    memcpy_dto_h_v2: cuMemcpyDtoH_v2(Raw,u64,usize);
    launch_kernel: cuLaunchKernel(Raw,u32,u32,u32,u32,u32,u32,u32,Raw,*mut Raw,*mut Raw);
}

macro_rules! call {
    ($api:expr, $name:ident $(, $arg:expr)* $(,)?) => {{
        match (entry!($api, $name))($($arg),*) {
            0 => Ok(()),
            code => Err(Error::Driver { call: stringify!($name), code }),
        }
    }};
}

pub(crate) struct Kernels {
    api: Api,
    retained_device: Option<i32>,
    pushed: bool,
    module: Raw,
    check: Raw,
    nearest: Raw,
    scratch: u64,
    pub waits: u64,
    pub wait_ns: u64,
}

impl Drop for Kernels {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            use std::io::Write;
            drop(writeln!(
                std::io::stderr(),
                "Kernel cleanup failed: {error}"
            ));
        }
    }
}

fn param<T>(x: &mut T) -> Raw {
    std::ptr::from_mut(x).cast()
}

impl Kernels {
    // The calling example has already initialized CUDA with Cuda::new(0).
    pub(crate) fn open() -> Result<Self> {
        let api = Api::open().map_err(|e| Error::Loader(e.to_string()))?;
        let mut device = 0;
        let mut ctx = null_mut();
        let ptx = concat!(include_str!("../kernels/queries.ptx"), "\0");
        // SAFETY: retain the same primary context, load our own nul-terminated
        // PTX and reserve dedicated output storage separate from the views.
        unsafe {
            call!(api, cuDeviceGet, &mut device, 0)?;
            call!(api, cuDevicePrimaryCtxRetain, &mut ctx, device)?;
            let mut k = Self {
                api,
                retained_device: Some(device),
                pushed: false,
                module: null_mut(),
                check: null_mut(),
                nearest: null_mut(),
                scratch: 0,
                waits: 0,
                wait_ns: 0,
            };
            call!(k.api, cuCtxPushCurrent_v2, ctx)?;
            k.pushed = true;
            call!(k.api, cuModuleLoadData, &mut k.module, ptx.as_ptr().cast())?;
            call!(
                k.api,
                cuModuleGetFunction,
                &mut k.check,
                k.module,
                c"verify_pages".as_ptr()
            )?;
            call!(
                k.api,
                cuModuleGetFunction,
                &mut k.nearest,
                k.module,
                c"nearest".as_ptr()
            )?;
            call!(k.api, cuMemAlloc_v2, &mut k.scratch, SCRATCH)?;
            Ok(k)
        }
    }

    pub(crate) fn close(mut self) -> Result<()> {
        self.release()
    }

    fn release(&mut self) -> Result<()> {
        let Some(device) = self.retained_device.take() else {
            return Ok(());
        };
        let mut result = Ok(());
        // SAFETY: this thread owns the retained context and each initialized resource.
        // Result::and runs every release and preserves the first error.
        unsafe {
            if self.scratch != 0 {
                result = call!(self.api, cuMemFree_v2, self.scratch);
            }
            if !self.module.is_null() {
                result = result.and(call!(self.api, cuModuleUnload, self.module));
            }
            if self.pushed {
                result = result.and(call!(self.api, cuCtxPopCurrent_v2, &mut null_mut()));
            }
            result.and(call!(self.api, cuDevicePrimaryCtxRelease_v2, device))
        }
    }

    fn reset(&mut self, value: u8, bytes: usize) -> Result<()> {
        if bytes > SCRATCH {
            return Err(Error::Layout);
        }
        // SAFETY: initialize the bounded scratch range before a non-blocking
        // stream can consume it. Count the explicit default-stream wait.
        unsafe {
            call!(self.api, cuMemsetD8_v2, self.scratch, value, bytes)?;
            let start = Instant::now();
            call!(self.api, cuStreamSynchronize, null_mut())?;
            self.waits += 1;
            self.wait_ns += start.elapsed().as_nanos() as u64;
        }
        Ok(())
    }

    pub(crate) fn verify(&mut self, view: &View, pages: usize, changed: usize) -> Result<Vec<u32>> {
        if pages == 0
            || pages > 65535
            || changed >= pages
            || !view.byte_len().is_multiple_of(4 * pages)
        {
            return Err(Error::Layout);
        }
        let mut words = (view.byte_len() / (4 * pages)) as u64;
        let mut changed = changed as u32;
        let mut flags = vec![0u32; pages];
        self.reset(0, 4 * pages)?;
        let grid = words.div_ceil(256).min(256) as u32;
        // SAFETY: grid.y is the page count. The kernel reads exactly 'words'
        // u32s per page on the supplied stream and writes only to scratch.
        unsafe {
            view.with_stream(|mut input| {
                let mut args = [
                    param(&mut input.ptr),
                    param(&mut words),
                    param(&mut changed),
                    param(&mut self.scratch),
                ];
                call!(
                    self.api,
                    cuLaunchKernel,
                    self.check,
                    grid,
                    pages as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    input.stream,
                    args.as_mut_ptr(),
                    null_mut()
                )?;
                Ok(())
            })?;
            call!(
                self.api,
                cuMemcpyDtoH_v2,
                flags.as_mut_ptr().cast(),
                self.scratch,
                4 * pages
            )?;
        }
        Ok(flags)
    }

    // Only invoked inside the current view's callback. All output slots are
    // disjoint and were initialized before entering the callback.
    fn submit(&mut self, mut input: Launch, slot: usize) -> Result<()> {
        let mut count = (input.len / 16) as u64;
        let mut dst = self.scratch + (slot * QUERIES * 8) as u64;
        let grid = count.div_ceil(256).min(1024) as u32;
        let mut args = [param(&mut input.ptr), param(&mut count), param(&mut dst)];
        // SAFETY: each record occupies 16 bytes, every block has 256 threads,
        // and the kernel writes one result per query via atomicMin.
        unsafe {
            call!(
                self.api,
                cuLaunchKernel,
                self.nearest,
                grid,
                QUERIES as u32,
                1,
                256,
                1,
                1,
                0,
                input.stream,
                args.as_mut_ptr(),
                null_mut()
            )?;
        }
        Ok(())
    }

    /// Keep a query outstanding on the host while another thread updates
    /// the index. This does not assume hardware overlap of CUDA operations.
    pub(crate) fn pending_query(
        &mut self,
        view: &View,
        after_enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<[u64; QUERIES]> {
        if !view.byte_len().is_multiple_of(16) {
            return Err(Error::Layout);
        }
        let mut keys = [0; QUERIES];
        let bytes = std::mem::size_of_val(&keys);
        self.reset(255, bytes)?;
        // SAFETY: the CPU-only rendezvous never accesses the stream. All GPU
        // work is submitted before it and the view stays pinned until the wait.
        unsafe {
            view.with_stream(|input| {
                self.submit(input, 0)?;
                after_enqueue()
            })?;
            call!(
                self.api,
                cuMemcpyDtoH_v2,
                keys.as_mut_ptr().cast(),
                self.scratch,
                bytes
            )?;
        }
        Ok(keys)
    }

    /// Run one or several identical, independent batches of four queries.
    pub(crate) fn search<const N: usize>(
        &mut self,
        view: &View,
        reuse: bool,
    ) -> Result<[[u64; QUERIES]; N]> {
        if !view.byte_len().is_multiple_of(16) || N == 0 || N > REPEATS {
            return Err(Error::Layout);
        }
        let mut keys = [[0u64; QUERIES]; N];
        let bytes = std::mem::size_of_val(&keys);
        self.reset(255, bytes)?;
        // SAFETY: each launch uses only the supplied read-only view, the
        // callback stream and one live scratch slot. Nothing escapes it.
        unsafe {
            if reuse {
                view.with_stream(|input| {
                    for slot in 0..N {
                        self.submit(input, slot)?;
                    }
                    Ok(())
                })?;
            } else {
                for slot in 0..N {
                    view.with_stream(|input| self.submit(input, slot))?;
                }
            }
            call!(
                self.api,
                cuMemcpyDtoH_v2,
                keys.as_mut_ptr().cast(),
                self.scratch,
                bytes
            )?;
        }
        Ok(keys)
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "Linux driver model only, see tests/model/run.sh"]
fn model_faults_report_kernel_context_cleanup() -> Result<()> {
    let gpu = vram_mvcc::cuda::Cuda::new(0)?;
    assert!(gpu.device_info()?.model);
    let kernels = Kernels::open()?;
    // SAFETY: the model copies the name and fails after popping its context.
    unsafe {
        let inject = kernels
            .api
            ._lib
            .get::<unsafe extern "C" fn(*const c_char, i32)>(b"model_fail\0")
            .unwrap();
        inject(c"pop".as_ptr(), 1);
    }
    assert_eq!(
        kernels.close(),
        Err(Error::Driver {
            call: "cuCtxPopCurrent_v2",
            code: 999
        })
    );
    Ok(())
}
