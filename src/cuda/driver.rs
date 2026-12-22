//! Small, dynamically loaded CUDA Driver API surface. Layouts use the
//! 64-bit CUDA 12 driver ABI. Device identity requires cuDeviceGetUuid_v2.
use crate::{Error, Result};
use libloading::Library;
use std::ffi::c_void;
use std::sync::OnceLock;

pub(super) type Raw = *mut c_void;
pub(super) type DevicePtr = u64;
pub(super) type Handle = u64;

#[cfg(windows)]
pub(super) const HANDLE_TYPE: u32 = 2;
#[cfg(target_os = "linux")]
pub(super) const HANDLE_TYPE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Location {
    pub kind: u32,
    pub id: i32,
}
impl Location {
    pub(super) fn device(id: i32) -> Self {
        Self { kind: 1, id }
    }
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Properties {
    pub kind: u32,
    pub requested: u32,
    pub location: Location,
    pub win32_metadata: Raw,
    pub flags: [u8; 8],
}

#[cfg(windows)]
const OBJECT_ATTRIBUTES_LEN: u32 = 48;

#[cfg(windows)]
#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: Raw,
    name: Raw,
    attributes: u32,
    security_descriptor: Raw,
    security_quality_of_service: Raw,
}

// Keep the Win32 OBJECT_ATTRIBUTES alive throughout the call. Use an
// unnamed object with the process default security descriptor.
pub(super) fn with_properties<T>(id: i32, shared: bool, f: impl FnOnce(&Properties) -> T) -> T {
    #[cfg(windows)]
    let mut attrs = ObjectAttributes {
        length: OBJECT_ATTRIBUTES_LEN,
        root_directory: std::ptr::null_mut(),
        name: std::ptr::null_mut(),
        attributes: 0,
        security_descriptor: std::ptr::null_mut(),
        security_quality_of_service: std::ptr::null_mut(),
    };
    #[cfg(windows)]
    let metadata = if shared {
        std::ptr::addr_of_mut!(attrs).cast()
    } else {
        std::ptr::null_mut()
    };
    #[cfg(not(windows))]
    let metadata = std::ptr::null_mut();
    f(&Properties {
        kind: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
        requested: if shared { HANDLE_TYPE } else { 0 },
        location: Location::device(id),
        win32_metadata: metadata,
        flags: [0; 8],
    })
}

#[repr(C)]
pub(super) struct Access {
    pub location: Location,
    pub flags: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};

    assert!(size_of::<Location>() == 8 && align_of::<Location>() == 4);
    assert!(offset_of!(Location, kind) == 0);
    assert!(offset_of!(Location, id) == 4);
    assert!(size_of::<Properties>() == 32 && align_of::<Properties>() == 8);
    assert!(offset_of!(Properties, kind) == 0);
    assert!(offset_of!(Properties, requested) == 4);
    assert!(offset_of!(Properties, location) == 8);
    assert!(offset_of!(Properties, win32_metadata) == 16);
    assert!(offset_of!(Properties, flags) == 24);
    assert!(size_of::<Access>() == 12 && align_of::<Access>() == 4);
    assert!(offset_of!(Access, location) == 0);
    assert!(offset_of!(Access, flags) == 8);
    #[cfg(windows)]
    {
        assert!(size_of::<ObjectAttributes>() == OBJECT_ATTRIBUTES_LEN as usize);
        assert!(align_of::<ObjectAttributes>() == 8);
        assert!(offset_of!(ObjectAttributes, length) == 0);
        assert!(offset_of!(ObjectAttributes, root_directory) == 8);
        assert!(offset_of!(ObjectAttributes, name) == 16);
        assert!(offset_of!(ObjectAttributes, attributes) == 24);
        assert!(offset_of!(ObjectAttributes, security_descriptor) == 32);
        assert!(offset_of!(ObjectAttributes, security_quality_of_service) == 40);
    }
};

fn load_library() -> std::result::Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
        // SAFETY: load the NVIDIA driver from System32 and retain it with its symbols.
        unsafe { WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map(Into::into)
    }
    #[cfg(target_os = "linux")]
    // SAFETY: the loader must resolve the system driver or the compatible test model.
    unsafe {
        Library::new("libcuda.so.1")
    }
}

macro_rules! entry_points {
    ($( $field:ident: $name:ident ($($ty:ty),*) );+ $(;)?) => {
        pub(super) struct Driver {
            _library: Library,
            pub model: bool,
            $(pub $field: unsafe extern "system" fn($($ty),*) -> i32,)+
        }
        macro_rules! entry {
            $(($api:expr, $name) => { ($api).$field };)+
        }
        impl Driver {
            fn load() -> Result<Self> {
                let lib = load_library().map_err(|e| Error::DriverUnavailable(e.to_string()))?;
                Ok(Self {
                    // SAFETY: signatures below match the versioned CUDA symbols.
                    $($field: unsafe { *lib.get::<unsafe extern "system" fn($($ty),*) -> i32>(
                        concat!(stringify!($name), "\0").as_bytes()).map_err(|e|Error::Loader(format!("missing {} ({e})", stringify!($name))))? },)+
                    // SAFETY: the test model exports this C signature. Only check for its presence.
                    model: unsafe { lib.get::<unsafe extern "C" fn() -> i32>(b"model_live_handles\0").is_ok() },
                    _library: lib,
                })
            }
        }
    };
}

entry_points! {
    init: cuInit(u32);
    device_get_uuid_v2: cuDeviceGetUuid_v2(*mut [u8;16],i32);
    device_get_name: cuDeviceGetName(*mut std::ffi::c_char, i32, i32);
    driver_get_version: cuDriverGetVersion(*mut i32);
    mem_get_info_v2: cuMemGetInfo_v2(*mut usize,*mut usize);
    device_get: cuDeviceGet(*mut i32, i32);
    device_get_attribute: cuDeviceGetAttribute(*mut i32, i32, i32);
    device_primary_ctx_retain: cuDevicePrimaryCtxRetain(*mut Raw, i32);
    device_primary_ctx_release_v2: cuDevicePrimaryCtxRelease_v2(i32);
    ctx_push_current_v2: cuCtxPushCurrent_v2(Raw);
    ctx_pop_current_v2: cuCtxPopCurrent_v2(*mut Raw);
    mem_get_allocation_granularity: cuMemGetAllocationGranularity(*mut usize, *const Properties, u32);
    mem_create: cuMemCreate(*mut Handle, usize, *const Properties, u64);
    mem_release: cuMemRelease(Handle);
    mem_address_reserve: cuMemAddressReserve(*mut DevicePtr, usize, usize, DevicePtr, u64);
    mem_address_free: cuMemAddressFree(DevicePtr, usize);
    mem_map: cuMemMap(DevicePtr, usize, usize, Handle, u64);
    mem_unmap: cuMemUnmap(DevicePtr, usize);
    mem_set_access: cuMemSetAccess(DevicePtr, usize, *const Access, usize);
    memset_d8_v2: cuMemsetD8_v2(DevicePtr, u8, usize);
    memcpy_hto_d_v2: cuMemcpyHtoD_v2(DevicePtr, *const c_void, usize);
    memcpy_dto_h_v2: cuMemcpyDtoH_v2(Raw, DevicePtr, usize);
    memcpy_dto_d_v2: cuMemcpyDtoD_v2(DevicePtr, DevicePtr, usize);
    stream_create: cuStreamCreate(*mut Raw, u32);
    stream_synchronize: cuStreamSynchronize(Raw);
    stream_destroy_v2: cuStreamDestroy_v2(Raw);
    mem_export_to_shareable_handle: cuMemExportToShareableHandle(Raw, Handle, u32, u64);
    mem_import_from_shareable_handle: cuMemImportFromShareableHandle(*mut Handle, Raw, u32);
    mem_get_allocation_properties_from_handle: cuMemGetAllocationPropertiesFromHandle(*mut Properties, Handle);
}

pub(super) fn driver() -> Result<&'static Driver> {
    static DRIVER: OnceLock<Driver> = OnceLock::new();
    if let Some(api) = DRIVER.get() {
        return Ok(api);
    }
    let loaded = Driver::load()?;
    Ok(DRIVER.get_or_init(|| loaded))
}

// The macro only converts codes to errors. Every invocation still requires
// an unsafe block at the call site for the FFI operation.
macro_rules! call {
    ($api:expr, $name:ident $(, $arg:expr)* $(,)?) => {{
        match ($crate::cuda::driver::entry!($api, $name))($($arg),*) {
            0 => Ok(()),
            code => Err(crate::Error::Driver { call: stringify!($name), code }),
        }
    }};
}
pub(super) use {call, entry};
