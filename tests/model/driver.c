// Linux test fixture. Compile against NVIDIA's cuda.h to check the ABI.
// The test uses memfd + mmap for aliasing, read protection and IPC.
// It does not simulate GPU scheduling, timing, peer access or asynchronous DMA.
#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(CUmemLocation) == 8 && _Alignof(CUmemLocation) == 4, "location ABI");
_Static_assert(offsetof(CUmemLocation, type) == 0, "location type");
_Static_assert(offsetof(CUmemLocation, id) == 4, "location ID");
_Static_assert(sizeof(CUmemAllocationProp) == 32 && _Alignof(CUmemAllocationProp) == 8, "allocation property ABI");
_Static_assert(offsetof(CUmemAllocationProp, type) == 0, "allocation type");
_Static_assert(offsetof(CUmemAllocationProp, requestedHandleTypes) == 4, "handle types");
_Static_assert(offsetof(CUmemAllocationProp, location) == 8, "allocation location");
_Static_assert(offsetof(CUmemAllocationProp, win32HandleMetaData) == 16, "Win32 metadata");
_Static_assert(offsetof(CUmemAllocationProp, allocFlags) == 24, "allocation flags");
_Static_assert(sizeof(CUmemAccessDesc) == 12 && _Alignof(CUmemAccessDesc) == 4, "access descriptor ABI");
_Static_assert(offsetof(CUmemAccessDesc, location) == 0, "access location");
_Static_assert(offsetof(CUmemAccessDesc, flags) == 8, "access flags");
_Static_assert(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 102, "VMM");
_Static_assert(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED == 103, "FD");
_Static_assert(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED == 104, "Win32");

void model_fail(const char *name, int nth);
void model_counts(int *out);
void model_fail_alloc(int nth);
void model_fail_map(int nth);
int model_live_handles(void);

static atomic_int refs, handles, reservations, mappings, streams, pushes, modules, scratch;
static atomic_int fail_at, map_at;
static _Thread_local int depth;
static char context, external_context;
static _Thread_local int external;
static _Thread_local char fail_name[64];
static _Thread_local int remaining;

// Fail the nth call on this thread. Cleanup faults are raised after doing
// the work, simulating a driver that reports a prior asynchronous error.
void model_fail(const char *name, int nth) {
    size_t length = strnlen(name, sizeof fail_name);
    if (length == sizeof fail_name || nth <= 0) abort();
    memcpy(fail_name, name, length + 1);
    remaining = nth;
}
static int fault(const char *name) {
    return remaining && !strcmp(name, fail_name) && --remaining == 0;
}
#define FAIL(name) do { if (fault(name)) return CUDA_ERROR_UNKNOWN; } while (0)
void model_counts(int *out) {
    out[0] = refs; out[1] = handles; out[2] = reservations;
    out[3] = mappings; out[4] = streams; out[5] = pushes;
}

static const size_t page = 65536;
#define OK return CUDA_SUCCESS
#define CURRENT() assert(depth > 0)

void model_fail_alloc(int nth) { fail_at = nth; }
void model_fail_map(int nth) { map_at = nth; }
int model_live_handles(void) { return handles; }

__attribute__((destructor))
static void verify_cleanup(void) {
    assert(!refs && !handles && !reservations && !mappings && !streams && !pushes && !modules && !scratch);
}

CUresult cuInit(unsigned f) { assert(!f); OK; }
CUresult cuDeviceGetUuid_v2(CUuuid *out, CUdevice d) {
    assert(!d); memcpy(out->bytes, "mvcc-model-00001", 16); OK;
}
CUresult cuDeviceGetName(char *out, int len, CUdevice d) {
    static const char name[] = "vram-mvcc Linux driver model";
    assert(!d);
    if (len < (int)sizeof name) return CUDA_ERROR_INVALID_VALUE;
    memcpy(out, name, sizeof name); OK;
}
CUresult cuDriverGetVersion(int *out) { *out = CUDA_VERSION; OK; }
CUresult cuMemGetInfo(size_t *available, size_t *total) {
    CURRENT();
    // Only a test admission limit. It is not a measurement of memory use.
    *available = *total = getenv("MVCC_MODEL_LARGE_LAYOUT") ?
        (size_t)8 * 1024 * 1024 * 1024 : (size_t)512 * 1024 * 1024;
    OK;
}
CUresult cuDeviceGet(CUdevice *d, int n) {
    if (n != 0) return CUDA_ERROR_INVALID_DEVICE;
    *d = n; OK;
}
CUresult cuDeviceGetAttribute(int *out, CUdevice_attribute a, CUdevice d) {
    assert(!d);
    *out = a == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED ||
           a == CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED;
    OK;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *out, CUdevice d) {
    assert(!d); *out = (void *)&context; ++refs; OK;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice d) {
    assert(!d && refs > 0); --refs; OK;
}
CUresult cuCtxGetCurrent(CUcontext *out) {
    *out = depth ? (void *)&context : (external ? (void *)&external_context : NULL);
    OK;
}
CUresult cuCtxCreate(CUcontext *out, unsigned flags, CUdevice d) {
    assert(!flags && !d && !depth && !external);
    *out = (void *)&external_context; external = 1; ++refs; OK;
}
CUresult cuCtxDestroy(CUcontext c) {
    assert(c == (void *)&external_context && !depth && external);
    external = 0; --refs; OK;
}
CUresult cuCtxPushCurrent(CUcontext c) {
    assert(c == (void *)&context && refs > 0);
    ++depth; ++pushes; OK;
}
CUresult cuCtxPopCurrent(CUcontext *p) {
    CURRENT(); *p = (void *)&context; --depth; --pushes; FAIL("pop"); OK;
}
static void validate(const CUmemAllocationProp *p) {
    assert(p->location.type == CU_MEM_LOCATION_TYPE_DEVICE && p->location.id == 0);
    assert(p->type == CU_MEM_ALLOCATION_TYPE_PINNED && !p->win32HandleMetaData);
    assert(p->requestedHandleTypes == 0 || p->requestedHandleTypes == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
}
CUresult cuMemGetAllocationGranularity(size_t *out, const CUmemAllocationProp *p,
                                      CUmemAllocationGranularity_flags f) {
    validate(p); assert(f == CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    *out = page; OK;
}
CUresult cuMemCreate(CUmemGenericAllocationHandle *out, size_t size,
                     const CUmemAllocationProp *p, unsigned long long flags) {
    CURRENT(); FAIL("create"); validate(p); assert(!flags && size && size % page == 0);
    if (fail_at > 0 && --fail_at == 0) return CUDA_ERROR_OUT_OF_MEMORY;
    if (size > INT64_MAX) return CUDA_ERROR_INVALID_VALUE;
    int fd = memfd_create("mvcc-test", MFD_CLOEXEC);
    assert(fd >= 0 && ftruncate(fd, (off_t)size) == 0);
    // New CUDA storage is not guaranteed to be zero. Mark the tail so
    // tests catch accidental exposure of unwritten padding through IPC.
    const uint64_t poison = UINT64_MAX;
    assert(pwrite(fd, &poison, sizeof poison, (off_t)(size - sizeof poison)) == sizeof poison);
    *out = (unsigned) fd; ++handles; OK;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
    CURRENT(); assert(close((int)h) == 0); --handles; FAIL("release"); OK;
}
CUresult cuMemAddressReserve(CUdeviceptr *out, size_t n, size_t a, CUdeviceptr at,
                             unsigned long long f) {
    CURRENT(); FAIL("reserve"); assert(!a && !at && !f && n && n % page == 0);
    void *p = mmap(NULL, n, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    assert(p != MAP_FAILED); *out = (uintptr_t)p; ++reservations; OK;
}
CUresult cuMemAddressFree(CUdeviceptr ptr, size_t n) {
    CURRENT(); assert(!munmap((void *)ptr, n)); --reservations; FAIL("free"); OK;
}
CUresult cuMemMap(CUdeviceptr ptr, size_t n, size_t offset,
                  CUmemGenericAllocationHandle h, unsigned long long f) {
    CURRENT(); FAIL("map"); assert(!offset && !f);
    if (map_at > 0 && --map_at == 0) return CUDA_ERROR_OUT_OF_MEMORY;
    struct stat s;
    assert(!fstat((int)h, &s) && (size_t)s.st_size == n);
    void *p = mmap((void *)ptr, n, PROT_NONE, MAP_SHARED | MAP_FIXED, (int)h, 0);
    assert(p == (void *)ptr); ++mappings; OK;
}
CUresult cuMemUnmap(CUdeviceptr ptr, size_t n) {
    CURRENT(); assert(!mprotect((void *)ptr, n, PROT_NONE)); --mappings; FAIL("unmap"); OK;
}
CUresult cuMemSetAccess(CUdeviceptr ptr, size_t n, const CUmemAccessDesc *d, size_t count) {
    CURRENT(); FAIL("access"); assert(count == 1 && d->location.type == CU_MEM_LOCATION_TYPE_DEVICE);
    assert(d->flags == CU_MEM_ACCESS_FLAGS_PROT_READ || d->flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    int flags = PROT_READ | (d->flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE ? PROT_WRITE : 0);
    assert(!mprotect((void *)ptr, n, flags)); OK;
}
CUresult cuMemsetD8(CUdeviceptr d, unsigned char v, size_t n) {
    CURRENT(); FAIL("fill"); memset((void *)d, v, n); OK;
}
CUresult cuMemcpyHtoD(CUdeviceptr d, const void *s, size_t n) {
    CURRENT(); FAIL("h2d"); memcpy((void *)d, s, n); OK;
}
CUresult cuMemcpyDtoH(void *d, CUdeviceptr s, size_t n) {
    CURRENT(); FAIL("d2h"); memcpy(d, (const void *)s, n); OK;
}
CUresult cuMemcpyDtoD(CUdeviceptr d, CUdeviceptr s, size_t n) {
    CURRENT(); FAIL("d2d"); memcpy((void *)d, (const void *)s, n); OK;
}
CUresult cuStreamCreate(CUstream *out, unsigned flags) {
    CURRENT(); FAIL("stream"); assert(flags == CU_STREAM_NON_BLOCKING);
    *out = malloc(1); assert(*out); ++streams; OK;
}
CUresult cuStreamSynchronize(CUstream stream) {
    CURRENT(); (void)stream; FAIL("sync"); OK;
}
CUresult cuStreamDestroy(CUstream stream) {
    CURRENT(); free(stream); --streams; FAIL("destroy"); OK;
}
CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream stream) {
    CURRENT(); assert(stream); memset((void *)d, v, n); OK;
}
CUresult cuMemExportToShareableHandle(void *out, CUmemGenericAllocationHandle h,
                                      CUmemAllocationHandleType type, unsigned long long f) {
    CURRENT(); FAIL("export"); assert(type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && !f);
    int fd = fcntl((int)h, F_DUPFD_CLOEXEC, 3); assert(fd >= 0); *(int *)out = fd; OK;
}
CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *out, void *os,
                                        CUmemAllocationHandleType type) {
    CURRENT(); FAIL("import"); assert(type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    int fd = fcntl((int)(uintptr_t)os, F_DUPFD_CLOEXEC, 3);
    assert(fd >= 0); *out = (unsigned)fd; ++handles; OK;
}
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *p,
                                                CUmemGenericAllocationHandle h) {
    CURRENT(); FAIL("properties"); assert(fcntl((int)h, F_GETFD) >= 0);
    *p = (CUmemAllocationProp){.type = CU_MEM_ALLOCATION_TYPE_PINNED,
         .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 },
         .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR};
    OK;
}

// Example-only test doubles. These check the launch ABI and host-side
// validation, never interpret PTX and never constitute hardware evidence.
static char module_token, verify_token, nearest_token;
CUresult cuModuleLoadData(CUmodule *out, const void *image) {
    CURRENT();
    assert(strstr(image, ".entry verify_pages(") && strstr(image, ".entry nearest("));
    *out = (void *)&module_token; ++modules; OK;
}
CUresult cuModuleGetFunction(CUfunction *out, CUmodule m, const char *name) {
    CURRENT(); assert(m == (void *)&module_token);
    if (!strcmp(name, "verify_pages")) *out = (void *)&verify_token;
    else if (!strcmp(name, "nearest")) *out = (void *)&nearest_token;
    else return CUDA_ERROR_NOT_FOUND;
    OK;
}
CUresult cuModuleUnload(CUmodule m) {
    CURRENT(); assert(m == (void *)&module_token); --modules; OK;
}
CUresult cuMemAlloc(CUdeviceptr *out, size_t size) {
    CURRENT(); *out = (uintptr_t)malloc(size);
    if (!*out) return CUDA_ERROR_OUT_OF_MEMORY;
    ++scratch; OK;
}
CUresult cuMemFree(CUdeviceptr ptr) {
    CURRENT(); free((void *)ptr); --scratch; OK;
}
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    CURRENT(); FAIL("kernel");
    assert(gx && gy && gz == 1 && bx == 256 && by == 1 && bz == 1);
    assert(!smem && stream && !extra);
    const uint32_t *data = (const uint32_t *)(uintptr_t)*(uint64_t *)args[0];
    uint64_t count = *(uint64_t *)args[1];
    if (fn == (void *)&verify_token) {
        uint32_t changed = *(uint32_t *)args[2];
        uint32_t *out = (uint32_t *)(uintptr_t)*(uint64_t *)args[3];
        for (unsigned p = 0; p < gy; ++p) {
            uint32_t flags = 0;
            for (uint64_t i = 0; i < count; ++i) {
                uint32_t a = ((p + 1u) * 0x9e3779b1u) ^ ((uint32_t)i * 0x85ebca77u);
                uint32_t b = p == changed ? ~a : a;
                uint32_t v = data[count*p + i];
                flags |= (v != a ? 1u : 0u) | (v != b ? 2u : 0u);
            }
            out[p] |= flags;
        }
    } else {
        assert(fn == (void *)&nearest_token && gy == 4);
        uint64_t *out = (uint64_t *)(uintptr_t)*(uint64_t *)args[2];
        for (int q = 0; q < (int)gy; ++q) {
            uint64_t nearest = UINT64_MAX;
            for (uint64_t i = 0; i < count; ++i) {
                const uint32_t *r = data + 4*i;
                int64_t x = (int32_t)r[1] - (q*101 - 303);
                int64_t y = (int32_t)r[2] - (q*157 - 166);
                int64_t z = (int32_t)r[3] - (q*193 - 99);
                uint64_t candidate = ((uint64_t)(x*x + y*y + z*z) << 32) | r[0];
                if (candidate < nearest) nearest = candidate;
            }
            if (nearest < out[q]) out[q] = nearest;
        }
    }
    OK;
}
