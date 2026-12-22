// Compile this file with tools/build_ptx.py. The examples ship its PTX so
// consumers need only the NVIDIA driver, not CUDA headers or a compiler.
using U64 = unsigned long long;
using U32 = unsigned;

// For each page, bit 0 means at least one word differed from the original.
// Bit 1 means at least one word differed from the proposed update.
extern "C" __global__ void verify_pages(const U32 *data, U64 words, U32 changed, U32 *flags) {
    U32 page = blockIdx.y;
    U32 mismatch = 0;
    for (U64 i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += gridDim.x * blockDim.x) {
        U32 original = ((page + 1u) * 0x9e3779b1u) ^ (U32(i) * 0x85ebca77u);
        U32 updated = page == changed ? ~original : original;
        U32 actual = data[page * words + i];
        mismatch |= (actual != original) | ((actual != updated) << 1);
    }
    if (mismatch) atomicOr(flags + page, mismatch);
}

// Interleave the record ID with the vector. Ties use the smaller record ID.
// Squared distances in this fixture fit in 32 bits.
struct Record { U32 id; int x, y, z; };
static_assert(sizeof(Record) == 16, "record layout");
extern "C" __global__ void nearest(const Record *records, U64 count, U64 *best) {
    unsigned q = blockIdx.y;
    int x = int(q) * 101 - 303;
    int y = int(q) * 157 - 166;
    int z = int(q) * 193 - 99;
    U64 key = ~U64(0);
    for (U64 i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        Record r = records[i];
        int dx = r.x - x, dy = r.y - y, dz = r.z - z;
        U32 d = U32(dx*dx + dy*dy + dz*dz);
        U64 candidate = (U64(d) << 32) | r.id;
        key = candidate < key ? candidate : key;
    }
    // Reduce inside each block before contending on one output per query.
    __shared__ U64 keys[256];
    keys[threadIdx.x] = key;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride && keys[threadIdx.x + stride] < keys[threadIdx.x])
            keys[threadIdx.x] = keys[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMin(best + q, keys[0]);
}
