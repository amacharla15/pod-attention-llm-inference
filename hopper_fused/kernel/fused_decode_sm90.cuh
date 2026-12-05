// decode warpgroup v9 = v8 + vLLM integration support: (1) TMA tensor maps are 4-D (dims, tokens in page,
// kv head, page) so they follow any K/V strides, including vLLM's [blocks, kv_heads, 16, K|V] cache;
// (2) tok_row[r] gives the token row of decode request r in q / o (decodes may sit anywhere in the batch).
// v8 notes: transposed GQA math (DEC_MATH_T): S^T = K Q^T, O^T = V^T P^T, so the 4 query heads
// sit on the MMA's n=8 side (50% useful) instead of its m=16 side (25% useful): 16 MMAs per 16-token stage
// instead of 32. P^T is moved from accumulator to B-operand layout with movmatrix.trans. same idea as
// TensorRT-LLM XQA's swapAB mode. DEC_SKIP_LOADS = math only on synthetic shared memory (no K/V loads).
// v7 notes: review fixes: loads-only variants skip the split-KV merge entirely (no partial
// writes, atomics or output), and the TMA tensor maps (uploaded to global memory) get a tensormap acquire fence.
// v6 notes: one header, every load path, with or without decode math (set by the probe):
//   DEC_LOAD 0 = cp.async (16 B per lane, XOR-swizzled 256 B rows)            [v3/v4 path]
//   DEC_LOAD 1 = cp.async.bulk row copies (TMA engine, one 256 B row per lane, rows padded to 272 B)
//   DEC_LOAD 2 = cp.async.bulk.tensor (TMA tensor copies: 4 per 16-row page, 128 B swizzle, needs tensor maps)
//   DEC_LOAD 3 = no loads (math on whatever is in shared memory)
//   DEC_MATH   = run QK^T / softmax / PV (false = loads only)
//   DEC_EVICT  = L2 evict_first policy on decode's TMA loads (DEC_LOAD 1, 2)
// // v4 header follows:
//
// v4 additions (diagnostic build):
//   * per block: start time, end time of each prefill consumer warpgroup, end time of each decode warp
//     (%globaltimer, ns) -> DecodeDesc::ts_cta[block * 16 + slot]
//       slot 0 = block start, 1/2 = prefill consumer wg 1/2 done, 4..7 = decode warp 0..3 done
//   * per decode tile: finish time and block -> DecodeDesc::ts_tile[2 * tile + {0, 1}]
//   * DEC_MODE (set by the python probe): 0 = real decode, 1 = loads only (cp.async stream, no math),
//     2 = math only (ldmatrix + mma + softmax on whatever is in shared memory, no global K/V loads).
//     modes 1 and 2 produce garbage decode output; they only measure which half of decode contends with prefill.
//
// v2 (CUDA cores) needed ~140 instructions per K/V row per warp (BF16->FP32 unpacking, scalar FMAs, address
// math) and measured ~467 cycles/row; streaming at ~2.8 TB/s allows ~176. v3 moves the math to tensor cores:
// ~11 instructions per row.
//
// runs in warpgroup 3 (4 warps, <= 88 regs/thread). each warp is fully independent: it takes its own work
// tiles (request r, kv head h, 512-token chunk) from a global atomic counter and streams K/V through its own
// 3-stage cp.async ring (16 rows per stage). no barriers between warps.
//
// per 16 K/V rows a warp does (GQA group of 4 query heads padded to the 16-row MMA tile):
//   S[16 x 16] = Q[16 x 128] * K^T      16 x mma.m16n8k16 (Q in registers, K via ldmatrix)
//   online softmax on S (only rows 0..3 are real; 2 shuffles per 16 rows)
//   O[16 x 128] += P[16 x 16] * V        16 x mma.m16n8k16 (P straight from S's registers, V via ldmatrix.trans)
// only rows 0..3 of O are real, so the padding half of every accumulator goes to two scratch registers and O
// costs 32 registers per thread. shared memory rows are XOR-swizzled so ldmatrix has no bank conflicts.
// split-KV partials across chunks are merged by the last chunk to finish (same as v1/v2).
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace flashinfer {
namespace fused {

// field order must match the int64 descriptor built in python (all fields are 8 bytes)
struct DecodeDesc {
  const __nv_bfloat16* q;
  __nv_bfloat16* o;
  const __nv_bfloat16* k;
  const __nv_bfloat16* v;
  const int* kv_indptr;
  const int* kv_indices;
  const int* kv_len;
  const int* rc_req;
  const int* rc_chunk;
  const int* req_nchunks;
  const int* req_rc_base;
  float* part_o;   // [num_rc * num_kv_heads, 4, 128]
  float* part_ml;  // [num_rc * num_kv_heads, 4, 2]
  int* sem;
  int* tile_counter;
  long long num_tiles;
  long long chunk;  // 512: one page index per lane for page_size 16
  long long page_size;
  long long page_stride;
  long long tok_stride;
  long long head_stride;
  long long num_kv_heads;
  long long num_qo_heads;
  long long* ts_cta;   // [num_blocks * 16] or nullptr
  long long* ts_tile;  // [num_tiles * 2] or nullptr
  const void* tmap_k;  // CUtensorMap (128 B, global memory) for DEC_LOAD 2, else nullptr
  const void* tmap_v;
  const int* tok_row;  // [num decode requests] token row of each decode request in q and o, or nullptr (= r)
};

constexpr int DEC_WARPS = 4;
constexpr int BLK = 16;                          // K/V rows per stage (one MMA k-tile)
constexpr int DEC_STAGES = 3;
constexpr int DEC_LOAD = 2;      // replaced by the probe
constexpr bool DEC_MATH = true;  // replaced by the probe
constexpr bool DEC_EVICT = true;  // replaced by the probe
constexpr bool DEC_MATH_T = true;  // replaced by the probe: transposed (swapAB) decode math
constexpr bool DEC_SKIP_LOADS = false;  // replaced by the probe: no K/V loads (math-only cost probe)
static_assert(!DEC_MATH_T || DEC_LOAD == 2, "transposed math is written for the TMA tensor (128 B swizzle) layout");
constexpr bool LOADS_ONLY = !DEC_MATH;
constexpr bool BULK = DEC_LOAD == 1 || DEC_LOAD == 2;
constexpr int ROW_BYTES = 256;                   // 128 bf16
constexpr int ROW_PITCH = DEC_LOAD == 1 ? 272 : 256;  // bulk row copies: pad rows so ldmatrix is conflict-free
constexpr int KV_TILE = BLK * ROW_PITCH;              // one K (or V) tile of 16 rows
constexpr int STAGE_BYTES = 2 * KV_TILE;              // K then V
constexpr int WARP_BYTES = STAGE_BYTES * DEC_STAGES;
constexpr int DEC_SCRATCH = 256;
constexpr int Q_BYTES = 8 * ROW_BYTES;           // per warp: Q rows 0..3 (+ 4 zero rows), swizzled
constexpr int MBAR_BYTES = 128;  // DEC_WARPS * DEC_STAGES mbarriers (8 B each) for the TMA modes
constexpr int DEC_SMEM = DEC_WARPS * (WARP_BYTES + Q_BYTES) + DEC_SCRATCH + MBAR_BYTES + 1024;  // +1024: align
constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;

template <typename T>
__device__ __forceinline__ T vld(const T& field) {
  return *reinterpret_cast<const volatile T*>(&field);
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ int block_linear() {
  return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}
// called by thread 0 of each prefill consumer warpgroup (wg 1, 2) after its last output store
__device__ __forceinline__ void mark_prefill_end(const DecodeDesc* gdesc, int wg) {
  if (gdesc == nullptr) return;
  long long* ts = *reinterpret_cast<long long* const volatile*>(&gdesc->ts_cta);
  if (ts != nullptr) ts[block_linear() * 16 + wg] = gtimer();
}
__device__ __forceinline__ void dec_bar() { asm volatile("bar.sync 15, 128;\n" ::: "memory"); }

// 16-byte async copy; src_bytes = 0 zero-fills (rows past the end of the sequence)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// ---- TMA bulk copy + mbarrier (modes 3, 4) ----
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_arrive(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar,
                                              uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
// 4-D tensor map: coordinates (dim, token in page, kv head, page); box (64, 16, 1, 1) = one 16 x 64 half tile
__device__ __forceinline__ void tma4d(uint32_t dst, const void* tmap, int c0, int c1, int c2, int c3, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], "
      "[%1, {%2, %3, %4, %5}], [%6];\n" ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void tma4d_hint(uint32_t dst, const void* tmap, int c0, int c1, int c2, int c3,
                                           uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
      "[%1, {%2, %3, %4, %5}], [%6], %7;\n" ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar),
      "l"(policy) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// D[rows 0..7] += A * B with A rows 8..15 = 0; the rows 8..15 half of D is written to scratch and discarded
__device__ __forceinline__ void mma_half(float& d0, float& d1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  float j2, j3;
  asm volatile(
      "{\n .reg .f32 z;\n mov.f32 z, 0f00000000;\n"
      " mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%6,%5,%6}, {%7,%8}, "
      "{%0,%1,z,z};\n}\n"
      : "+f"(d0), "+f"(d1), "=f"(j2), "=f"(j3)
      : "r"(a0), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_full(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movm_trans(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
// 128 B-swizzled [16 rows x 128 dims] TMA tile (two 64-dim halves of 2048 B): address of 16 B chunk ch of row r
__device__ __forceinline__ uint32_t sw128(uint32_t tile, int r, int ch) {
  return tile + (uint32_t)((ch >> 3) * 2048 + r * 128 + (((ch & 7) ^ (r & 7)) << 4));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// shared address of 16-byte chunk c of row `row` in a [BLK x 256 B] tile, XOR-swizzled by row
__device__ __forceinline__ uint32_t swz(uint32_t tile, int row, int c) {
  return tile + row * ROW_BYTES + ((c ^ (row & 7)) << 4);
}

// whole decode warpgroup (128 threads, tid 0..127) calls this; warps then run independently
__device__ __forceinline__ void decode_warpgroup(const DecodeDesc* gdesc, char* smem, int tid) {
  if (gdesc == nullptr) return;
  const long long t_start = gtimer();
  {  // 1024-byte align the decode region (TMA 128 B swizzle needs it; harmless otherwise)
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    smem += (1024u - (a & 1023u)) & 1023u;
  }
  DecodeDesc* sdesc = reinterpret_cast<DecodeDesc*>(smem + DEC_WARPS * (WARP_BYTES + Q_BYTES));
  static_assert(sizeof(DecodeDesc) <= DEC_SCRATCH, "descriptor");
  if (tid < (int)(sizeof(DecodeDesc) / 8)) {
    reinterpret_cast<long long*>(sdesc)[tid] = __ldg(reinterpret_cast<const long long*>(gdesc) + tid);
  }
  dec_bar();  // the only warpgroup-wide sync
  const DecodeDesc& d = *sdesc;
  const int warp = tid >> 5, lane = tid & 31;
  if (tid == 0 && vld(d.ts_cta) != nullptr) vld(d.ts_cta)[block_linear() * 16] = t_start;
  auto mark_warp_end = [&]() {
    if (lane == 0 && vld(d.ts_cta) != nullptr) vld(d.ts_cta)[block_linear() * 16 + 4 + warp] = gtimer();
  };
  if (vld(d.num_tiles) == 0) {
    mark_warp_end();
    return;
  }

  const int g = lane >> 2, t = lane & 3;  // MMA fragment coordinates: row g (query head if < 4), column pair t
  // TMA modes: one mbarrier per (warp, stage); gblk counts this warp's blocks across tiles for the phase bit
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(
      smem + DEC_WARPS * (WARP_BYTES + Q_BYTES) + DEC_SCRATCH)) + warp * DEC_STAGES * 8;
  uint32_t gblk = 0;
  uint64_t l2pol = 0;
  if constexpr (BULK) {
    if (lane == 0) {
#pragma unroll
      for (int st = 0; st < DEC_STAGES; ++st) mbar_init(mbar0 + st * 8, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
    if constexpr (DEC_EVICT) l2pol = evict_first_policy();
    if constexpr (DEC_LOAD == 2) {
      // tensor maps were written to global memory by a host copy before launch: acquire them for the tensormap
      // proxy before the first cp.async.bulk.tensor uses them (CUDA guide pattern for global-memory tensor maps)
      if (lane == 0) {
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;\n" ::"l"(vld(d.tmap_k)) : "memory");
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;\n" ::"l"(vld(d.tmap_v)) : "memory");
      }
      __syncwarp();
    }
  }
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem + warp * WARP_BYTES));
  if constexpr (DEC_SKIP_LOADS) {  // math-only: fill this warp's K/V stages once with finite values (bf16 0.0625)
    for (int off = lane * 16; off < WARP_BYTES; off += 32 * 16) {
      asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" ::"r"(wbase + off), "r"(0x3D803D80u) : "memory");
    }
    __syncwarp();
  }
  const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem + DEC_WARPS * WARP_BYTES + warp * Q_BYTES));
  const int nkvh = (int)vld(d.num_kv_heads);

  while (true) {
    int tile = 0;
    if (lane == 0) tile = atomicAdd(vld(d.tile_counter), 1);
    tile = __shfl_sync(0xffffffffu, tile, 0);
    if (tile >= (int)vld(d.num_tiles)) {
      mark_warp_end();
      break;
    }
    const int rc = tile / nkvh, h = tile % nkvh;
    const int r = __ldg(vld(d.rc_req) + rc), c = __ldg(vld(d.rc_chunk) + rc);
    const long long row = vld(d.tok_row) != nullptr ? (long long)__ldg(vld(d.tok_row) + r) : (long long)r;
    const int len = __ldg(vld(d.kv_len) + r);
    const int row0 = c * (int)vld(d.chunk);
    const int nrows = min(row0 + (int)vld(d.chunk), len) - row0;
    // page ids of this chunk: lane i holds page i (chunk / page_size <= 32)
    const int ps = (int)vld(d.page_size);
    const int npg = (nrows + ps - 1) / ps;
    const int my_page = lane < npg ? __ldg(vld(d.kv_indices) + __ldg(vld(d.kv_indptr) + r) + row0 / ps + lane) : 0;
    const long long hoff = (long long)h * vld(d.head_stride);

    // Q tile in shared memory: rows 0..3 = the 4 query heads of this kv head, rows 4..7 = 0 (A rows 8..15 are
    // implicit zeros in mma_half). lane copies 16-byte chunks: 8 rows x 16 chunks = 128 chunks, 4 per lane.
    {
      const __nv_bfloat16* qsrc = vld(d.q) + (row * vld(d.num_qo_heads) + h * 4) * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = lane + 32 * it;
        const int row = idx >> 4, cc = idx & 15;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row < 4) val = __ldg(reinterpret_cast<const uint4*>(qsrc + row * 128 + cc * 8));
        const uint32_t dst = swz(qbase, row, cc);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(dst), "r"(val.x), "r"(val.y), "r"(val.z),
                     "r"(val.w) : "memory");
      }
      __syncwarp();
    }
    float o[16][2];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = 0.f;
    float m = -INFINITY, l = 0.f;
    float m1 = -INFINITY, l1 = 0.f;  // transposed math: second head of this lane (m, l = first)

    const int nblk = (nrows + BLK - 1) / BLK;
    // issue one 16-row stage. page_size == BLK == 16 (checked in python), so stage b is exactly page b of the
    // chunk. lane copies 16-byte chunk (lane & 15) of rows (lane >> 4) + 2 * it, for K and V.
    const __nv_bfloat16* kbase = vld(d.k) + hoff + (lane & 15) * 8;
    const __nv_bfloat16* vbase = vld(d.v) + hoff + (lane & 15) * 8;
    const uint32_t pstride = (uint32_t)vld(d.page_stride), tstride = (uint32_t)vld(d.tok_stride);
    auto issue = [&](int b) {
      const uint32_t st = wbase + (b % DEC_STAGES) * STAGE_BYTES;
      const uint32_t pg_off = (uint32_t)__shfl_sync(0xffffffffu, my_page, b & 31) * pstride;
      const int cc = lane & 15;
#pragma unroll 2
      for (int it = 0; it < 8; ++it) {
        const int row = (lane >> 4) + 2 * it;
        const int ok = b * BLK + row < nrows ? 16 : 0;
        const uint32_t off = ok ? pg_off + (uint32_t)row * tstride : 0u;
        const uint32_t dst = st + row * ROW_BYTES + ((cc ^ (row & 7)) << 4);
        cp_async16(dst, kbase + off, ok);
        cp_async16(dst + BLK * ROW_BYTES, vbase + off, ok);
      }
    };
    // TMA paths. every stage is one whole 16-row page (page_size == BLK, checked in python), so the copy is always
    // 2 x 16 rows; rows past nrows inside the page are real cache rows and get softmax weight 0.
    //   DEC_LOAD 1: lanes 0..15 copy K rows 0..15, lanes 16..31 V rows 0..15 (one 256 B row each, 272 B pitch)
    //   DEC_LOAD 2: lane 0 issues 4 tensor copies (K/V x two 64-column halves), 128 B swizzle
    auto issue_bulk = [&](int b) {
      const uint32_t gi = gblk + (uint32_t)b;
      const uint32_t stg = gi % DEC_STAGES;
      const uint32_t st = wbase + stg * STAGE_BYTES;
      const uint32_t bar = mbar0 + stg * 8;
      const int page = __shfl_sync(0xffffffffu, my_page, b & 31);
      if constexpr (DEC_LOAD == 2) {
        if (lane == 0) {
          fence_proxy_async();  // generic-proxy reads of this stage (previous use) before the async-proxy write
          mbar_expect_arrive(bar, (uint32_t)STAGE_BYTES);
          const void* tk = vld(d.tmap_k);
          const void* tv = vld(d.tmap_v);
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            if constexpr (DEC_EVICT) {
              tma4d_hint(st + half * 2048, tk, half * 64, 0, h, page, bar, l2pol);
              tma4d_hint(st + KV_TILE + half * 2048, tv, half * 64, 0, h, page, bar, l2pol);
            } else {
              tma4d(st + half * 2048, tk, half * 64, 0, h, page, bar);
              tma4d(st + KV_TILE + half * 2048, tv, half * 64, 0, h, page, bar);
            }
          }
        }
      } else {
        if (lane == 0) mbar_expect_arrive(bar, (uint32_t)(2 * BLK * ROW_BYTES));
        fence_proxy_async();
        __syncwarp();
        const int row = lane & 15;
        const long long off = (long long)page * pstride + (long long)row * tstride;
        const __nv_bfloat16* src = (lane < 16 ? vld(d.k) : vld(d.v)) + hoff + off;
        const uint32_t dst = st + (lane < 16 ? 0u : (uint32_t)KV_TILE) + row * ROW_PITCH;
        if constexpr (DEC_EVICT) {
          bulk_g2s_hint(dst, src, ROW_BYTES, bar, l2pol);
        } else {
          bulk_g2s(dst, src, ROW_BYTES, bar);
        }
      }
    };
#pragma unroll
    for (int b = 0; b < DEC_STAGES - 1; ++b) {
      if constexpr (BULK) {
        if constexpr (!DEC_SKIP_LOADS) {
          if (b < nblk) issue_bulk(b);
        }
      } else {
        if constexpr (DEC_LOAD == 0) {
          if (b < nblk) issue(b);
        }
        cp_commit();
      }
    }
    // per-lane ldmatrix offsets (swizzle folded in): address = tile + (lane_off ^ step_bits)
    const int x7 = lane & 7, mtx = lane >> 3;
    const uint32_t koff = x7 * ROW_BYTES + ((mtx ^ x7) << 4);                         // Q and K tiles
    const uint32_t voff = (((mtx & 1) << 3) + x7) * ROW_BYTES + (((mtx >> 1) ^ x7) << 4);  // V tile (trans)
    for (int b = 0; b < nblk; ++b) {
      if constexpr (BULK) {
        // the stage refilled here was consumed in iteration b - 1, which ended with __syncwarp
        if constexpr (!DEC_SKIP_LOADS) {
          if (b + DEC_STAGES - 1 < nblk) issue_bulk(b + DEC_STAGES - 1);
          const uint32_t gi = gblk + (uint32_t)b;
          mbar_wait(mbar0 + (gi % DEC_STAGES) * 8, (gi / DEC_STAGES) & 1u);
        }
      } else {
        if constexpr (DEC_LOAD == 0) {
          if (b + DEC_STAGES - 1 < nblk) issue(b + DEC_STAGES - 1);
        }
        cp_commit();
        cp_wait<DEC_STAGES - 1>();
      }
      __syncwarp();
      if constexpr (!LOADS_ONLY && !DEC_MATH_T) {
      const uint32_t stg_m = BULK ? (gblk + (uint32_t)b) % DEC_STAGES : (uint32_t)(b % DEC_STAGES);
      const uint32_t ks_t = wbase + stg_m * STAGE_BYTES;
      const uint32_t vs_t = ks_t + KV_TILE;
      // ldmatrix row addresses: logical K row nt*8 + x7, 16 B chunk 4*kp + mtx; V row ((mtx&1)<<3) + x7, chunk
      // 2*np + (mtx>>1). each layout places (row, chunk) differently.
      auto kaddr = [&](int nt, int kp) -> uint32_t {
        if constexpr (DEC_LOAD == 1) {
          return ks_t + (nt * 8 + x7) * ROW_PITCH + ((mtx + 4 * kp) << 4);
        } else if constexpr (DEC_LOAD == 2) {
          const int c = mtx + 4 * kp;
          return ks_t + (c >> 3) * 2048 + (nt * 8 + x7) * 128 + (((c & 7) ^ x7) << 4);
        } else {
          return ks_t + nt * 8 * ROW_BYTES + (koff ^ (kp << 6));
        }
      };
      auto vaddr = [&](int np) -> uint32_t {
        if constexpr (DEC_LOAD == 1) {
          return vs_t + (((mtx & 1) << 3) + x7) * ROW_PITCH + (((mtx >> 1) + 2 * np) << 4);
        } else if constexpr (DEC_LOAD == 2) {
          const int c = (mtx >> 1) + 2 * np;
          return vs_t + (c >> 3) * 2048 + (((mtx & 1) << 3) + x7) * 128 + (((c & 7) ^ x7) << 4);
        } else {
          return vs_t + (voff ^ (np << 5));
        }
      };

      // S = Q K^T: per k-pair one ldmatrix of Q (a0/a2 for 2 k-steps), one of K per n-tile
      float s[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 1
      for (int kp = 0; kp < 4; ++kp) {
        uint32_t q0, q1, q2, q3;
        ldsm_x4(qbase + (koff ^ (kp << 6)), q0, q1, q2, q3);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t b0, b1, b2, b3;
          ldsm_x4(kaddr(nt, kp), b0, b1, b2, b3);
          mma_half(s[nt][0], s[nt][1], q0, q1, b0, b1);
          mma_half(s[nt][0], s[nt][1], q2, q3, b2, b3);
        }
      }
      // online softmax over this block (row g; kv columns nt*8 + 2t + {0,1})
      float x[4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kv = b * BLK + nt * 8 + 2 * t + e;
          x[nt * 2 + e] = kv < nrows ? s[nt][e] * SCALE_LOG2 : -INFINITY;
        }
      }
      float bm = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      const float mn = fmaxf(m, bm);
      const float alpha = exp2f(m - mn);
#pragma unroll
      for (int e = 0; e < 4; ++e) x[e] = exp2f(x[e] - mn);
      l = l * alpha + (x[0] + x[1]) + (x[2] + x[3]);
      m = mn;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[j][0] *= alpha;
        o[j][1] *= alpha;
      }
      const uint32_t pa0 = pack_bf16(x[0], x[1]), pa2 = pack_bf16(x[2], x[3]);
      // O += P V: 16 n-tiles of 8 dims; one ldmatrix.trans x4 gives B fragments for two n-tiles
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4_t(vaddr(np), b0, b1, b2, b3);
        mma_half(o[2 * np][0], o[2 * np][1], pa0, pa2, b0, b1);
        mma_half(o[2 * np + 1][0], o[2 * np + 1][1], pa0, pa2, b2, b3);
      }
      }  // !LOADS_ONLY && !DEC_MATH_T
      if constexpr (!LOADS_ONLY && DEC_MATH_T) {
        const uint32_t ks_t = wbase + ((gblk + (uint32_t)b) % DEC_STAGES) * STAGE_BYTES;
        const uint32_t vs_t = ks_t + KV_TILE;
        // S^T[token][head] = K Q^T. A = K (16 tokens x 16 dims per k-step): ldmatrix x4, matrix mtx = token rows
        // (mtx & 1) * 8 + x7, chunk c + (mtx >> 1). B = Q^T: the same Q ldmatrix as the old path (rows = heads).
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;  // (token g, head 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)
#pragma unroll 1
        for (int kp = 0; kp < 4; ++kp) {
          uint32_t q0, q1, q2, q3;
          ldsm_x4(qbase + (koff ^ (kp << 6)), q0, q1, q2, q3);
          uint32_t a0, a1, a2, a3;
          ldsm_x4(sw128(ks_t, ((mtx & 1) << 3) + x7, 4 * kp + (mtx >> 1)), a0, a1, a2, a3);
          mma_full(s0, s1, s2, s3, a0, a1, a2, a3, q0, q1);
          ldsm_x4(sw128(ks_t, ((mtx & 1) << 3) + x7, 4 * kp + 2 + (mtx >> 1)), a0, a1, a2, a3);
          mma_full(s0, s1, s2, s3, a0, a1, a2, a3, q2, q3);
        }
        // online softmax per head (column): this lane holds heads 2t, 2t+1 for tokens g and g+8; the other 7
        // tokens of each half sit in lanes with the same t (xor 4, 8, 16). heads 4..7 (t >= 2) are padding.
        const int kv0 = b * BLK + g;
        const float x0 = kv0 < nrows ? s0 * SCALE_LOG2 : -INFINITY;
        const float x1 = kv0 < nrows ? s1 * SCALE_LOG2 : -INFINITY;
        const float x2 = kv0 + 8 < nrows ? s2 * SCALE_LOG2 : -INFINITY;
        const float x3 = kv0 + 8 < nrows ? s3 * SCALE_LOG2 : -INFINITY;
        float bm0 = fmaxf(x0, x2), bm1 = fmaxf(x1, x3);
#pragma unroll
        for (int sh = 4; sh <= 16; sh <<= 1) {
          bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, sh));
          bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, sh));
        }
        const float mn0 = fmaxf(m, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = exp2f(m - mn0), al1 = exp2f(m1 - mn1);
        const float p0 = exp2f(x0 - mn0), p1 = exp2f(x1 - mn1), p2 = exp2f(x2 - mn0), p3 = exp2f(x3 - mn1);
        l = l * al0 + (p0 + p2);
        l1 = l1 * al1 + (p1 + p3);
        m = mn0;
        m1 = mn1;
        // P^T to B-operand layout: (token g, heads 2t..2t+1) pairs -> movmatrix.trans -> (head g, tokens 2t..2t+1)
        const uint32_t pb0 = movm_trans(pack_bf16(p0, p1));  // tokens 0..7
        const uint32_t pb1 = movm_trans(pack_bf16(p2, p3));  // tokens 8..15
        // O^T[dim][head] += V^T P^T, 8 m-tiles of 16 dims. A = V^T: ldmatrix.trans x4, matrix mtx = token rows
        // (mtx >> 1) * 8 + x7, chunk 2 * mt + (mtx & 1). o[2mt][0..1] = (dim 16mt+g, heads 2t, 2t+1),
        // o[2mt+1][0..1] = (dim 16mt+g+8, heads 2t, 2t+1).
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          o[2 * mt][0] *= al0;
          o[2 * mt][1] *= al1;
          o[2 * mt + 1][0] *= al0;
          o[2 * mt + 1][1] *= al1;
          uint32_t a0, a1, a2, a3;
          ldsm_x4_t(sw128(vs_t, ((mtx >> 1) << 3) + x7, 2 * mt + (mtx & 1)), a0, a1, a2, a3);
          mma_full(o[2 * mt][0], o[2 * mt][1], o[2 * mt + 1][0], o[2 * mt + 1][1], a0, a1, a2, a3, pb0, pb1);
        }
      }  // !LOADS_ONLY && DEC_MATH_T
      __syncwarp();  // all lanes are done reading this stage before it is refilled
    }
    gblk += (uint32_t)nblk;
    cp_wait<0>();
    if constexpr (LOADS_ONLY) {  // loads-only: no softmax state exists, so skip the whole split-KV merge
      if (lane == 0 && vld(d.ts_tile) != nullptr) {
        long long* tt = vld(d.ts_tile) + 2 * (long long)tile;
        tt[0] = gtimer();
        tt[1] = block_linear();
      }
      continue;
    }

    if constexpr (!DEC_MATH_T) {
    // finish row g: full row sum over the 4 lanes of the row
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int nch = __ldg(vld(d.req_nchunks) + r);
    const int qo_head = h * 4 + (g & 3);
    __nv_bfloat16* out = vld(d.o) + (row * vld(d.num_qo_heads) + qo_head) * 128 + 2 * t;
    if (nch == 1) {
      if (g < 4) {
        const float inv = 1.f / l;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          *reinterpret_cast<__nv_bfloat162*>(out + 8 * j) = __floats2bfloat162_rn(o[j][0] * inv, o[j][1] * inv);
        }
      }
    } else {
      if (g < 4) {
        float* po = vld(d.part_o) + ((long long)tile * 4 + g) * 128 + 2 * t;
#pragma unroll
        for (int j = 0; j < 16; ++j) __stcg(reinterpret_cast<float2*>(po + 8 * j), make_float2(o[j][0], o[j][1]));
        if (t == 0) __stcg(reinterpret_cast<float2*>(vld(d.part_ml) + ((long long)tile * 4 + g) * 2), make_float2(m, l));
      }
      __threadfence();
      __syncwarp();
      int prev = 0;
      if (lane == 0) prev = atomicAdd(vld(d.sem) + r * nkvh + h, 1);
      prev = __shfl_sync(0xffffffffu, prev, 0);
      if (prev == nch - 1 && g < 4) {  // last chunk of (r, h): merge all chunks for row g
        __threadfence();
        const int base = __ldg(vld(d.req_rc_base) + r);
        float GM = -INFINITY;
        for (int cc = 0; cc < nch; ++cc) {
          const int tt = (base + cc) * nkvh + h;
          GM = fmaxf(GM, __ldcg(vld(d.part_ml) + ((long long)tt * 4 + g) * 2));
        }
        float GL = 0.f, go[16][2];
#pragma unroll
        for (int j = 0; j < 16; ++j) go[j][0] = go[j][1] = 0.f;
        for (int cc = 0; cc < nch; ++cc) {
          const int tt = (base + cc) * nkvh + h;
          const float2 ml = __ldcg(reinterpret_cast<const float2*>(vld(d.part_ml) + ((long long)tt * 4 + g) * 2));
          const float f = exp2f(ml.x - GM);
          GL += ml.y * f;
          const float* pp = vld(d.part_o) + ((long long)tt * 4 + g) * 128 + 2 * t;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float2 v2 = __ldcg(reinterpret_cast<const float2*>(pp + 8 * j));
            go[j][0] += v2.x * f;
            go[j][1] += v2.y * f;
          }
        }
        const float inv = 1.f / GL;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          *reinterpret_cast<__nv_bfloat162*>(out + 8 * j) = __floats2bfloat162_rn(go[j][0] * inv, go[j][1] * inv);
        }
      }
    }
    } else {
      // transposed finish: lane (g, t) holds heads 2t, 2t+1 (real if t < 2) at dims 16mt+g and 16mt+g+8
#pragma unroll
      for (int sh = 4; sh <= 16; sh <<= 1) {
        l += __shfl_xor_sync(0xffffffffu, l, sh);
        l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
      }
      const int nch = __ldg(vld(d.req_nchunks) + r);
      const int hd0 = 2 * t;  // first head of this lane within the group of 4
      __nv_bfloat16* out = vld(d.o) + (row * vld(d.num_qo_heads) + h * 4 + hd0) * 128 + g;
      if (nch == 1) {
        if (t < 2) {
          const float i0 = 1.f / l, i1 = 1.f / l1;
#pragma unroll
          for (int mt = 0; mt < 8; ++mt) {
            out[16 * mt] = __float2bfloat16_rn(o[2 * mt][0] * i0);
            out[128 + 16 * mt] = __float2bfloat16_rn(o[2 * mt][1] * i1);
            out[16 * mt + 8] = __float2bfloat16_rn(o[2 * mt + 1][0] * i0);
            out[128 + 16 * mt + 8] = __float2bfloat16_rn(o[2 * mt + 1][1] * i1);
          }
        }
      } else {
        if (t < 2) {
          float* po = vld(d.part_o) + ((long long)tile * 4 + hd0) * 128 + g;
#pragma unroll
          for (int mt = 0; mt < 8; ++mt) {
            __stcg(po + 16 * mt, o[2 * mt][0]);
            __stcg(po + 128 + 16 * mt, o[2 * mt][1]);
            __stcg(po + 16 * mt + 8, o[2 * mt + 1][0]);
            __stcg(po + 128 + 16 * mt + 8, o[2 * mt + 1][1]);
          }
          if (g == 0) {
            __stcg(reinterpret_cast<float2*>(vld(d.part_ml) + ((long long)tile * 4 + hd0) * 2), make_float2(m, l));
            __stcg(reinterpret_cast<float2*>(vld(d.part_ml) + ((long long)tile * 4 + hd0 + 1) * 2), make_float2(m1, l1));
          }
        }
        __threadfence();
        __syncwarp();
        int prev = 0;
        if (lane == 0) prev = atomicAdd(vld(d.sem) + r * nkvh + h, 1);
        prev = __shfl_sync(0xffffffffu, prev, 0);
        if (prev == nch - 1 && t < 2) {  // last chunk of (r, h): merge all chunks for heads hd0, hd0 + 1
          __threadfence();
          const int base = __ldg(vld(d.req_rc_base) + r);
          float G0 = -INFINITY, G1 = -INFINITY;
          for (int cc = 0; cc < nch; ++cc) {
            const long long tt = (long long)(base + cc) * nkvh + h;
            G0 = fmaxf(G0, __ldcg(vld(d.part_ml) + (tt * 4 + hd0) * 2));
            G1 = fmaxf(G1, __ldcg(vld(d.part_ml) + (tt * 4 + hd0 + 1) * 2));
          }
          float L0 = 0.f, L1 = 0.f, go[16][2];
#pragma unroll
          for (int j = 0; j < 16; ++j) go[j][0] = go[j][1] = 0.f;
          for (int cc = 0; cc < nch; ++cc) {
            const long long tt = (long long)(base + cc) * nkvh + h;
            const float2 ml0 = __ldcg(reinterpret_cast<const float2*>(vld(d.part_ml) + (tt * 4 + hd0) * 2));
            const float2 ml1 = __ldcg(reinterpret_cast<const float2*>(vld(d.part_ml) + (tt * 4 + hd0 + 1) * 2));
            const float f0 = exp2f(ml0.x - G0), f1 = exp2f(ml1.x - G1);
            L0 += ml0.y * f0;
            L1 += ml1.y * f1;
            const float* pp = vld(d.part_o) + (tt * 4 + hd0) * 128 + g;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
              go[2 * mt][0] += __ldcg(pp + 16 * mt) * f0;
              go[2 * mt][1] += __ldcg(pp + 128 + 16 * mt) * f1;
              go[2 * mt + 1][0] += __ldcg(pp + 16 * mt + 8) * f0;
              go[2 * mt + 1][1] += __ldcg(pp + 128 + 16 * mt + 8) * f1;
            }
          }
          const float i0 = 1.f / L0, i1 = 1.f / L1;
#pragma unroll
          for (int mt = 0; mt < 8; ++mt) {
            out[16 * mt] = __float2bfloat16_rn(go[2 * mt][0] * i0);
            out[128 + 16 * mt] = __float2bfloat16_rn(go[2 * mt][1] * i1);
            out[16 * mt + 8] = __float2bfloat16_rn(go[2 * mt + 1][0] * i0);
            out[128 + 16 * mt + 8] = __float2bfloat16_rn(go[2 * mt + 1][1] * i1);
          }
        }
      }
    }
    if (lane == 0 && vld(d.ts_tile) != nullptr) {
      long long* tt = vld(d.ts_tile) + 2 * (long long)tile;
      tt[0] = gtimer();
      tt[1] = block_linear();
    }
  }
}

}  // namespace fused
}  // namespace flashinfer
