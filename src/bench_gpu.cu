#include <benchmark/benchmark.h>
#include <stdio.h>
#include <stdlib.h>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <fss/dpf.cuh>
#include <fss/dcf.cuh>
#include <fss/vdpf.cuh>
#include <fss/half_tree_dpf.cuh>
#include <fss/half_tree_grotto_dcf.cuh>
#include <fss/grotto_dcf.cuh>
#include <fss/packed_half_tree_dpf.cuh>
#include <fss/group/bytes.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/chacha.cuh>
#include <fss/prg/aes128_mmo_soft.cuh>
#include <fss/hash/blake3.cuh>
#include "core_api_test_helpers.cuh"
#include "benchmark_work.h"

constexpr int kNumKeys = 1 << 20;
constexpr int kThreadsPerBlock = 256;
constexpr int kNumBlocks = (kNumKeys + kThreadsPerBlock - 1) / kThreadsPerBlock;

using BytesGroup = fss::group::Bytes;
using UintGroup = fss::group::Uint<uint64_t>;


// Host-visible initializer shared with the device constant, so outside-timer
// checks construct Blake3 with exactly the IVs the kernels use.
constexpr int4 kBlake3IvInit[2] = {
    {0x11223344, 0x55667788, static_cast<int>(0x99aabbccu), static_cast<int>(0xddeeff00u)},
    {0x00112233, 0x44556677, static_cast<int>(0x8899aabbu), static_cast<int>(0xccddeeffu)},
};

__constant__ int4 kBlake3Iv[2] = {kBlake3IvInit[0], kBlake3IvInit[1]};

const int4 kHalfTreeHashKeyHost = {0x12345678, static_cast<int>(0x9abcdef0u), 0x0fedcba9, static_cast<int>(0x87654321u)};

__constant__ uint8_t kAesSoftKeys[2][16] = {
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
    {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1},
};

#define CUDA_CHECK(x) \
  do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
      fprintf(stderr, "cuda error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(1); \
    } \
  } while (0)

// Gen is deterministic in its (seeds, alpha, beta) inputs, so checking one
// launch's statuses outside timing covers every iteration over the fixed
// fixture.
static void CheckGenStatuses(const char *row, const int *d_statuses) {
  std::vector<int> statuses(kNumKeys);
  CUDA_CHECK(cudaMemcpy(statuses.data(), d_statuses, sizeof(int) * kNumKeys, cudaMemcpyDeviceToHost));
  for (int i = 0; i < kNumKeys; ++i) {
    if (statuses[i] != 0) {
      fprintf(stderr, "%s: key %d gen failed with status %d\n", row, i, statuses[i]);
      exit(1);
    }
  }
}

template <typename Fn>
static void RunTimedKernel(benchmark::State &state, Fn &&fn) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  fss_bench::HostWallTimer wall;

  for (auto _ : state) {
    wall.Start();
    CUDA_CHECK(cudaEventRecord(start));
    std::forward<Fn>(fn)();
    CUDA_CHECK(cudaPeekAtLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    wall.Stop();
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    state.SetIterationTime(ms / 1000.0);
  }
  wall.Report(state);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

// --- DPF Kernels (ChaCha<2>) ---

template <int in_bits, typename Group>
__global__ void DpfGenKernel(int4 *cws, uint *trs, const int4 *seeds,
    const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint> dpf{prg};

  fss_test::ComponentKey<fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>, uint> k0, k1;
  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid]);
  for (int i = 0; i <= in_bits; ++i) cws[tid * (in_bits + 1) + i] = k0.cws[i];
  trs[tid] = k0.tr;
}

template <int in_bits, typename Group>
__global__ void DpfEvalKernel(int4 *ys, bool party, const int4 *seeds,
    const int4 *cws, const uint *trs, const uint *xs) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint> dpf{prg};

  fss_test::ComponentKey<fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>, uint> key;
  key.s0 = seeds[tid];
  for (int i = 0; i <= in_bits; ++i) key.cws[i] = cws[tid * (in_bits + 1) + i];
  key.tr = trs[tid];
  ys[tid] = fss_test::EvalKey(dpf, party, key, xs[tid]);
}

// Split-form variant for the level-major point benchmark: one Gen() call writes
// layer i of key k at cws[i * kNumKeys + k] and the packed right-control bits in
// trs[k], which is the layout the point launcher reads.
template <int in_bits, typename Group>
__global__ void DpfGenSplitKernel(int4 *cws, uint *trs, const int4 *seeds, const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint> dpf{prg};

  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  dpf.Gen(cuda::std::span<int4>(cws + tid, static_cast<size_t>(in_bits) * kNumKeys + 1), trs[tid],
      cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid], kNumKeys);
}

// --- DPF Kernels (Aes128Soft<2>) ---

template <int in_bits, typename Group>
__global__ void DpfGenKernelAes(int4 *cws, uint *trs,
    const int4 *seeds, const uint *alphas, const int4 *betas) {
  __shared__ uint32_t s_te0[256];
  __shared__ uint8_t s_sbox[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s_te0[i] = fss::prg::aes_detail::ComputeTe0(static_cast<uint8_t>(i));
    s_sbox[i] = fss::prg::aes_detail::Sbox(static_cast<uint8_t>(i));
  }
  __syncthreads();

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::Aes128Soft<2> prg(kAesSoftKeys, s_te0, s_sbox);
  fss::Dpf<in_bits, Group, fss::prg::Aes128Soft<2>, uint> dpf{prg};

  fss_test::ComponentKey<fss::Dpf<in_bits, Group, fss::prg::Aes128Soft<2>, uint>, uint> k0, k1;
  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid]);
  for (int i = 0; i <= in_bits; ++i) cws[tid * (in_bits + 1) + i] = k0.cws[i];
  trs[tid] = k0.tr;
}

template <int in_bits, typename Group>
__global__ void DpfEvalKernelAes(int4 *ys, bool party, const int4 *seeds,
    const int4 *cws, const uint *trs, const uint *xs) {
  __shared__ uint32_t s_te0[256];
  __shared__ uint8_t s_sbox[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s_te0[i] = fss::prg::aes_detail::ComputeTe0(static_cast<uint8_t>(i));
    s_sbox[i] = fss::prg::aes_detail::Sbox(static_cast<uint8_t>(i));
  }
  __syncthreads();

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::Aes128Soft<2> prg(kAesSoftKeys, s_te0, s_sbox);
  fss::Dpf<in_bits, Group, fss::prg::Aes128Soft<2>, uint> dpf{prg};

  fss_test::ComponentKey<fss::Dpf<in_bits, Group, fss::prg::Aes128Soft<2>, uint>, uint> key;
  key.s0 = seeds[tid];
  for (int i = 0; i <= in_bits; ++i) key.cws[i] = cws[tid * (in_bits + 1) + i];
  key.tr = trs[tid];
  ys[tid] = fss_test::EvalKey(dpf, party, key, xs[tid]);
}

// --- DCF Kernels (ChaCha<4>) ---

template <int in_bits, typename Group>
__global__ void DcfGenKernel(int4 *cws, int4 *vws, uint *trs, const int4 *seeds,
    const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<4> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint> dcf{prg};

  fss_test::ComponentKey<fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>, uint> k0, k1;
  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  fss_test::GenPair(dcf, k0, k1, cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid]);
  for (int i = 0; i <= in_bits; ++i) cws[tid * (in_bits + 1) + i] = k0.cws[i];
  for (int i = 0; i <= in_bits; ++i) vws[tid * (in_bits + 1) + i] = k0.vws[i];
  trs[tid] = k0.tr;
}

// Split-form variant for the level-major point benchmark; see DpfGenSplitKernel.
template <int in_bits, typename Group>
__global__ void DcfGenSplitKernel(int4 *cws, int4 *vws, uint *trs, const int4 *seeds, const uint *alphas,
    const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<4> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint> dcf{prg};

  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  const size_t extent = static_cast<size_t>(in_bits) * kNumKeys + 1;
  dcf.Gen(cuda::std::span<int4>(cws + tid, extent), cuda::std::span<int4>(vws + tid, extent), trs[tid],
      cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid], kNumKeys);
}

template <int in_bits, typename Group>
__global__ void DcfEvalKernel(int4 *ys, bool party, const int4 *seeds,
    const int4 *cws, const int4 *vws, const uint *trs, const uint *xs) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<4> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint> dcf{prg};

  fss_test::ComponentKey<fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>, uint> key;
  key.s0 = seeds[tid];
  for (int i = 0; i <= in_bits; ++i) key.cws[i] = cws[tid * (in_bits + 1) + i];
  for (int i = 0; i <= in_bits; ++i) key.vws[i] = vws[tid * (in_bits + 1) + i];
  key.tr = trs[tid];
  ys[tid] = fss_test::EvalKey(dcf, party, key, xs[tid]);
}

// --- VDPF Kernels (ChaCha<2> + Blake3) ---

template <int in_bits, typename Group>
using VdpfType = fss::Vdpf<in_bits, Group, fss::prg::ChaCha<2>, fss::hash::Blake3, fss::hash::Blake3, uint>;

template <int in_bits, typename Group>
__global__ void VdpfGenKernel(int4 *cws, uint *trs, cuda::std::array<int4, 4> *cs,
    int *statuses, const int4 *seeds, const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::hash::Blake3 xor_hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  fss::hash::Blake3 hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  VdpfType<in_bits, Group> vdpf{prg, xor_hash, hash};

  fss_test::ComponentKey<VdpfType<in_bits, Group>, uint> k0, k1;
  int4 s0s_arr[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  cuda::std::span<int4, 2> s0s(s0s_arr);
  int ret = fss_test::GenPair(vdpf, k0, k1, s0s, alphas[tid], betas[tid]);
  statuses[tid] = ret;
  // Failed keys stay unpublished; the host-side status check aborts the run.
  if (ret != 0) return;
  for (int i = 0; i <= in_bits; ++i) cws[tid * (in_bits + 1) + i] = k0.cws[i];
  trs[tid] = k0.tr;
  for (int i = 0; i < 4; ++i) cs[tid][i] = k0.cs[i];
}

// Split-form variant for the level-major point benchmark; see DpfGenSplitKernel.
template <int in_bits, typename Group>
__global__ void VdpfGenSplitKernel(int4 *cws, uint *trs, cuda::std::array<int4, 4> *cs, int *statuses,
    const int4 *seeds, const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::hash::Blake3 xor_hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  fss::hash::Blake3 hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  VdpfType<in_bits, Group> vdpf{prg, xor_hash, hash};

  int4 s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  const size_t extent = static_cast<size_t>(in_bits) * kNumKeys + 1;
  int ret = vdpf.Gen(cuda::std::span<int4>(cws + tid, extent), trs[tid],
      cuda::std::span<int4, 4>(cs[tid].data(), 4), cuda::std::span<const int4, 2>(s), alphas[tid], betas[tid],
      kNumKeys);
  // Gen wrote straight into global memory, so the status report is the guard:
  // the host-side check aborts the run before the eval consumes the words.
  statuses[tid] = ret;
}

template <int in_bits, typename Group>
__global__ void VdpfEvalKernel(int4 *ys, cuda::std::array<int4, 4> *hashes, bool party, const int4 *seeds,
    const int4 *cws, const uint *trs, const cuda::std::array<int4, 4> *cs,
    const uint *xs) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::hash::Blake3 xor_hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  fss::hash::Blake3 hash{cuda::std::span<const int4, 2>(kBlake3Iv)};
  VdpfType<in_bits, Group> vdpf{prg, xor_hash, hash};

  fss_test::ComponentKey<VdpfType<in_bits, Group>, uint> key;
  key.s0 = seeds[tid];
  for (int i = 0; i <= in_bits; ++i) key.cws[i] = cws[tid * (in_bits + 1) + i];
  key.tr = trs[tid];
  for (int i = 0; i < 4; ++i) key.cs[i] = cs[tid][i];
  fss_test::EvalResult result = fss_test::EvalKey(vdpf, party, key, xs[tid]);
  ys[tid] = result.y;
  // Store all corrected per-point hash blocks; this row does not accumulate a
  // proof.
  for (int i = 0; i < 4; ++i) hashes[tid][i] = result.pi_tilde[i];
}

// --- HalfTreeDpf Kernels (owned-table AES CCR fixture) ---

template <int in_bits, typename Group>
using HtDpfType = fss::HalfTreeDpf<in_bits, Group, fss_test::CcrBackend<fss_test::TestCcrHash>, uint>;

template <int in_bits, typename Group>
__global__ void HalfTreeDpfGenKernel(
    int4 *cws, uint *trs, const int4 *seeds, const uint *alphas, const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  HtDpfType<in_bits, Group> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  fss_test::ComponentKey<HtDpfType<in_bits, Group>, uint> k0, k1;
  int4 s0s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(s0s), alphas[tid], betas[tid]);
  for (int i = 0; i <= in_bits; ++i) cws[tid * (in_bits + 1) + i] = k0.cws[i];
  trs[tid] = k0.tr;
}

// Split-form variant for the level-major point benchmark; see DpfGenSplitKernel.
template <int in_bits, typename Group>
__global__ void HalfTreeDpfGenSplitKernel(int4 *cws, uint *trs, const int4 *seeds, const uint *alphas,
    const int4 *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  HtDpfType<in_bits, Group> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  int4 s0s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  dpf.Gen(cuda::std::span<int4>(cws + tid, static_cast<size_t>(in_bits) * kNumKeys + 1), trs[tid],
      cuda::std::span<const int4, 2>(s0s), alphas[tid], betas[tid], kNumKeys);
}

template <int in_bits, typename Group>
__global__ void HalfTreeDpfEvalKernel(int4 *ys, bool party, const int4 *seeds,
    const int4 *cws, const uint *trs, const uint *xs) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  HtDpfType<in_bits, Group> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  fss_test::ComponentKey<HtDpfType<in_bits, Group>, uint> key;
  key.s0 = seeds[tid];
  for (int i = 0; i <= in_bits; ++i) key.cws[i] = cws[tid * (in_bits + 1) + i];
  key.tr = trs[tid];
  ys[tid] = fss_test::EvalKey(dpf, party, key, xs[tid]);
}

// --- Benchmark helpers ---

struct GpuData {
  int4 *d_seeds;
  int4 *d_seeds0;
  uint *d_alphas;
  int4 *d_betas;
  uint *d_xs;
  int4 *d_ys;

  // Host mirror of the same fixture stream, kept for outside-timer sampled
  // validation.
  int4 *h_seeds;
  int4 *h_seeds0;
  uint *h_alphas;
  int4 *h_betas;
  uint *h_xs;

  // The public Gen/Eval preconditions require alpha and x in [0, 2^in_bits).
  // Masking keeps the uniform low-bit distribution of the rand() stream
  // instead of relying on invalid high bits.
  explicit GpuData(benchmark::State &state, int in_bits) {
    const uint domain_mask = in_bits < 32 ? ((1u << in_bits) - 1u) : 0xffffffffu;
    h_seeds = new int4[kNumKeys * 2];
    h_seeds0 = new int4[kNumKeys];
    h_alphas = new uint[kNumKeys];
    h_betas = new int4[kNumKeys];
    h_xs = new uint[kNumKeys];

    srand(42);
    for (int i = 0; i < kNumKeys; i++) {
      h_seeds[i * 2] = {rand(), rand(), rand(), rand() & ~1};
      h_seeds[i * 2 + 1] = {rand(), rand(), rand(), rand() & ~1};
      h_seeds0[i] = h_seeds[i * 2];
      h_alphas[i] = rand() & domain_mask;
      h_betas[i] = {rand(), rand(), rand(), rand() & ~1};
      h_xs[i] = rand() & domain_mask;
    }

    // Deterministic host boundary check before any launch or upload.
    for (int i = 0; i < kNumKeys; i++) {
      if (((h_alphas[i] | h_xs[i]) & ~domain_mask) != 0) {
        fprintf(stderr, "fixture point %d outside the %d-bit input domain\n", i, in_bits);
        exit(1);
      }
    }
    fss_bench::SetFixtureDomain(state, in_bits);

    auto alloc = [](auto **d, auto *h, int n) {
      CUDA_CHECK(cudaMalloc(d, sizeof(*h) * n));
      CUDA_CHECK(cudaMemcpy(*d, h, sizeof(*h) * n, cudaMemcpyHostToDevice));
    };
    alloc(&d_seeds, h_seeds, kNumKeys * 2);
    alloc(&d_seeds0, h_seeds0, kNumKeys);
    alloc(&d_alphas, h_alphas, kNumKeys);
    alloc(&d_betas, h_betas, kNumKeys);
    alloc(&d_xs, h_xs, kNumKeys);
    CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * kNumKeys));
  }

  ~GpuData() {
    cudaFree(d_seeds);
    cudaFree(d_seeds0);
    cudaFree(d_alphas);
    cudaFree(d_betas);
    cudaFree(d_xs);
    cudaFree(d_ys);
    delete[] h_seeds;
    delete[] h_seeds0;
    delete[] h_alphas;
    delete[] h_betas;
    delete[] h_xs;
  }
};

// --- Outside-timer sampled validation ---

static bool SameBlock(const int4 &a, const int4 &b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

constexpr int kVdpfSampleTids[] = {0, 1, kNumKeys / 2, kNumKeys - 1};

// For each sampled key the host regenerates the key from the fixture inputs,
// compares the device-written key material, y, and hash blocks verbatim at the
// fixture point, and checks the corrected point hash pair and share sums at
// the fixture point and alpha on host Eval outputs.
template <int in_bits, typename Group>
static void CheckVdpfGpuKeySample(benchmark::State &state, const char *row, const GpuData &data,
    const int4 *cws_key_major, const int4 *cws_split,
    const uint *trs, const cuda::std::array<int4, 4> *d_cs, const int4 *d_ys,
    const cuda::std::array<int4, 4> *d_hashes, const int *tids, int num_tids) {
  using Vdpf = VdpfType<in_bits, Group>;
  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::hash::Blake3 blake3{cuda::std::span<const int4, 2>(kBlake3IvInit)};
  Vdpf vdpf{prg, blake3, blake3};

  for (int s = 0; s < num_tids; ++s) {
    const int tid = tids[s];
    int4 key_cws[in_bits + 1];
    if (cws_key_major != nullptr) {
      CUDA_CHECK(cudaMemcpy(key_cws, cws_key_major + static_cast<size_t>(tid) * (in_bits + 1), sizeof(key_cws),
          cudaMemcpyDeviceToHost));
    } else {
      for (int i = 0; i <= in_bits; ++i) {
        CUDA_CHECK(cudaMemcpy(&key_cws[i], cws_split + static_cast<size_t>(i) * kNumKeys + tid, sizeof(int4),
            cudaMemcpyDeviceToHost));
      }
    }
    uint tr = 0;
    CUDA_CHECK(cudaMemcpy(&tr, trs + tid, sizeof(tr), cudaMemcpyDeviceToHost));
    cuda::std::array<int4, 4> cs, hash_gpu;
    int4 y_gpu;
    CUDA_CHECK(cudaMemcpy(&cs, d_cs + tid, sizeof(cs), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&y_gpu, d_ys + tid, sizeof(int4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hash_gpu, d_hashes + tid, sizeof(hash_gpu), cudaMemcpyDeviceToHost));

    fss_test::ComponentKey<Vdpf, uint> k0, k1;
    int4 seeds[2] = {data.h_seeds[tid * 2], data.h_seeds[tid * 2 + 1]};
    if (fss_test::GenPair(vdpf, k0, k1, cuda::std::span<const int4, 2>(seeds, 2), data.h_alphas[tid],
            data.h_betas[tid]) != 0) {
      fprintf(stderr, "%s: host gen retry condition for sampled key %d\n", row, tid);
      exit(1);
    }
    for (int i = 0; i <= in_bits; ++i) {
      if (!SameBlock(key_cws[i], k0.cws[i])) {
        fprintf(stderr, "%s: sampled key %d correction word %d differs from host gen\n", row, tid, i);
        exit(1);
      }
    }
    if (tr != k0.tr) {
      fprintf(stderr, "%s: sampled key %d packed control differs from host gen\n", row, tid);
      exit(1);
    }
    for (int i = 0; i < 4; ++i) {
      if (!SameBlock(cs[i], k0.cs[i])) {
        fprintf(stderr, "%s: sampled key %d hash seed %d differs from host gen\n", row, tid, i);
        exit(1);
      }
    }

    const uint xs[2] = {data.h_xs[tid], data.h_alphas[tid]};
    for (int c = 0; c < 2; ++c) {
      const uint x = xs[c];
      fss_test::EvalResult e0 = fss_test::EvalKey(vdpf, false, k0, x);
      fss_test::EvalResult e1 = fss_test::EvalKey(vdpf, true, k1, x);
      cuda::std::array<int4, 4> pi0 = e0.pi_tilde, pi1 = e1.pi_tilde;
      if (!Vdpf::Verify(cuda::std::span<const int4, 4>(pi0), cuda::std::span<const int4, 4>(pi1))) {
        fprintf(stderr, "%s: sampled key %d corrected point hash pair differs at x=%u\n", row, tid, x);
        exit(1);
      }
      const int4 sum = (Group::From(e0.y) + Group::From(e1.y)).Into();
      const int4 expected = x == data.h_alphas[tid] ? Group::From(data.h_betas[tid]).Into() : Group{}.Into();
      if (!SameBlock(sum, expected)) {
        fprintf(stderr, "%s: sampled key %d share sum mismatch at x=%u\n", row, tid, x);
        exit(1);
      }
      if (c == 0) {
        if (!SameBlock(y_gpu, e0.y)) {
          fprintf(stderr, "%s: sampled key %d gpu y differs from host eval\n", row, tid);
          exit(1);
        }
        for (int i = 0; i < 4; ++i) {
          if (!SameBlock(hash_gpu[i], e0.pi_tilde[i])) {
            fprintf(stderr, "%s: sampled key %d gpu hash block %d differs from host eval\n", row, tid, i);
            exit(1);
          }
        }
      }
    }
  }
  state.counters["validated_key_samples"] = num_tids;
  state.counters["validated_point_outputs"] = num_tids;
  state.counters["validated_share_sums"] = 2 * num_tids;
  state.counters["validated_point_hash_pairs"] = 2 * num_tids;
}

template <int in_bits, typename Group>
static void CheckDpfEvalAllGpuSample(benchmark::State &state, const char *row, const GpuData &data,
    const int4 *d_cws, const uint *d_trs, const int4 *d_s0s,
    const int4 *d_ys, int batch_keys) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>;
  constexpr size_t n = size_t{1} << in_bits;
  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  DpfType dpf{prg};

  const int keys[2] = {0, batch_keys - 1};
  for (int k : keys) {
    int4 cws[in_bits + 1];
    uint tr = 0;
    int4 s0;
    for (int i = 0; i <= in_bits; ++i)
      CUDA_CHECK(cudaMemcpy(&cws[i], d_cws + static_cast<size_t>(i) * kNumKeys + k, sizeof(int4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tr, d_trs + k, sizeof(tr), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&s0, d_s0s + k, sizeof(int4), cudaMemcpyDeviceToHost));

    fss_test::ComponentKey<DpfType, uint> k0, k1;
    int4 seeds[2] = {data.h_seeds[k * 2], data.h_seeds[k * 2 + 1]};
    fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(seeds, 2), data.h_alphas[k], data.h_betas[k]);
    if (!SameBlock(s0, seeds[0])) {
      fprintf(stderr, "%s: batch key %d seed differs from fixture\n", row, k);
      exit(1);
    }
    for (int i = 0; i <= in_bits; ++i) {
      if (!SameBlock(cws[i], k0.cws[i])) {
        fprintf(stderr, "%s: batch key %d correction word %d differs from host gen\n", row, k, i);
        exit(1);
      }
    }
    if (tr != k0.tr) {
      fprintf(stderr, "%s: batch key %d packed control differs from host gen\n", row, k);
      exit(1);
    }

    const uint xs[4] = {0, data.h_alphas[k], data.h_xs[k], static_cast<uint>(n - 1)};
    for (uint x : xs) {
      int4 y_gpu;
      CUDA_CHECK(cudaMemcpy(&y_gpu, d_ys + static_cast<size_t>(k) * n + x, sizeof(int4), cudaMemcpyDeviceToHost));
      const int4 y0 = fss_test::EvalKey(dpf, false, k0, x);
      const int4 y1 = fss_test::EvalKey(dpf, true, k1, x);
      if (!SameBlock(y_gpu, y0)) {
        fprintf(stderr, "%s: batch key %d gpu y differs from host eval at x=%u\n", row, k, x);
        exit(1);
      }
      const int4 sum = (Group::From(y0) + Group::From(y1)).Into();
      const int4 expected = x == data.h_alphas[k] ? Group::From(data.h_betas[k]).Into() : Group{}.Into();
      if (!SameBlock(sum, expected)) {
        fprintf(stderr, "%s: batch key %d share sum mismatch at x=%u\n", row, k, x);
        exit(1);
      }
    }
  }
  state.counters["validated_key_samples"] = 2;
  state.counters["validated_point_outputs"] = 8;
  state.counters["validated_share_sums"] = 8;
}

// --- DPF Eval GPU benchmark (ChaCha<2>) ---

template <int in_bits, typename Group>
static void BM_DpfEval(benchmark::State &state) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  DpfGenKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    DpfEvalKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, false, data.d_seeds0, d_cws, d_trs, data.d_xs);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16)});

  cudaFree(d_trs);
  cudaFree(d_cws);
}

// --- DPF Gen GPU benchmark (ChaCha<2>) ---

template <int in_bits, typename Group>
static void BM_DpfGen(benchmark::State &state) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  RunTimedKernel(state, [&] {
    DpfGenKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {.keys = kNumKeys});

  cudaFree(d_trs);
  cudaFree(d_cws);
}

// --- DPF Eval GPU benchmark (Aes128Soft<2>) ---

template <int in_bits, typename Group>
static void BM_DpfEvalAes(benchmark::State &state) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::Aes128Soft<2>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  DpfGenKernelAes<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    DpfEvalKernelAes<in_bits, Group>
        <<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, false, data.d_seeds0, d_cws, d_trs, data.d_xs);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16)});

  cudaFree(d_trs);
  cudaFree(d_cws);
}

// --- DCF Eval GPU benchmark (ChaCha<4>) ---

template <int in_bits, typename Group>
static void BM_DcfEval(benchmark::State &state) {
  using DcfType = fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws, *d_vws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_vws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  DcfGenKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_vws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    DcfEvalKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, false, data.d_seeds0, d_cws, d_vws, d_trs, data.d_xs);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16)});

  cudaFree(d_trs);
  cudaFree(d_vws);
  cudaFree(d_cws);
}

// --- DCF Gen GPU benchmark (ChaCha<4>) ---

template <int in_bits, typename Group>
static void BM_DcfGen(benchmark::State &state) {
  using DcfType = fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws, *d_vws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_vws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  RunTimedKernel(state, [&] {
    DcfGenKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_vws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {.keys = kNumKeys});

  cudaFree(d_trs);
  cudaFree(d_vws);
  cudaFree(d_cws);
}

// --- VDPF Eval GPU benchmark (ChaCha<2> + Blake3) ---

template <int in_bits, typename Group>
static void BM_VdpfEval(benchmark::State &state) {
  using Vdpf = VdpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  cuda::std::array<int4, 4> *d_cs;
  int *d_statuses;
  cuda::std::array<int4, 4> *d_hashes;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_cs, sizeof(cuda::std::array<int4, 4>) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_statuses, sizeof(int) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_hashes, sizeof(cuda::std::array<int4, 4>) * kNumKeys));

  VdpfGenKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, d_cs, d_statuses, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckGenStatuses("BM_VdpfEval", d_statuses);

  VdpfEvalKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, d_hashes, false, data.d_seeds0, d_cws, d_trs, d_cs, data.d_xs);
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckVdpfGpuKeySample<in_bits, Group>(state, "BM_VdpfEval", data, d_cws, nullptr, d_trs, d_cs, data.d_ys, d_hashes,
      kVdpfSampleTids, 4);

  RunTimedKernel(state, [&] {
    VdpfEvalKernel<in_bits, Group>
        <<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, d_hashes, false, data.d_seeds0, d_cws, d_trs, d_cs, data.d_xs);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16)});
  fss_bench::SetPointHashWork(state, fss_bench::CheckedMul(kNumKeys, 64));

  cudaFree(d_trs);
  cudaFree(d_cws);
  cudaFree(d_cs);
  cudaFree(d_statuses);
  cudaFree(d_hashes);
}

// --- VDPF Gen GPU benchmark (ChaCha<2> + Blake3) ---

template <int in_bits, typename Group>
static void BM_VdpfGen(benchmark::State &state) {
  using Vdpf = VdpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  cuda::std::array<int4, 4> *d_cs;
  int *d_statuses;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_cs, sizeof(cuda::std::array<int4, 4>) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_statuses, sizeof(int) * kNumKeys));
  CUDA_CHECK(cudaMemset(d_statuses, 0, sizeof(int) * kNumKeys));

  RunTimedKernel(state, [&] {
    VdpfGenKernel<in_bits, Group>
        <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, d_cs, d_statuses, data.d_seeds, data.d_alphas, data.d_betas);
  });
  CheckGenStatuses("BM_VdpfGen", d_statuses);
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {.keys = kNumKeys});

  cuda::std::array<int4, 4> *d_hashes;
  CUDA_CHECK(cudaMalloc(&d_hashes, sizeof(cuda::std::array<int4, 4>) * kNumKeys));
  VdpfEvalKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, d_hashes, false, data.d_seeds0, d_cws, d_trs, d_cs, data.d_xs);
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckVdpfGpuKeySample<in_bits, Group>(state, "BM_VdpfGen", data, d_cws, nullptr, d_trs, d_cs, data.d_ys, d_hashes,
      kVdpfSampleTids, 4);

  cudaFree(d_trs);
  cudaFree(d_cws);
  cudaFree(d_cs);
  cudaFree(d_statuses);
  cudaFree(d_hashes);
}

// --- HalfTreeDpf Eval GPU benchmark (owned-table AES CCR fixture) ---

template <int in_bits, typename Group>
static void BM_HalfTreeDpfEval(benchmark::State &state) {
  using HtDpf = HtDpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  HalfTreeDpfGenKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    HalfTreeDpfEvalKernel<in_bits, Group>
        <<<kNumBlocks, kThreadsPerBlock>>>(data.d_ys, false, data.d_seeds0, d_cws, d_trs, data.d_xs);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16)});

  cudaFree(d_trs);
  cudaFree(d_cws);
}

// --- HalfTreeDpf Gen GPU benchmark (owned-table AES CCR fixture) ---

template <int in_bits, typename Group>
static void BM_HalfTreeDpfGen(benchmark::State &state) {
  using HtDpf = HtDpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  RunTimedKernel(state, [&] {
    HalfTreeDpfGenKernel<in_bits, Group>
        <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {.keys = kNumKeys});

  cudaFree(d_trs);
  cudaFree(d_cws);
}


// --- GPU full-domain eval benchmarks ---

template <int in_bits, typename Group>
static void BM_HalfTreeDpfEvalAllGpu(benchmark::State &state) {
  using HtDpf = HtDpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  // Keys per launch. One launch covers 2^b1 * kKeysPerLaunch blocks, which fills the
  // device (110 SMs) many times over and amortizes tail waves; the single-key
  // path leaves the tail ~1.5 waves and runs ~25% slower per key. Large
  // Multiple keys per launch also amortize the ~0.2us inter-launch gap over
  // the kNumKeys-key iteration.
  constexpr int kKeysPerLaunch = 1024;
  const int calls = fss_bench::FullDomainCallsPerIteration();

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  HalfTreeDpfGenSplitKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  // EvalAllGpuBatch takes party-major seeds; GpuData keeps them key-major
  // (seeds[i*2 + b]). Re-lay all kNumKeys keys party-major.
  int4 *d_s0s;
  CUDA_CHECK(cudaMalloc(&d_s0s, sizeof(int4) * kNumKeys * 2));
  for (int b = 0; b < 2; ++b)
    CUDA_CHECK(cudaMemcpy2D(d_s0s + (size_t)b * kNumKeys, sizeof(int4), data.d_seeds + b, 2 * sizeof(int4),
        sizeof(int4), kNumKeys, cudaMemcpyDeviceToDevice));

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  HtDpfType<in_bits, Group> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  int4 *d_ys;
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * (1 << in_bits) * kKeysPerLaunch));

  // Warm the clocks once; the harness's first timed iteration otherwise pays
  // the boost ramp from idle (idle 180 MHz vs sustained ~2.6 GHz costs ~10%).
  CUDA_CHECK((dpf.template EvalAllGpuBatch<17, 256>(
      false, cuda::std::span<const int4>(d_s0s, kKeysPerLaunch),
      cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
      cuda::std::span<const uint>(d_trs, kNumKeys),
      cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    for (int call = 0; call < calls; ++call) {
      const int off = call * kKeysPerLaunch;
      CUDA_CHECK((dpf.template EvalAllGpuBatch<17, 256>(
          false, cuda::std::span<const int4>(d_s0s + off, kKeysPerLaunch),
          cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
          cuda::std::span<const uint>(d_trs + off, kKeysPerLaunch),
          cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
    }
  });
  const int64_t keys = fss_bench::CheckedMul(calls, kKeysPerLaunch);
  const int64_t outputs = fss_bench::CheckedMul(keys, int64_t{1} << in_bits);
  state.SetItemsProcessed(state.iterations() * outputs);
  fss_bench::SetWork(state, {
      .keys = keys, .queries = outputs, .logical_outputs = outputs,
      .output_bytes = fss_bench::CheckedMul(outputs, 16), .api_calls = calls});
  fss_bench::SetBatchWork(state, kKeysPerLaunch, calls, kNumKeys);

  cudaFree(d_trs);
  cudaFree(d_cws);
  cudaFree(d_s0s);
  cudaFree(d_ys);
}

template <int in_bits, typename Group>
static void BM_DpfEvalAllGpu(benchmark::State &state) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>;
  GpuData data(state, in_bits);

  // See BM_HalfTreeDpfEvalAllGpu: process several keys per launch so the grid
  // fills the device and tail waves / launch overhead amortize.
  constexpr int kKeysPerLaunch = 1024;
  const int calls = fss_bench::FullDomainCallsPerIteration();

  int4 *d_cws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  DpfGenSplitKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  int4 *d_s0s;
  CUDA_CHECK(cudaMalloc(&d_s0s, sizeof(int4) * kNumKeys * 2));
  for (int b = 0; b < 2; ++b)
    CUDA_CHECK(cudaMemcpy2D(d_s0s + (size_t)b * kNumKeys, sizeof(int4), data.d_seeds + b, 2 * sizeof(int4),
        sizeof(int4), kNumKeys, cudaMemcpyDeviceToDevice));

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  DpfType dpf{prg};

  int4 *d_ys;
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * (1 << in_bits) * kKeysPerLaunch));

  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((dpf.template EvalAllGpuBatch<17, 256>(
      false, cuda::std::span<const int4>(d_s0s, kKeysPerLaunch),
      cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
      cuda::std::span<const uint>(d_trs, kNumKeys),
      cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckDpfEvalAllGpuSample<in_bits, Group>(state, "BM_DpfEvalAllGpu", data, d_cws, d_trs, d_s0s, d_ys, kKeysPerLaunch);

  RunTimedKernel(state, [&] {
    for (int call = 0; call < calls; ++call) {
      const int off = call * kKeysPerLaunch;
      CUDA_CHECK((dpf.template EvalAllGpuBatch<17, 256>(
          false, cuda::std::span<const int4>(d_s0s + off, kKeysPerLaunch),
          cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
          cuda::std::span<const uint>(d_trs + off, kKeysPerLaunch),
          cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
    }
  });
  const int64_t keys = fss_bench::CheckedMul(calls, kKeysPerLaunch);
  const int64_t outputs = fss_bench::CheckedMul(keys, int64_t{1} << in_bits);
  state.SetItemsProcessed(state.iterations() * outputs);
  fss_bench::SetWork(state, {
      .keys = keys, .queries = outputs, .logical_outputs = outputs,
      .output_bytes = fss_bench::CheckedMul(outputs, 16), .api_calls = calls});
  fss_bench::SetBatchWork(state, kKeysPerLaunch, calls, kNumKeys);

  cudaFree(d_trs);
  cudaFree(d_cws);
  cudaFree(d_s0s);
  cudaFree(d_ys);
}

// --- GPU full-domain eval benchmarks (ChaCha<4>) ---

template <int in_bits, typename Group>
static void BM_DcfEvalAllGpu(benchmark::State &state) {
  using DcfType = fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>;
  GpuData data(state, in_bits);

  // See BM_HalfTreeDpfEvalAllGpu: process several keys per launch so the grid
  // fills the device and tail waves / launch overhead amortize.
  constexpr int kKeysPerLaunch = 1024;
  const int calls = fss_bench::FullDomainCallsPerIteration();

  int4 *d_cws, *d_vws;
  uint *d_trs;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_vws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_trs, sizeof(uint) * kNumKeys));

  DcfGenSplitKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_vws, d_trs, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  int4 *d_s0s;
  CUDA_CHECK(cudaMalloc(&d_s0s, sizeof(int4) * kNumKeys * 2));
  for (int b = 0; b < 2; ++b)
    CUDA_CHECK(cudaMemcpy2D(d_s0s + (size_t)b * kNumKeys, sizeof(int4), data.d_seeds + b, 2 * sizeof(int4),
        sizeof(int4), kNumKeys, cudaMemcpyDeviceToDevice));

  fss::prg::ChaCha<4> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  DcfType dcf{prg};

  int4 *d_ys;
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * (1 << in_bits) * kKeysPerLaunch));

  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((dcf.template EvalAllGpuBatch<16, 256>(
      false, cuda::std::span<const int4>(d_s0s, kKeysPerLaunch),
      cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
      cuda::std::span<const int4>(d_vws, (in_bits + 1) * kNumKeys),
      cuda::std::span<const uint>(d_trs, kNumKeys),
      cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    for (int call = 0; call < calls; ++call) {
      const int off = call * kKeysPerLaunch;
      CUDA_CHECK((dcf.template EvalAllGpuBatch<16, 256>(
          false, cuda::std::span<const int4>(d_s0s + off, kKeysPerLaunch),
          cuda::std::span<const int4>(d_cws, (in_bits + 1) * kNumKeys),
          cuda::std::span<const int4>(d_vws, (in_bits + 1) * kNumKeys),
          cuda::std::span<const uint>(d_trs + off, kKeysPerLaunch),
          cuda::std::span<int4>(d_ys, (size_t{1} << in_bits) * kKeysPerLaunch), 0, kNumKeys)));
    }
  });
  const int64_t keys = fss_bench::CheckedMul(calls, kKeysPerLaunch);
  const int64_t outputs = fss_bench::CheckedMul(keys, int64_t{1} << in_bits);
  state.SetItemsProcessed(state.iterations() * outputs);
  fss_bench::SetWork(state, {
      .keys = keys, .queries = outputs, .logical_outputs = outputs,
      .output_bytes = fss_bench::CheckedMul(outputs, 16), .api_calls = calls});
  fss_bench::SetBatchWork(state, kKeysPerLaunch, calls, kNumKeys);

  cudaFree(d_trs);
  cudaFree(d_vws);
  cudaFree(d_cws);
  cudaFree(d_s0s);
  cudaFree(d_ys);
}

// --- PackedHalfTree DPF full-domain GPU benchmarks (owned-table AES CCR fixture) ---

template <int in_bits, int out_bits>
__global__ void PackedHalfTreeDpfGenKernel(
    int4 *cws,
    const int4 *seeds, const uint *alphas, const uint64_t *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::PackedHalfTreeDpf<in_bits, out_bits, fss_test::CcrBackend<fss_test::TestCcrHash>, uint> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  using Scheme = fss::PackedHalfTreeDpf<in_bits, out_bits, fss_test::CcrBackend<fss_test::TestCcrHash>, uint>;
  fss_test::ComponentKey<Scheme, uint> k0, k1;
  int4 s0s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(s0s), alphas[tid], betas[tid]);
  for (int i = 0; i <= Scheme::kDepth; ++i) cws[tid * (Scheme::kDepth + 1) + i] = k0.cws[i];
}

template <int in_bits, int out_bits>
static void BM_PackedHalfTreeDpfEvalAllGpu(benchmark::State &state) {
  using PackedType = fss::PackedHalfTreeDpf<in_bits, out_bits, fss_test::CcrBackend<fss_test::TestCcrHash>, uint>;
  constexpr int kDepth = PackedType::kDepth;
  constexpr int Z = kDepth <= 16 ? kDepth : 16;
  GpuData data(state, in_bits);

  // See BM_HalfTreeDpfEvalAllGpu: process several keys per launch so the grid
  // fills the device and tail waves / launch overhead amortize.
  constexpr int kKeysPerLaunch = 1024;
  const int calls = fss_bench::FullDomainCallsPerIteration();

  // One-bit betas like the CPU packed bench: the kLanes packing gain is the
  // point of the scheme.
  std::vector<uint64_t> betas(kNumKeys, 1);
  uint64_t *d_betas_u64;
  CUDA_CHECK(cudaMalloc(&d_betas_u64, sizeof(uint64_t) * kNumKeys));
  CUDA_CHECK(cudaMemcpy(d_betas_u64, betas.data(), sizeof(uint64_t) * kNumKeys, cudaMemcpyHostToDevice));

  int4 *d_cws;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (kDepth + 1) * kNumKeys));

  PackedHalfTreeDpfGenSplitKernel<in_bits, out_bits>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, data.d_seeds, data.d_alphas, d_betas_u64);
  CUDA_CHECK(cudaDeviceSynchronize());

  int4 *d_s0s;
  CUDA_CHECK(cudaMalloc(&d_s0s, sizeof(int4) * kNumKeys * 2));
  for (int b = 0; b < 2; ++b)
    CUDA_CHECK(cudaMemcpy2D(d_s0s + (size_t)b * kNumKeys, sizeof(int4), data.d_seeds + b, 2 * sizeof(int4),
        sizeof(int4), kNumKeys, cudaMemcpyDeviceToDevice));

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  PackedType dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  int4 *d_ys;
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * (1 << kDepth) * kKeysPerLaunch));

  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((dpf.template EvalAllGpuBatch<Z, 256>(
      false, cuda::std::span<const int4>(d_s0s, kKeysPerLaunch),
      cuda::std::span<const int4>(d_cws, (kDepth + 1) * kNumKeys),
      cuda::std::span<int4>(d_ys, (size_t{1} << kDepth) * kKeysPerLaunch), 0, kNumKeys)));
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    for (int call = 0; call < calls; ++call) {
      const int off = call * kKeysPerLaunch;
      CUDA_CHECK((dpf.template EvalAllGpuBatch<Z, 256>(
          false, cuda::std::span<const int4>(d_s0s + off, kKeysPerLaunch),
          cuda::std::span<const int4>(d_cws, (kDepth + 1) * kNumKeys),
          cuda::std::span<int4>(d_ys, (size_t{1} << kDepth) * kKeysPerLaunch), 0, kNumKeys)));
    }
  });
  const int64_t keys = fss_bench::CheckedMul(calls, kKeysPerLaunch);
  const int64_t outputs = fss_bench::CheckedMul(keys, int64_t{1} << in_bits);
  state.SetItemsProcessed(state.iterations() * outputs);
  fss_bench::SetWork(state, {
      .keys = keys, .queries = outputs, .logical_outputs = outputs,
      .output_bytes = fss_bench::CheckedMul(fss_bench::CheckedMul(keys, int64_t{1} << kDepth), 16),
      .api_calls = calls});
  fss_bench::SetBatchWork(state, kKeysPerLaunch, calls, kNumKeys);

  cudaFree(d_betas_u64);
  cudaFree(d_cws);
  cudaFree(d_s0s);
  cudaFree(d_ys);
}

// --- VDPF full-domain GPU benchmark (ChaCha<2> + Blake3) ---
//
// One key per iteration, matching the CPU VDPF EvalAll benches. The timed op
// is the complete VdpfEvalAllMerkleGpu: the frontier kernel computes the
// shares and folds each thread's leaves into a Merkle subtree, and a second
// kernel folds the block roots into the 64B proof. The paper's sequential
// proof chain is replaced by the canonical ordered Merkle fold analyzed in
// doc/vdpf_merkle_fold_security.md; no per-point data leaves the device.

template <int in_bits, typename Group>
static void BM_VdpfEvalAllMerkleGpu(benchmark::State &state) {
  using Vdpf = VdpfType<in_bits, Group>;
  constexpr size_t n = size_t{1} << in_bits;

  // Blake3 copies the IV by value at construction.
  const int4 iv[2] = {
      {0x11111111, 0x22222222, 0x33333333, 0x44444444},
      {0x55555555, 0x66666666, 0x77777777, static_cast<int>(0x88888888u)},
  };
  fss::hash::Blake3 blake3{cuda::std::span<const int4, 2>(iv, 2)};
  Vdpf vdpf{fss::prg::ChaCha<2>(0x12345678, static_cast<int>(0x9abcdef0u)), blake3, blake3};

  int4 s0s[2] = {
      {0x11111111, 0x22222222, 0x33333333, 0x44444440},
      {0x55555555, 0x66666666, 0x77777777, static_cast<int>(0x88888880u)},
  };
  uint alpha = 42;
  int4 beta = {7, 0, 0, 0};
  fss_test::ComponentKey<Vdpf, uint> k0, k1;
  if (fss_test::GenPair(vdpf, k0, k1, cuda::std::span<int4, 2>(s0s, 2), alpha, beta) != 0) {
    fprintf(stderr, "vdpf gen retry condition hit for fixed seeds\n");
    exit(1);
  }

  int4 *d_cws;
  int4 *d_ys, *d_cs;
  int4 *d_pi;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(k0.cws)));
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(int4) * n));
  CUDA_CHECK(cudaMalloc(&d_cs, sizeof(k0.cs)));
  CUDA_CHECK(cudaMemcpy(d_cs, k0.cs, sizeof(k0.cs), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_pi, 4 * sizeof(int4)));
  CUDA_CHECK(cudaMemcpy(d_cws, k0.cws, sizeof(k0.cws), cudaMemcpyHostToDevice));

  const cuda::std::span<const int4> cws(d_cws, in_bits + 1);
  const cuda::std::span<const int4, 4> checks(d_cs, 4);
  cuda::std::array<int4, 4> pi;
  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((vdpf.template EvalAllMerkleGpu<16, 256>(false, k0.s0, cws, k0.tr, checks,
      cuda::std::span<int4>(d_ys, n), cuda::std::span<int4, 4>(d_pi, 4))));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&pi, d_pi, sizeof(pi), cudaMemcpyDeviceToHost));

  {
    int4 *d_ys1;
    int4 *d_pi1;
    CUDA_CHECK(cudaMalloc(&d_ys1, sizeof(int4) * n));
    CUDA_CHECK(cudaMalloc(&d_pi1, 4 * sizeof(int4)));
    CUDA_CHECK((vdpf.template EvalAllMerkleGpu<16, 256>(true, k1.s0, cws, k1.tr, checks,
        cuda::std::span<int4>(d_ys1, n), cuda::std::span<int4, 4>(d_pi1, 4))));
    CUDA_CHECK(cudaDeviceSynchronize());
    cuda::std::array<int4, 4> pi1;
    CUDA_CHECK(cudaMemcpy(&pi1, d_pi1, sizeof(pi1), cudaMemcpyDeviceToHost));
    if (!Vdpf::Verify(cuda::std::span<const int4, 4>(pi), cuda::std::span<const int4, 4>(pi1))) {
      fprintf(stderr, "vdpf merkle gpu proof rejected on honest shares\n");
      exit(1);
    }
    const int4 zero = Group{}.Into();
    const int4 beta_group = Group::From(beta).Into();
    const size_t probe[4] = {0, alpha, 137, n - 1};
    for (size_t x : probe) {
      int4 y0, y1;
      CUDA_CHECK(cudaMemcpy(&y0, d_ys + x, sizeof(int4), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&y1, d_ys1 + x, sizeof(int4), cudaMemcpyDeviceToHost));
      const int4 sum = (Group::From(y0) + Group::From(y1)).Into();
      const int4 expected = x == alpha ? beta_group : zero;
      if (!SameBlock(sum, expected)) {
        fprintf(stderr, "vdpf merkle gpu share sum mismatch at %zu\n", x);
        exit(1);
      }
    }
    state.counters["validated_proofs"] = 1;
    state.counters["validated_share_sums"] = 4;
    cudaFree(d_ys1);
    cudaFree(d_pi1);
  }

  RunTimedKernel(state, [&] {
    CUDA_CHECK((vdpf.template EvalAllMerkleGpu<16, 256>(false, k0.s0, cws, k0.tr, checks,
        cuda::std::span<int4>(d_ys, n), cuda::std::span<int4, 4>(d_pi, 4))));
  });
  state.SetItemsProcessed(state.iterations() * n);
  fss_bench::SetWork(state, {
      .keys = 1, .queries = int64_t{n}, .logical_outputs = int64_t{n},
      .output_bytes = fss_bench::CheckedMul(int64_t{n}, 16), .api_calls = 1});
  benchmark::DoNotOptimize(pi.data());

  cudaFree(d_cs);
  cudaFree(d_cws);
  cudaFree(d_ys);
  cudaFree(d_pi);
}

// --- GPU point eval benchmarks (split-form layout) ---
//
// Same workload as the per-key Eval benchmarks above (one output per key at
// one random point each), but Gen() writes the split form level-major once:
// layer i of every key adjacent, plus the packed control bits and the output
// correction marks. Each level load is then one coalesced 128B transaction per
// warp instead of 32 lines of 128B each, which removes the DRAM bound for DPF
// and DCF point evaluation. Generation is a one-time preprocessing cost outside
// the timed loop.

template <int in_bits, typename Group>
static void BM_DpfEvalPointGpu(benchmark::State &state) {
  using DpfType = fss::Dpf<in_bits, Group, fss::prg::ChaCha<2>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_tr;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_tr, sizeof(uint) * kNumKeys));

  DpfGenSplitKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_tr, data.d_seeds, data.d_alphas,
      data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  DpfType dpf{prg};

  RunTimedKernel(state, [&] {
    fss::gpu::detail::DpfEvalPointGpu<1>(false,
        {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_tr, kNumKeys},
        {data.d_xs, kNumKeys}, data.d_ys, kNumKeys, dpf);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16), .api_calls = 1});

  cudaFree(d_cws);
  cudaFree(d_tr);
}

template <int in_bits, typename Group>
static void BM_DcfEvalPointGpu(benchmark::State &state) {
  using DcfType = fss::Dcf<in_bits, Group, fss::prg::ChaCha<4>, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws, *d_vws;
  uint *d_tr;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_vws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_tr, sizeof(uint) * kNumKeys));

  DcfGenSplitKernel<in_bits, Group><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_vws, d_tr, data.d_seeds,
      data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  fss::prg::ChaCha<4> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  DcfType dcf{prg};

  RunTimedKernel(state, [&] {
    fss::gpu::detail::DcfEvalPointGpu<4>(false,
        {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_vws, (in_bits + 1) * kNumKeys},
        {d_tr, kNumKeys}, {data.d_xs, kNumKeys}, data.d_ys, kNumKeys, dcf);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16), .api_calls = 1});

  cudaFree(d_cws);
  cudaFree(d_vws);
  cudaFree(d_tr);
}

template <int in_bits, typename Group>
static void BM_HalfTreeDpfEvalPointGpu(benchmark::State &state) {
  using HtDpf = HtDpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_tr;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_tr, sizeof(uint) * kNumKeys));

  HalfTreeDpfGenSplitKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_tr, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());

  fss_test::TestCcrHash prg(0x12345678, static_cast<int>(0x9abcdef0u));
  HtDpfType<in_bits, Group> dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  RunTimedKernel(state, [&] {
    fss::gpu::detail::HalfTreeDpfEvalPointGpu<4>(false,
        {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_tr, kNumKeys},
        {data.d_xs, kNumKeys}, data.d_ys, kNumKeys, dpf);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16), .api_calls = 1});

  cudaFree(d_cws);
  cudaFree(d_tr);
}

template <int in_bits, typename Group>
static void BM_VdpfEvalPointGpu(benchmark::State &state) {
  using Vdpf = VdpfType<in_bits, Group>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_tr;
  cuda::std::array<int4, 4> *d_pi;
  cuda::std::array<int4, 4> *d_cs;
  int *d_statuses;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_tr, sizeof(uint) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_pi, sizeof(cuda::std::array<int4, 4>) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_cs, sizeof(cuda::std::array<int4, 4>) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_statuses, sizeof(int) * kNumKeys));

  VdpfGenSplitKernel<in_bits, Group>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_tr, d_cs, d_statuses, data.d_seeds, data.d_alphas, data.d_betas);
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckGenStatuses("BM_VdpfEvalPointGpu", d_statuses);

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::hash::Blake3 xor_hash{cuda::std::span<const int4, 2>(kBlake3IvInit)};
  Vdpf vdpf{prg, xor_hash, xor_hash};

  fss::gpu::detail::VdpfEvalPointGpu<1>(false,
      {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_tr, kNumKeys}, {d_cs, kNumKeys},
      {data.d_xs, kNumKeys}, data.d_ys, {d_pi, kNumKeys}, kNumKeys, vdpf);
  CUDA_CHECK(cudaDeviceSynchronize());
  CheckVdpfGpuKeySample<in_bits, Group>(state, "BM_VdpfEvalPointGpu", data, nullptr, d_cws, d_tr, d_cs, data.d_ys,
      d_pi, kVdpfSampleTids, 4);

  RunTimedKernel(state, [&] {
    fss::gpu::detail::VdpfEvalPointGpu<1>(false,
        {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_tr, kNumKeys}, {d_cs, kNumKeys},
        {data.d_xs, kNumKeys}, data.d_ys, {d_pi, kNumKeys}, kNumKeys, vdpf);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
      .output_bytes = fss_bench::CheckedMul(kNumKeys, 16), .api_calls = 1});
  fss_bench::SetPointHashWork(state, fss_bench::CheckedMul(kNumKeys, 64));

  cudaFree(d_cws);
  cudaFree(d_tr);
  cudaFree(d_pi);
  cudaFree(d_cs);
  cudaFree(d_statuses);
}

// Split-form variant for the level-major point benchmark; see DpfGenSplitKernel.
// The packed layout has no control bits, so Gen() writes only the word rows.
template <int in_bits, int out_bits>
__global__ void PackedHalfTreeDpfGenSplitKernel(int4 *cws, const int4 *seeds, const uint *alphas,
    const uint64_t *betas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  using Prg = fss_test::TestCcrHash;
  using PackedType = fss::PackedHalfTreeDpf<in_bits, out_bits, fss_test::CcrBackend<Prg>, uint>;
  Prg prg(0x12345678, static_cast<int>(0x9abcdef0u));
  PackedType dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  int4 s0s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  dpf.Gen(cuda::std::span<int4>(cws + tid, static_cast<size_t>(PackedType::kDepth) * kNumKeys + 1),
      cuda::std::span<const int4, 2>(s0s), alphas[tid], betas[tid], kNumKeys);
}

// --- PackedHalfTree DPF and HalfTree Grotto DCF point eval GPU benchmarks (owned-table AES CCR fixture) ---
//
// Both evaluate the same 1-bit beta = 1 keys. dcf times the 1[alpha <= x] share of
// HalfTreeGrottoDcfEvalPointGpu instead of the DPF output block.

template <int in_bits, bool dcf>
static void BM_PackedHalfTreePointGpu(benchmark::State &state) {
  using Prg = fss_test::TestCcrHash;
  using PackedType = fss::PackedHalfTreeDpf<in_bits, 1, fss_test::CcrBackend<Prg>, uint>;
  constexpr int kDepth = PackedType::kDepth;
  GpuData data(state, in_bits);

  std::vector<uint64_t> betas(kNumKeys, 1);
  uint64_t *d_betas_u64;
  CUDA_CHECK(cudaMalloc(&d_betas_u64, sizeof(uint64_t) * kNumKeys));
  CUDA_CHECK(cudaMemcpy(d_betas_u64, betas.data(), sizeof(uint64_t) * kNumKeys, cudaMemcpyHostToDevice));

  int4 *d_cws;
  bool *d_shares;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (kDepth + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_shares, sizeof(bool) * kNumKeys));

  PackedHalfTreeDpfGenSplitKernel<in_bits, 1>
      <<<kNumBlocks, kThreadsPerBlock>>>(d_cws, data.d_seeds, data.d_alphas, d_betas_u64);
  CUDA_CHECK(cudaDeviceSynchronize());

  Prg prg(0x12345678, static_cast<int>(0x9abcdef0u));
  PackedType dpf{fss_test::Ccr(prg), kHalfTreeHashKeyHost};
  fss::HalfTreeGrottoDcf<in_bits, fss_test::CcrBackend<Prg>, uint> grotto{fss_test::Ccr(prg), kHalfTreeHashKeyHost};

  RunTimedKernel(state, [&] {
    if constexpr (dcf) {
      fss::gpu::detail::HalfTreeGrottoDcfEvalPointGpu(false,
          {data.d_seeds0, kNumKeys}, {d_cws, (kDepth + 1) * kNumKeys}, {data.d_xs, kNumKeys}, d_shares, kNumKeys,
          grotto);
    } else {
      fss::gpu::detail::PackedHalfTreeDpfEvalPointGpu(false,
          {data.d_seeds0, kNumKeys}, {d_cws, (kDepth + 1) * kNumKeys}, {data.d_xs, kNumKeys}, data.d_ys, kNumKeys,
          dpf);
    }
  });
  if constexpr (dcf) {
    state.SetItemsProcessed(state.iterations() * kNumKeys);
    fss_bench::SetWork(state, {.keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys,
        .output_bytes = kNumKeys, .api_calls = 1});
  } else {
    state.SetItemsProcessed(state.iterations() * kNumKeys * PackedType::kLanes);
    fss_bench::SetWork(state, {.keys = kNumKeys, .queries = kNumKeys,
        .logical_outputs = fss_bench::CheckedMul(kNumKeys, PackedType::kLanes),
        .output_bytes = fss_bench::CheckedMul(kNumKeys, 16), .api_calls = 1});
  }

  cudaFree(d_betas_u64);
  cudaFree(d_cws);
  cudaFree(d_shares);
}

// --- Grotto DCF single-path point eval GPU benchmark (ChaCha<2>) ---

// Split-form variant for the level-major point benchmark; see DpfGenSplitKernel.
template <int in_bits>
__global__ void GrottoDcfGenSplitKernel(int4 *cws, uint *trs, const int4 *seeds, const uint *alphas) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= kNumKeys) return;

  fss::prg::ChaCha<2> prg(0x12345678, static_cast<int>(0x9abcdef0u));
  fss::GrottoDcf<in_bits, fss::prg::ChaCha<2>, uint> dcf{prg};
  int4 s0s[2] = {seeds[tid * 2], seeds[tid * 2 + 1]};
  dcf.Gen(cuda::std::span<int4>(cws + tid, static_cast<size_t>(in_bits) * kNumKeys + 1), trs[tid],
      cuda::std::span<const int4, 2>(s0s), alphas[tid], kNumKeys);
}

template <int in_bits>
static void BM_GrottoDcfEvalPointGpu(benchmark::State &state) {
  using Prg = fss::prg::ChaCha<2>;
  using GdcfType = fss::GrottoDcf<in_bits, Prg, uint>;
  GpuData data(state, in_bits);

  int4 *d_cws;
  uint *d_tr;
  bool *d_shares;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(int4) * (in_bits + 1) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_tr, sizeof(uint) * kNumKeys));
  CUDA_CHECK(cudaMalloc(&d_shares, sizeof(bool) * kNumKeys));

  GrottoDcfGenSplitKernel<in_bits><<<kNumBlocks, kThreadsPerBlock>>>(d_cws, d_tr, data.d_seeds, data.d_alphas);
  CUDA_CHECK(cudaDeviceSynchronize());

  GdcfType dcf{Prg(0x12345678, static_cast<int>(0x9abcdef0u))};

  RunTimedKernel(state, [&] {
    fss::gpu::detail::GrottoDcfEvalPointGpu(false,
        {data.d_seeds0, kNumKeys}, {d_cws, (in_bits + 1) * kNumKeys}, {d_tr, kNumKeys},
        {data.d_xs, kNumKeys}, d_shares, kNumKeys, dcf);
  });
  state.SetItemsProcessed(state.iterations() * kNumKeys);
  fss_bench::SetWork(state, {
      .keys = kNumKeys, .queries = kNumKeys, .logical_outputs = kNumKeys, .output_bytes = kNumKeys,
      .api_calls = 1});

  cudaFree(d_cws);
  cudaFree(d_tr);
  cudaFree(d_shares);
}

// --- Grotto DCF full-domain GPU benchmarks (ChaCha<2>) ---

template <int in_bits>
static void BM_GrottoDcfPreprocessGpu(benchmark::State &state) {
  using Prg = fss::prg::ChaCha<2>;
  using GdcfType = fss::GrottoDcf<in_bits, Prg, uint>;
  constexpr size_t N = size_t{1} << in_bits;

  GdcfType dcf{fss::prg::ChaCha<2>(0x12345678, static_cast<int>(0x9abcdef0u))};

  int4 s0s[2] = {
      {0x11111111, 0x22222222, 0x33333333, 0x44444440},
      {0x55555555, 0x66666666, 0x77777777, static_cast<int>(0x88888880u)},
  };
  uint alpha = 42;
  fss_test::ComponentKey<GdcfType, uint> k0, k1;
  fss_test::GenPair(dcf, k0, k1, cuda::std::span<const int4, 2>(s0s), alpha);

  int4 *d_cws;
  bool *d_p;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(k0.cws)));
  CUDA_CHECK(cudaMalloc(&d_p, sizeof(bool) * (2 * N - 1)));
  CUDA_CHECK(cudaMemcpy(d_cws, k0.cws, sizeof(k0.cws), cudaMemcpyHostToDevice));

  const cuda::std::span<const int4> cws(d_cws, in_bits + 1);

  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((dcf.template PreprocessGpu<16, 256>(false, k0.s0, cws, k0.tr, cuda::std::span<bool>(d_p, 2 * N - 1))));
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    CUDA_CHECK((dcf.template PreprocessGpu<16, 256>(false, k0.s0, cws, k0.tr, cuda::std::span<bool>(d_p, 2 * N - 1))));
  });
  state.SetItemsProcessed(state.iterations() * N);
  fss_bench::SetWork(state, {.keys = 1, .api_calls = 1});
  fss_bench::SetPreparedLeaves(state, int64_t{N});

  cudaFree(d_cws);
  cudaFree(d_p);
}

template <int in_bits>
static void BM_GrottoDcfEvalAllGpu(benchmark::State &state) {
  using Prg = fss::prg::ChaCha<2>;
  using GdcfType = fss::GrottoDcf<in_bits, Prg, uint>;
  constexpr size_t N = size_t{1} << in_bits;

  GdcfType dcf{fss::prg::ChaCha<2>(0x12345678, static_cast<int>(0x9abcdef0u))};

  int4 s0s[2] = {
      {0x11111111, 0x22222222, 0x33333333, 0x44444440},
      {0x55555555, 0x66666666, 0x77777777, static_cast<int>(0x88888880u)},
  };
  uint alpha = 42;
  fss_test::ComponentKey<GdcfType, uint> k0, k1;
  fss_test::GenPair(dcf, k0, k1, cuda::std::span<const int4, 2>(s0s), alpha);

  int4 *d_cws;
  bool *d_ys;
  CUDA_CHECK(cudaMalloc(&d_cws, sizeof(k0.cws)));
  CUDA_CHECK(cudaMalloc(&d_ys, sizeof(bool) * N));
  CUDA_CHECK(cudaMemcpy(d_cws, k0.cws, sizeof(k0.cws), cudaMemcpyHostToDevice));

  const cuda::std::span<const int4> cws(d_cws, in_bits + 1);

  // Warm the clocks once, see BM_HalfTreeDpfEvalAllGpu.
  CUDA_CHECK((dcf.template EvalAllGpu<16, 256>(false, k0.s0, cws, k0.tr, cuda::std::span<bool>(d_ys, N))));
  CUDA_CHECK(cudaDeviceSynchronize());

  RunTimedKernel(state, [&] {
    CUDA_CHECK((dcf.template EvalAllGpu<16, 256>(false, k0.s0, cws, k0.tr, cuda::std::span<bool>(d_ys, N))));
  });
  state.SetItemsProcessed(state.iterations() * N);
  fss_bench::SetWork(state, {
      .keys = 1, .queries = int64_t{N}, .logical_outputs = int64_t{N}, .output_bytes = int64_t{N},
      .api_calls = 1});

  cudaFree(d_cws);
  cudaFree(d_ys);
}

// --- Register all 18 benchmarks ---

// DPF (ChaCha<2>)
BENCHMARK(BM_DpfEval<20, UintGroup>)->Name("BM_DpfEval_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_DpfEval<14, UintGroup>)->Name("BM_DpfEval_Uint_ChaCha/14")->UseManualTime();
BENCHMARK(BM_DpfEval<17, UintGroup>)->Name("BM_DpfEval_Uint_ChaCha/17")->UseManualTime();
BENCHMARK(BM_DpfGen<20, UintGroup>)->Name("BM_DpfGen_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_DpfEval<20, BytesGroup>)->Name("BM_DpfEval_Bytes_ChaCha/20")->UseManualTime();

// DPF other PRG
BENCHMARK(BM_DpfEvalAes<20, UintGroup>)->Name("BM_DpfEval_Uint_AesSoft/20")->UseManualTime();

// DCF (ChaCha<4>)
BENCHMARK(BM_DcfEval<20, UintGroup>)->Name("BM_DcfEval_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_DcfGen<20, UintGroup>)->Name("BM_DcfGen_Uint_ChaCha/20")->UseManualTime();

// VDPF (ChaCha<2> + Blake3)
BENCHMARK(BM_VdpfEval<20, UintGroup>)->Name("BM_VdpfEval_Uint_ChaCha_Blake3/20")->UseManualTime();
BENCHMARK(BM_VdpfGen<20, UintGroup>)->Name("BM_VdpfGen_Uint_ChaCha_Blake3/20")->UseManualTime();

// HalfTreeDpf (owned-table AES CCR fixture)
BENCHMARK(BM_HalfTreeDpfEval<20, UintGroup>)->Name("BM_HalfTreeDpfEval_Uint_OwnedAesCcr/20")->UseManualTime();
BENCHMARK(BM_HalfTreeDpfGen<20, UintGroup>)->Name("BM_HalfTreeDpfGen_Uint_OwnedAesCcr/20")->UseManualTime();

// GPU full-domain eval
BENCHMARK(BM_HalfTreeDpfEvalAllGpu<20, UintGroup>)->Name("BM_HalfTreeDpfEvalAllGpu_Uint_OwnedAesCcr/20")->UseManualTime();
BENCHMARK(BM_DpfEvalAllGpu<20, UintGroup>)->Name("BM_DpfEvalAllGpu_Uint_ChaCha/20")->UseManualTime();

// GPU point eval (level-major layout)
BENCHMARK(BM_DpfEvalPointGpu<20, UintGroup>)->Name("BM_DpfEvalPointGpu_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_DcfEvalPointGpu<20, UintGroup>)->Name("BM_DcfEvalPointGpu_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_HalfTreeDpfEvalPointGpu<20, UintGroup>)
    ->Name("BM_HalfTreeDpfEvalPointGpu_Uint_OwnedAesCcr/20")
    ->UseManualTime();
BENCHMARK(BM_VdpfEvalPointGpu<20, UintGroup>)->Name("BM_VdpfEvalPointGpu_Uint_ChaCha_Blake3/20")->UseManualTime();
BENCHMARK(BM_PackedHalfTreePointGpu<20, false>)->Name("BM_PackedHalfTreeDpfEvalPointGpu_OwnedAesCcr/20")->UseManualTime();
BENCHMARK(BM_PackedHalfTreePointGpu<20, true>)->Name("BM_HalfTreeGrottoDcfEvalPointGpu_OwnedAesCcr/20")->UseManualTime();
BENCHMARK(BM_GrottoDcfEvalPointGpu<20>)->Name("BM_GrottoDcfEvalPointGpu_ChaCha/20")->UseManualTime();

// GPU full-domain eval (Grotto DCF)
BENCHMARK(BM_GrottoDcfPreprocessGpu<20>)->Name("BM_GrottoDcfPreprocessGpu_ChaCha/20")->UseManualTime();
BENCHMARK(BM_GrottoDcfEvalAllGpu<20>)->Name("BM_GrottoDcfEvalAllGpu_ChaCha/20")->UseManualTime();
BENCHMARK(BM_DcfEvalAllGpu<20, UintGroup>)->Name("BM_DcfEvalAllGpu_Uint_ChaCha/20")->UseManualTime();
BENCHMARK(BM_PackedHalfTreeDpfEvalAllGpu<20, 1>)->Name("BM_PackedHalfTreeDpfEvalAllGpu_OwnedAesCcr/20")->UseManualTime();
BENCHMARK(BM_VdpfEvalAllMerkleGpu<20, UintGroup>)->Name("BM_VdpfEvalAllMerkleGpu_Uint_ChaCha_Blake3/20")->UseManualTime();
