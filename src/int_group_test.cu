#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <random>
#include <cstdint>
#include <cstring>
#include <limits>
#include <fss/dpf.cuh>
#include <fss/group/int.cuh>
#include <fss/group/uint.cuh>
#include <fss/prg/chacha.cuh>
#include "core_api_test_helpers.cuh"

using Int8Group = fss::group::Int<int8_t>;
using Int16Group = fss::group::Int<int16_t>;
using Int32Group = fss::group::Int<int32_t>;
using Int64Group = fss::group::Int<int64_t>;

template <typename T>
concept IntElement = requires { typename fss::group::Int<T>; };
static_assert(IntElement<int8_t>);
static_assert(IntElement<signed char>);
static_assert(IntElement<int>);
static_assert(!IntElement<unsigned char>);
static_assert(!IntElement<bool>);
static_assert(!IntElement<char>);
static_assert(!IntElement<wchar_t>);

// Helper to generate a random clamped int4 (LSB of .w cleared).
static int4 RandomClampedInt4(std::mt19937 &gen) {
  std::uniform_int_distribution<int> dis;
  return {dis(gen), dis(gen), dis(gen), dis(gen) & ~1};
}

template <typename Group>
class IntGroupAxiomTest : public ::testing::Test {
protected:
  static constexpr int kTrials = 100;
  std::mt19937 gen;

  void SetUp() override {
    std::random_device rd;
    gen.seed(rd());
  }

  Group RandomElement() {
    return Group::From(RandomClampedInt4(gen));
  }

  void ExpectEqual(const Group &lhs, const Group &rhs) {
    int4 l = lhs.Into();
    int4 r = rhs.Into();
    EXPECT_EQ(memcmp(&l, &r, sizeof(int4)), 0);
  }
};

using IntGroupTypes = ::testing::Types<Int8Group, Int16Group, Int32Group, Int64Group>;
TYPED_TEST_SUITE(IntGroupAxiomTest, IntGroupTypes);

// (a + b) + c == a + (b + c)
TYPED_TEST(IntGroupAxiomTest, Associativity) {
  for (int i = 0; i < this->kTrials; i++) {
    auto a = this->RandomElement();
    auto b = this->RandomElement();
    auto c = this->RandomElement();
    this->ExpectEqual((a + b) + c, a + (b + c));
  }
}

// a + 0 == a and 0 + a == a
TYPED_TEST(IntGroupAxiomTest, Identity) {
  TypeParam zero;
  for (int i = 0; i < this->kTrials; i++) {
    auto a = this->RandomElement();
    this->ExpectEqual(a + zero, a);
    this->ExpectEqual(zero + a, a);
  }
}

// a + (-a) == 0 and (-a) + a == 0
TYPED_TEST(IntGroupAxiomTest, Inverses) {
  TypeParam zero;
  for (int i = 0; i < this->kTrials; i++) {
    auto a = this->RandomElement();
    this->ExpectEqual(a + (-a), zero);
    this->ExpectEqual((-a) + a, zero);
  }
}

// Independently encode a 64-bit value as a clamped block, mirroring the Uint boundary checks.
static int4 BoundaryBlock(uint64_t x) {
  return {static_cast<int>(x & 0xffffffffU), static_cast<int>(x >> 32), 0, 0};
}

static void ExpectBoundaryBlock(const int4 &actual, const int4 &expected) {
  EXPECT_EQ(actual.x, expected.x);
  EXPECT_EQ(actual.y, expected.y);
  EXPECT_EQ(actual.z, expected.z);
  EXPECT_EQ(actual.w, expected.w);
}

TEST(IntGroupEncoding, NegativeValuesMapToHighHalf) {
  // The paper maps {-N/2, ..., -1} to {N/2, ..., N - 1} and keeps the MSB as the sign.
  // For N = 256: 0x80..0xff decode to -128..-1 and re-encode unchanged.
  EXPECT_EQ(Int8Group::From(BoundaryBlock(0x80)).Value(), -128);
  EXPECT_EQ(Int8Group::From(BoundaryBlock(0xff)).Value(), -1);
  EXPECT_EQ(Int8Group::From(BoundaryBlock(0x81)).Value(), -127);
  EXPECT_EQ(Int8Group::From(BoundaryBlock(0x7f)).Value(), 127);
  ExpectBoundaryBlock(Int8Group::From(BoundaryBlock(0xfb)).Into(), BoundaryBlock(0xfb));
  // For N = 2^32 the same mapping holds across the full low word.
  EXPECT_EQ(Int32Group::From(BoundaryBlock(0x80000000U)).Value(), std::numeric_limits<int32_t>::min());
  EXPECT_EQ(Int32Group::From(BoundaryBlock(0xffffffffU)).Value(), -1);
  ExpectBoundaryBlock(Int32Group::From(BoundaryBlock(0x80000000U)).Into(), BoundaryBlock(0x80000000U));
}

TEST(IntGroupEncoding, RoundTripsThroughTheBlock) {
  const int8_t values8[] = {-128, -100, -1, 0, 1, 99, 127};
  for (int8_t v : values8) {
    Int8Group g = Int8Group::From(BoundaryBlock(static_cast<uint8_t>(v)));
    EXPECT_EQ(g.Value(), v);
    ExpectBoundaryBlock(g.Into(), BoundaryBlock(static_cast<uint8_t>(v)));
  }
  const int64_t values64[] = {-1, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
  for (int64_t v : values64) {
    const auto u = static_cast<uint64_t>(v);
    const int4 buf = BoundaryBlock(u);
    EXPECT_EQ(Int64Group::From(buf).Value(), v);
    ExpectBoundaryBlock(Int64Group::From(buf).Into(), buf);
  }
}

// The group addition is unsigned addition modulo N on the two's complement
// representation, per the paper's remark that signed and unsigned arithmetic
// of the same bitwidth coincide under this encoding.
static void ExpectIntSumMatchesUintSum(uint64_t ua, uint64_t ub, int bits) {
  const uint64_t mask = bits == 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
  const int4 a = BoundaryBlock(ua & mask);
  const int4 b = BoundaryBlock(ub & mask);
  int4 int_sum, uint_sum;
  switch (bits) {
    case 8:
      int_sum = (Int8Group::From(a) + Int8Group::From(b)).Into();
      uint_sum = (fss::group::Uint<uint8_t>::From(a) + fss::group::Uint<uint8_t>::From(b)).Into();
      break;
    case 16:
      int_sum = (Int16Group::From(a) + Int16Group::From(b)).Into();
      uint_sum = (fss::group::Uint<uint16_t>::From(a) + fss::group::Uint<uint16_t>::From(b)).Into();
      break;
    case 32:
      int_sum = (Int32Group::From(a) + Int32Group::From(b)).Into();
      uint_sum = (fss::group::Uint<uint32_t>::From(a) + fss::group::Uint<uint32_t>::From(b)).Into();
      break;
    default:
      int_sum = (Int64Group::From(a) + Int64Group::From(b)).Into();
      uint_sum = (fss::group::Uint<uint64_t>::From(a) + fss::group::Uint<uint64_t>::From(b)).Into();
      break;
  }
  ExpectBoundaryBlock(int_sum, uint_sum);
}

TEST(IntGroupAddition, MatchesUnsignedAdditionOnTheRepresentation) {
  std::mt19937_64 gen(std::random_device{}());
  for (int i = 0; i < 100; ++i) {
    ExpectIntSumMatchesUintSum(gen(), gen(), 8);
    ExpectIntSumMatchesUintSum(gen(), gen(), 16);
    ExpectIntSumMatchesUintSum(gen(), gen(), 32);
    ExpectIntSumMatchesUintSum(gen(), gen(), 64);
  }
  // Fixed operands with nonzero high words cover the 64-bit path deterministically.
  ExpectIntSumMatchesUintSum(0xfedcba9876543210ULL, 0x123456789abcdef0ULL, 64);
}

TEST(IntGroupAddition, SignedSumsHoldWithinRange) {
  // Inside [-N/2, N/2) the wrapped sum is the signed sum.
  EXPECT_EQ((Int8Group::From(BoundaryBlock(0xfb)) + Int8Group::From(BoundaryBlock(3))).Value(), -2);
  EXPECT_EQ((Int8Group::From(BoundaryBlock(0xff)) + Int8Group::From(BoundaryBlock(2))).Value(), 1);
  EXPECT_EQ((Int8Group::From(BoundaryBlock(120)) + Int8Group::From(BoundaryBlock(7))).Value(), 127);
}

TEST(IntGroupAddition, WrapsAtSignedBoundaries) {
  // The top value plus one wraps to zero, and min plus min wraps to zero.
  EXPECT_EQ((Int8Group::From(BoundaryBlock(0xff)) + Int8Group::From(BoundaryBlock(1))).Value(), 0);
  EXPECT_EQ((Int8Group::From(BoundaryBlock(127)) + Int8Group::From(BoundaryBlock(1))).Value(), -128);
  EXPECT_EQ((Int8Group::From(BoundaryBlock(0x80)) + Int8Group::From(BoundaryBlock(0x80))).Value(), 0);
  // The inverse of the minimum is itself, because -(-N/2) = N/2 = -N/2 mod N.
  EXPECT_EQ((-Int8Group::From(BoundaryBlock(0x80))).Value(), -128);
  EXPECT_EQ((-Int8Group::From(BoundaryBlock(0))).Value(), 0);
}

// The group composes with the DPF scheme: the shares of every point sum to the
// signed beta at alpha and to the identity elsewhere.
TEST(IntGroupDpf, SumsToSignedBetaAtAlpha) {
  using Prg = fss::prg::ChaCha<2>;
  using Scheme = fss::Dpf<4, Int8Group, Prg, uint8_t>;
  constexpr uint8_t kAlpha = 9;
  constexpr int8_t kBeta = -100;

  std::mt19937 gen(std::random_device{}());
  std::uniform_int_distribution<int> dis;
  int4 s0s[2] = {{dis(gen), dis(gen), dis(gen), dis(gen) & ~1},
      {dis(gen), dis(gen), dis(gen), dis(gen) & ~1}};
  // beta's two's complement byte 0x9c is the clamped-block encoding of -100.
  const int4 b_buf = BoundaryBlock(0x9c);

  Scheme dpf{Prg{0x12345678, static_cast<int>(0x9abcdef0u)}};
  fss_test::ComponentKey<Scheme, uint8_t> k0, k1;
  fss_test::GenPair(dpf, k0, k1, cuda::std::span<const int4, 2>(s0s, 2), kAlpha, b_buf);

  for (uint8_t x = 0; x < 16; ++x) {
    const int4 y0 = fss_test::EvalKey(dpf, false, k0, x);
    const int4 y1 = fss_test::EvalKey(dpf, true, k1, x);
    const int8_t sum = (Int8Group::From(y0) + Int8Group::From(y1)).Value();
    if (x == kAlpha) EXPECT_EQ(sum, kBeta) << "x=" << +x;
    else EXPECT_EQ(sum, 0) << "x=" << +x;
  }
}
