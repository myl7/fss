// SPDX-License-Identifier: Apache-2.0
/**
 * @file group/int.cuh
 * @copyright Apache License, Version 2.0. Copyright (C) 2026 Yulong Ming <i@myl7.org>.
 * @author Yulong Ming <i@myl7.org>
 */

#pragma once
#include <fss/constraints.cuh>
#include <fss/group.cuh>
#include <fss/group/uint.cuh>
#include <cuda_runtime.h>
#include <type_traits>

namespace fss::group {

/**
 * Signed integers with addition modulo $2^{sizeof(T) * 8}$ as a group.
 * @ingroup fss_api
 *
 * The elements are the $sizeof(T) * 8$-bit signed integers $S_N = \{-N/2, ..., 0, ..., N/2 - 1\}$ with $N = 2^{sizeof(T) * 8}$.
 * Following the signed-integer encoding of the paper (@ref int "1", Section 2.1), an element is encoded into $\mathbb{Z}_N$ or $U_N$ using 2's complement notation or a mod $N$ operation:
 * the positive values $\{0, ..., N/2 - 1\}$ map to themselves and the negative values $\{-N/2, ..., -1\}$ map to $\{N/2, ..., N - 1\}$, so the MSB of the representation is the sign bit.
 * The group addition is unsigned addition modulo $N$ on that representation, which makes addition and subtraction over signed integers identical to the corresponding unsigned operations of the same bitwidth (@ref int "1", Sections 2.1 and 6.3).
 * A sum outside $[-N/2, N/2)$ wraps around $N$ instead of matching the signed sum.
 *
 * From() applies the backward mapping $y \mapsto y - MSB(y) \cdot N$ from $U_N$ to $S_N$, and Into() applies the forward mapping $x \mapsto x \bmod N$.
 * Both only use the low $sizeof(T)$ bytes of the block, like Uint does.
 * Unlike Uint, there is no modulus template parameter: the encoding above is defined for $N = 2^{sizeof(T) * 8}$ only.
 *
 * The block encoding of an element is bit-identical to $Uint<make\_unsigned\_t<T>>$ with the default modulus, and this class stores one such value and forwards every group operation to it.
 * What the class adds is the signed reading of the stored value: Value() returns it as $T$, so callers working with signed values read shares as signed integers directly.
 *
 * @tparam T Type to store the value. From int8_t to int64_t. char and wchar_t are rejected because their signedness is implementation-defined.
 *
 * ## References
 *
 * 1. Elette Boyle, Nishanth Chandran, Niv Gilboa, Divya Gupta, Yuval Ishai, Nishant Kumar, Mayank Rathee: Function Secret Sharing for Mixed-Mode and Fixed-Point Secure Computation. EUROCRYPT (2) 2021: 871-900. <https://doi.org/10.1007/978-3-030-77886-6_30>. <https://eprint.iacr.org/2020/1392>. @anchor int
 */
template <typename T>
  requires(ValidForIntegerGroup<T> && std::is_signed_v<T> && sizeof(T) <= 8)
class Int {
public:
  // Groupable interface.

  /** Return the group sum, the wrapped sum of both values in two's complement. */
  __host__ __device__ Int operator+(Int rhs) const { return Int(impl_ + rhs.impl_); }

  /** Return the additive inverse. */
  __host__ __device__ Int operator-() const { return Int(-impl_); }

  /** Construct the additive identity. */
  __host__ __device__ Int() : impl_() {}

  /** Convert a clamped block to a group element by reading the low bytes as two's complement. */
  __host__ __device__ static Int From(int4 buf) { return Int(Underlying::From(buf)); }

  /** Encode this group element as a clamped block in two's complement. */
  __host__ __device__ int4 Into() const { return impl_.Into(); }

  // Additional public API.
  /** Return a copy of the underlying signed integer value. */
  __host__ __device__ T Value() const { return static_cast<T>(impl_.Value()); }

private:
  using Underlying = Uint<std::make_unsigned_t<T>>;

  Underlying impl_;

  __host__ __device__ explicit Int(Underlying impl) : impl_(impl) {}
};
static_assert(Groupable<Int<int8_t>>);
static_assert(Groupable<Int<int16_t>>);
static_assert(Groupable<Int<int32_t>>);
static_assert(Groupable<Int<int64_t>>);

}  // namespace fss::group
