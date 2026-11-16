// SPDX-License-Identifier: Apache-2.0
/**
 * @file constraints.cuh
 * @copyright Apache License, Version 2.0. Copyright (C) 2026 Yulong Ming <i@myl7.org>.
 * @author Yulong Ming <i@myl7.org>
 */

#pragma once
#include <cstddef>
#include <type_traits>

namespace fss {

/**
 * Unsigned input storage wide enough for an input domain of in_bits bits.
 *
 * in_bits must be at least 1: a zero-bit input domain has no inputs, so it is
 * rejected instead of supported.
 * bool is excluded even though standard type traits classify it as unsigned.
 * __uint128_t is accepted explicitly because standard type traits do not
 * recognize it as unsigned in every compiler mode.
 * Schemes impose their additional algorithm-specific bit-size restrictions.
 * This constraint does not require the full domain to fit in memory.
 * @tparam In Input storage type.
 * @tparam in_bits Input domain bit size.
 * @ingroup fss_api
 */
template <typename In, int in_bits>
concept ValidForInputBits =
    in_bits >= 1 &&
    !std::is_same_v<std::remove_cv_t<In>, bool> &&
    (std::is_unsigned_v<In> || std::is_same_v<In, __uint128_t>) &&
    in_bits <= sizeof(In) * 8;

/**
 * Shared value-type constraint for the `Int` and `Uint` groups.
 *
 * bool is excluded because it does not satisfy the group law under the class
 * arithmetic. char and wchar_t are excluded because their signedness is
 * implementation-defined, so admitting them would make the accepted
 * specialization depend on the target.
 * @tparam T Value type.
 * @ingroup fss_api
 */
template <typename T>
concept ValidForIntegerGroup = std::is_integral_v<T> && !std::is_same_v<T, bool> &&
    !std::is_same_v<T, char> && !std::is_same_v<T, wchar_t>;

}  // namespace fss
