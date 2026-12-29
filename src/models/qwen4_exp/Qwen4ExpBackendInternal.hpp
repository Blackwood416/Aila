#pragma once

#include <array>

namespace aila::q4e_detail {

// D1 (opt-in, default off): decode layer-boundary experiments.
// The adaptive decode CPU cold route can be classified and started as soon as
// the router wait returns (instead of inside RunResidentDecode below), giving
// the CPU worker the shared-expert submission block as extra lead time. The
// stash is written in Forward and consumed once by RunResidentDecode for the
// same layer; any mismatch fails closed instead of silently changing rows.
inline thread_local int d1_stash_layer = -1;
inline thread_local int d1_stash_cpu_count = -1;
inline thread_local bool d1_stash_valid = false;
inline thread_local std::array<int, 16> d1_stash_ids{};
inline thread_local std::array<int, 16> d1_stash_ranks{};

} // namespace aila::q4e_detail
