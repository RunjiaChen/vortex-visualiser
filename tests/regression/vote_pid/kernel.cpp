#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Every thread votes TRUE and records the ballot it observed plus its own
// logical lane id.
//
// vx_intrinsics.h documents vx_vote_ballot as "a bitmask of the warp, with
// bit i set if lane i's predicate is true". With every lane voting true the
// documented result is therefore (1 << NUM_THREADS) - 1 for every thread,
// independent of how the warp is split into SIMD packets.
//
// The lane id is recorded alongside because the ballot is a per-warp value:
// grouping observations by lane is what exposes a per-packet (PID) numbering
// difference, which is invisible if you only look at thread 0.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto dst_ballot = reinterpret_cast<uint32_t*>(arg->dst_ballot_addr);
    auto dst_lane   = reinterpret_cast<uint32_t*>(arg->dst_lane_addr);

    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    dst_ballot[gid] = (uint32_t)vx_vote_ballot(1);
    dst_lane[gid]   = (uint32_t)vx_thread_id();
}
