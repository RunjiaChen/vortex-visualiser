#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint32_t num_tasks;        // total thread count
  uint64_t dst_ballot_addr;  // uint32_t per task: vx_vote_ballot(1)
  uint64_t dst_lane_addr;    // uint32_t per task: vx_thread_id()
} kernel_arg_t;

#endif // _COMMON_H_
