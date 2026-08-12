#include <iostream>
#include <unistd.h>
#include <string.h>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <map>
#include <set>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                                   \
  do {                                                                    \
    int _ret = (_expr);                                                   \
    if (0 == _ret) break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, _ret);                   \
    cleanup();                                                            \
    exit(-1);                                                             \
  } while (false)

static const char* kernel_file = "kernel.vxbin";

static vx_device_h device        = nullptr;
static vx_buffer_h dst_ballot_bf = nullptr;
static vx_buffer_h dst_lane_bf   = nullptr;
static vx_queue_h  queue         = nullptr;
static vx_module_h module_       = nullptr;
static vx_kernel_h kernel        = nullptr;
static kernel_arg_t kernel_arg   = {};

static void show_usage() {
  std::cout << "Vortex vote_pid test (VOTE.BAL lane numbering).\n"
            << "Usage: [-k kernel] [-h help]\n";
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

static void cleanup() {
  if (device) {
    if (dst_ballot_bf) vx_buffer_release(dst_ballot_bf);
    if (dst_lane_bf)   vx_buffer_release(dst_lane_bf);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection\n";
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES,   &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS,   &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  uint32_t num_tasks = (uint32_t)(num_cores * num_warps * num_threads);
  uint32_t buf_bytes = num_tasks * sizeof(uint32_t);

  std::cout << "num_cores=" << num_cores
            << " num_warps=" << num_warps
            << " num_threads=" << num_threads
            << " num_tasks=" << num_tasks << "\n";

  kernel_arg.num_tasks = num_tasks;

  RT_CHECK(vx_buffer_create(device, buf_bytes, VX_MEM_WRITE, &dst_ballot_bf));
  RT_CHECK(vx_buffer_create(device, buf_bytes, VX_MEM_WRITE, &dst_lane_bf));
  RT_CHECK(vx_buffer_address(dst_ballot_bf, &kernel_arg.dst_ballot_addr));
  RT_CHECK(vx_buffer_address(dst_lane_bf,   &kernel_arg.dst_lane_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "start device\n";
  vx_event_h launch_ev = nullptr, read_ev_b = nullptr, read_ev_l = nullptr;
  uint32_t grid_dim[1], block_dim[1];
  RT_CHECK(vx_device_max_occupancy_grid(device, 1, &num_tasks, grid_dim, block_dim));
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_dim[0];
    li.block_dim[0] = block_dim[0];
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<uint32_t> h_ballot(num_tasks);
  std::vector<uint32_t> h_lane(num_tasks);
  RT_CHECK(vx_enqueue_read(queue, h_ballot.data(), dst_ballot_bf, 0, buf_bytes, 1, &launch_ev, &read_ev_b));
  RT_CHECK(vx_enqueue_read(queue, h_lane.data(),   dst_lane_bf,   0, buf_bytes, 1, &launch_ev, &read_ev_l));
  RT_CHECK(vx_event_wait_value(read_ev_l, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev_l);
  vx_event_release(read_ev_b);
  vx_event_release(launch_ev);

  // The DOCUMENTED contract: every lane voted true, so every thread must see
  // the full warp-wide mask. Asserting the documentation rather than either
  // model's behaviour is deliberate: if the two models disagree, both fail
  // here while printing DIFFERENT observed values, which shows RTL != SimX and
  // neither-matches-the-docs in a single run.
  uint32_t expected = (num_threads >= 32) ? 0xffffffffu
                                          : ((1u << (uint32_t)num_threads) - 1u);

  // A ballot is a per-warp value, so every task sharing a logical lane must
  // observe the same thing. Grouping by lane is what makes a per-packet
  // numbering difference visible.
  std::map<uint32_t, std::set<uint32_t>> per_lane;
  for (uint32_t i = 0; i < num_tasks; ++i) {
    per_lane[h_lane[i]].insert(h_ballot[i]);
  }

  printf("\nexpected ballot (documented, all lanes true) = 0x%08x\n", expected);
  printf("lane  observed ballot(s)\n");
  printf("----  ------------------\n");
  for (auto& kv : per_lane) {
    printf("%4u ", kv.first);
    for (auto b : kv.second) printf(" 0x%08x", b);
    if (kv.second.size() == 1 && *kv.second.begin() == expected) printf("   ok");
    else printf("   MISMATCH (expected 0x%08x)", expected);
    printf("\n");
  }

  int errors = 0;
  for (uint32_t i = 0; i < num_tasks; ++i) {
    if (h_ballot[i] != expected) {
      if (errors < 8)
        printf("BALLOT error task=%u lane=%u: expected=0x%08x got=0x%08x\n",
               i, h_lane[i], expected, h_ballot[i]);
      ++errors;
    }
  }

  cleanup();

  printf("ballot errors = %d / %u\n", errors, num_tasks);
  if (errors != 0) {
    std::cout << "Found " << errors << " errors!\nFAILED!\n";
    return 1;
  }
  std::cout << "PASSED!\n";
  return 0;
}
