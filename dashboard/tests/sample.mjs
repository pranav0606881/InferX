export function sample() {
  return {
    active_requests:1, queue_depth:2, output_tokens:36, output_tokens_per_second:3.6,
    outcomes:{completed:8,cancelled:1,overloaded:2,failed:0,invalid:0,unavailable:0,slow_consumer:0},
    kv_cache:{total_blocks:256, used_blocks:64, reserved_blocks:80, utilization:.25},
    ttft_ms:{count:9,p50:120,p95:250,p99:450},
    latency_ms:{count:8,p50:400,p95:600,p99:900}
  }
}
