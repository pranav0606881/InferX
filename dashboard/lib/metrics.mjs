export const outcomes = ['completed','cancelled','overloaded','invalid','failed','unavailable','slow_consumer']
export const percentiles = ['p50', 'p95', 'p99']
const amount = n => Number.isFinite(n) && n >= 0
const count = n => Number.isSafeInteger(n) && n >= 0

function validTiming(t) {
  return count(t?.count) && t.count <= 1024 && percentiles.every(k =>
    t.count === 0 ? t[k] === null : amount(t[k])) &&
    t.p50 <= t.p95 && t.p95 <= t.p99
}

export function valid(m) {
  const c = m?.kv_cache
  return count(m?.active_requests) && count(m.queue_depth) && count(m.output_tokens) &&
    amount(m.output_tokens_per_second) && outcomes.every(k => count(m.outcomes?.[k])) &&
    validTiming(m.ttft_ms) && validTiming(m.latency_ms) &&
    count(c?.total_blocks) && c.total_blocks > 0 && count(c.used_blocks) &&
    count(c.reserved_blocks) && c.used_blocks <= c.total_blocks &&
    c.reserved_blocks <= c.total_blocks && amount(c.utilization) &&
    Math.abs(c.utilization - c.used_blocks / c.total_blocks) < 1e-8
}

export function append(history, m, time) {
  const last = history.at(-1)
  const reset = last && (time <= last.time || m.output_tokens < last.output_tokens ||
    outcomes.some(k => m.outcomes[k] < last.outcomes[k]))
  const rows = reset ? [] : history.filter(r => time - r.time < 300000)
  if (rows.length && time - last.time > 2500) rows.push({time: last.time + 1000})
  return [...rows, {...m, time}].slice(-301)
}
