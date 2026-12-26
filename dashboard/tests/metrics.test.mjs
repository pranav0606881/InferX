import test from 'node:test'
import assert from 'node:assert/strict'
import { append, valid } from '../lib/metrics.mjs'
import { sample } from './sample.mjs'

test('empty percentiles remain distinct from a zero duration', () => {
  const m = sample()
  assert.ok(valid(m))
  m.ttft_ms = {count:0,p50:null,p95:null,p99:null}
  assert.ok(valid(m))
  m.ttft_ms.p50 = 0
  assert.equal(valid(m), false)
})

test('invalid counts, durations, cache and outcomes are rejected', () => {
  for (const change of [
    m => m.queue_depth = -1, m => m.active_requests = .5,
    m => m.latency_ms.p99 = 1, m => m.ttft_ms.p50 = null,
    m => m.kv_cache.utilization = 25, m => delete m.outcomes.failed,
    m => m.output_tokens_per_second = Infinity
  ]) {
    const m = sample()
    change(m)
    assert.equal(valid(m), false)
  }
  assert.equal(valid(null), false)
})

test('bounded history, missing observations and counter resets', () => {
  const m = sample()
  let rows = []
  for (let i=0;i<400;i++) rows = append(rows,m,i*1000)
  assert.equal(rows.length,300)
  rows = append(rows,m,405000)
  assert.equal(rows.at(-2).output_tokens,undefined)
  assert.equal(append(rows,{...m,output_tokens:0},406000).length,1)
  assert.equal(append(rows,m,0).length,1)
  assert.equal(append(rows,{...m,outcomes:{...m.outcomes,completed:0}},406000).length,1)
})
