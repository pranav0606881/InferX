'use client'

import { useEffect, useState } from 'react'
import { Layers, Pause, Play, Activity, Timer, Clock3, Boxes, Server, ArrowUpRight } from 'lucide-react'
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip } from 'recharts'
import { append, outcomes, percentiles } from '../lib/metrics.mjs'

const colors = ['#007f77', '#5165df', '#d77b14']
const stamp = ms => new Date(ms).toTimeString().slice(0,8)
const fmt = n => n == null ? '—' : n.toLocaleString('en-US', {maximumFractionDigits:2})
const label = key => key[0].toUpperCase() + key.slice(1).replace('_',' ')

function useMetrics(paused) {
  const [rows, setRows] = useState([])
  const [status, setStatus] = useState('Connecting')
  useEffect(() => {
    if (paused) return
    const controller = new AbortController()
    let timer
    async function poll() {
      const start = performance.now()
      try {
        const res = await fetch('/api/metrics', {
          cache:'no-store', signal: AbortSignal.any([controller.signal, AbortSignal.timeout(6000)])
        })
        const data = await res.json()
        if (controller.signal.aborted) return
        if (res.ok) {
          const now = Date.now()
          setRows(prev => append(prev, data, now))
          setStatus('Live')
        } else setStatus(data.error || 'Unavailable')
      } catch {
        if (!controller.signal.aborted) setStatus('Connection lost')
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, Math.max(100, 1000 - (performance.now() - start)))
      }
    }
    setStatus('Connecting')
    poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [paused])
  return [rows, paused ? 'Paused' : status]
}

function Switch({values, value, change}) {
  return <div className="switch">{values.map(v =>
    <button key={v} aria-pressed={v === value} onClick={() => change(v)}>{v}</button>)}</div>
}

function Stat({name, value, unit, hint, icon: Icon, color}) {
  return <section className="stat" style={{'--accent':color}}>
    <h2><Icon size={17}/>{name}</h2>
    <strong>{fmt(value)} <small>{unit}</small></strong>
    <p>{hint}</p>
  </section>
}

function Plot({rows, span, fields, names, unit, id}) {
  const end = rows.at(-1)?.time
  const visible = rows.filter(r => r.time >= end - span)
  const points = visible.map(r => ({
    time:r.time, ...Object.fromEntries(fields.map((f,i) => [names[i], f(r) ?? null]))
  }))
  if (!points.some(p => names.some(n => p[n] != null)))
    return <div className="empty">No samples yet</div>
  return <div className="plot" role="group" aria-label={id + ' history in ' + unit}>
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={points} margin={{top:8,right:12,left:0,bottom:0}}>
        <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={colors[0]} stopOpacity=".21"/>
          <stop offset="100%" stopColor={colors[0]} stopOpacity=".01"/>
        </linearGradient></defs>
        <CartesianGrid vertical={false} stroke="#e2e7ed" strokeDasharray="3 4"/>
        <XAxis dataKey="time" type="number" domain={[end-span,end]} tickFormatter={stamp}
          ticks={[0,1,2,3,4].map(i => end-span*i/4).reverse()} minTickGap={14}
          tickMargin={10} axisLine={false} tickLine={false}/>
        <YAxis width={48} allowDecimals={id !== 'load'} tickFormatter={v => v >= 1000 ? fmt(v/1000)+'k' : fmt(v)}
          domain={[0, max => Math.max(1,max*1.1)]} axisLine={false} tickLine={false}/>
        <Tooltip labelFormatter={stamp} formatter={v => fmt(v)+' '+unit} isAnimationActive={false}/>
        {names.map((n,i) => <Area key={n} dataKey={n} type="linear"
          stroke={colors[i]} strokeWidth={2.3} strokeDasharray={i===2?'4 4':undefined}
          fill={names.length === 1 ? 'url(#'+id+')' : 'none'}
          isAnimationActive={false} dot={({cx,cy,index}) =>
            index === points.length-1 && Number.isFinite(cy)
              ? <circle key={index} cx={cx} cy={cy} r={3.5} fill={colors[i]} stroke="white"/>
              : <g key={index}/> } />)}
      </AreaChart>
    </ResponsiveContainer>
  </div>
}

function LoadTest({active}) {
  const [paused,setPaused] = useState(false)
  const [run,setRun] = useState(null)
  const [failed,setFailed] = useState(false)
  useEffect(() => {
    if (!active || paused) return
    const controller = new AbortController()
    let timer
    async function refresh() {
      try {
        const res = await fetch('/api/load-test', {cache:'no-store', signal:controller.signal})
        if (!res.ok) throw new Error()
        const data = await res.json()
        if (data && !Array.isArray(data.rows)) throw new Error()
        if (!controller.signal.aborted) {
          setRun(data)
          setFailed(false)
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 1000)
      }
    }
    refresh()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [active,paused])
  if (!active) return null
  return <>
    <div className="heading">
      <div><h1>LLM Responses</h1><p>Latest load test · Up to 100 responses, newest first</p></div>
      <button className="pause" onClick={() => setPaused(!paused)}>
        {paused ? <Play size={14}/> : <Pause size={14}/>}{paused?'Resume':'Pause'} responses
      </button>
    </div>
    <section className="answers">
    <div className="row"><h2>Questions and answers</h2>
      {run && <b>{run.completed} / {run.total} finished</b>}</div>
    {failed && <p role="alert">Could not refresh load test results.</p>}
    {!run && !failed && <p>Run load_test.py to see questions and answers here.</p>}
    {run && !run.rows.length && <p>Waiting for the first response…</p>}
    {run?.rows.length > 0 && <>
      <div className="feed">
        {run.rows.map(r => <article key={r.id}>
          <div className="row"><b>#{r.id} · {r.prompt}</b>
            <span>{r.seconds}s {r.error ? '· Failed' : '· '+r.tokens+' tokens'}</span></div>
          <p>{r.error || r.answer || 'Empty response'}</p>
          {r.truncated && <small>Token limit reached</small>}
        </article>)}
      </div>
    </>}
  </section></>
}

export default function Dashboard() {
  const [responses,setResponses] = useState(false)
  useEffect(() => {
    const sync = () => setResponses(window.location.hash === '#responses')
    sync()
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
  }, [])
  const [paused,setPaused] = useState(false)
  const [range,setRange] = useState('1 min')
  const [mode,setMode] = useState('Completion')
  const [rows,status] = useMetrics(paused)
  const m = rows.at(-1)
  const cache = m?.kv_cache
  const span = range === '1 min' ? 60000 : 300000
  const timing = mode === 'Completion' ? 'latency_ms' : 'ttft_ms'
  const total = m && outcomes.reduce((sum,k) => sum+m.outcomes[k],0)
  const down = !['Paused','Connecting','Live'].includes(status)
  const usage = cache && cache.utilization*100

  return <>
    <header><nav><b><Layers size={24}/>InferX</b><span className="divider"/>
      <div className="views">
        <a href="#overview" aria-current={!responses ? 'page' : undefined}>Overview</a>
        <a href="#responses" aria-current={responses ? 'page' : undefined}>LLM Responses</a>
      </div>
      <span className={'badge '+(down?'down':status==='Live'?'live':'')} role="status">{status}</span>
    </nav></header>
    <main>
      <LoadTest active={responses}/>
      {!responses && <>
      <div className="heading">
        <div><h1>Inference overview</h1>
          <p><Server size={14}/> Engine metrics · {m ? 'Last update '+stamp(m.time) : 'Waiting for first snapshot'}</p>
        </div>
        <div className="controls">
          <Switch values={['1 min','5 min']} value={range} change={setRange}/>
          <button className="pause" onClick={() => setPaused(!paused)}>
            {paused ? <Play size={14}/> : <Pause size={14}/>}{paused?'Resume':'Pause'}
          </button>
        </div>
      </div>
      {down && <aside role="alert">{m?'Stale data. Showing the last successful snapshot.':'No metrics available.'} Check the InferX API and model. Retrying automatically.</aside>}
      <div className="stats">
        <Stat name="Throughput" icon={Activity} color={colors[0]} value={m?.output_tokens_per_second}
          unit="tok/s" hint="10-second rolling rate"/>
        <Stat name="First token" icon={Timer} color={colors[1]} value={m?.ttft_ms.p50}
          unit="ms" hint={'P50 · '+fmt(m?.ttft_ms.count)+' samples'}/>
        <Stat name="Tail latency" icon={Clock3} color="#b9670c" value={m?.latency_ms.p95}
          unit="ms" hint={'P95 · '+fmt(m?.latency_ms.count)+' completions'}/>
        <Stat name="Output tokens" icon={Boxes} color="#8951bd" value={m?.output_tokens}
          hint="Since engine start"/>
      </div>
      <div className="charts">
        <section><h2>Output throughput</h2><p>Tokens per second</p>
          <Plot rows={rows} span={span} fields={[r=>r.output_tokens_per_second]} names={['Tokens']} unit="tok/s" id="throughput"/>
        </section>
        <section><div className="row"><h2>Latency</h2>
          <Switch values={['Completion','TTFT']} value={mode} change={setMode}/></div>
          <div className="legend">{percentiles.map((k,i) => <span key={k}>
            <i style={{background:colors[i]}}/>{k.toUpperCase()} <b>{fmt(m?.[timing][k])} ms</b></span>)}</div>
          <Plot rows={rows} span={span} fields={percentiles.map(k=>r=>r[timing]?.[k])}
            names={['P50','P95','P99']} unit="ms" id="latency"/>
        </section>
      </div>
      <div className="details">
        <section><h2>Request load</h2>
          <div className="legend"><span><i/>Active <b>{fmt(m?.active_requests)}</b></span>
            <span><i style={{background:colors[1]}}/>Queued <b>{fmt(m?.queue_depth)}</b></span></div>
          <Plot rows={rows} span={span} fields={[r=>r.active_requests,r=>r.queue_depth]}
            names={['Active','Queued']} unit="requests" id="load"/>
        </section>
        <section><h2>KV cache</h2>
          <div className="ring" style={{'--used':(usage||0)+'%'}}><b>{fmt(usage)}%</b></div>
          <div className="row">Used blocks <b>{fmt(cache?.used_blocks)} / {fmt(cache?.total_blocks)}</b></div>
          <div className="row">Reserved blocks <b>{fmt(cache?.reserved_blocks)}</b></div>
        </section>
        <section><div className="row"><h2>Request outcomes</h2><b>{fmt(total)} total</b></div>
          {outcomes.map((k,i) => <div key={k} className="outcome">
            {label(k)}<div><div style={{width:(total?100*m.outcomes[k]/total:0)+'%',background:colors[Math.min(i,2)]}}/></div>
            <b>{fmt(m?.outcomes[k])}</b></div>)}
        </section>
      </div>
      <footer>Target refresh · 1 second <a href="/api/metrics" target="_blank" rel="noreferrer">View JSON <ArrowUpRight size={14}/></a></footer>
      </>}
    </main>
  </>
}
