// Exercise the production build in installed Edge. Use a disposable local API for --real.
import { createServer } from 'node:http'
import { once } from 'node:events'
import assert from 'node:assert/strict'
import next from 'next'
import { chromium } from 'playwright-core'
import { sample } from './sample.mjs'

async function listen(handler) {
  const server = createServer(handler).listen(0, '127.0.0.1')
  await once(server, 'listening')
  return [server, 'http://127.0.0.1:'+server.address().port]
}

const real = process.argv.includes('--real')
let api, dashboard, app, browser
let status = 200, data = sample(), hits = 0
try {
  if (!real) {
    ;[api,process.env.INFERX_API_URL] = await listen((req,res) => {
      assert.equal(req.url,'/metrics')
      hits++
      if (status === 504) return
      res.writeHead(status, {'Content-Type':'application/json'})
      res.end(JSON.stringify(data))
    })
  }
  app = next({dev:false, hostname:'127.0.0.1', port:0})
  await app.prepare()
  let base
  ;[dashboard,base] = await listen(app.getRequestHandler())
  browser = await chromium.launch({channel:process.env.BROWSER_CHANNEL || 'msedge'})
  const page = await browser.newPage({viewport:{width:1440,height:1000}})
  const errors = []
  page.on('pageerror',e => errors.push(e.message))
  await page.goto(base)
  const see = text => page.getByText(text,{exact:true}).first().waitFor({timeout:15000})
  const click = name => page.getByRole('button',{name,exact:true}).click()
  await see('Live')
  const snapshot = async () => {
    const res = await fetch(base+'/api/metrics')
    assert.equal(res.headers.get('cache-control'),'no-store')
    assert.equal(res.status,200)
    return res.json()
  }
  const first = await snapshot()
  if (real) {
    assert.equal(first.output_tokens,0)
    await see('No samples yet')
    const reply = await fetch(process.env.INFERX_API_URL+'/v1/completions',{
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:'Qwen/Qwen2.5-0.5B-Instruct',prompt:'The capital of France is',temperature:0,max_tokens:4}),
      signal:AbortSignal.timeout(180000)
    })
    assert.equal(reply.status,200)
    const result = await reply.json()
    const last = await snapshot()
    assert.equal(last.output_tokens,result.usage.completion_tokens)
    assert.equal(last.outcomes.completed,1)
    await page.locator('.stat strong').last().filter({hasText:new RegExp('^'+last.output_tokens+' *$')}).waitFor()
    await page.locator('.charts .plot').last().waitFor()
    console.log(result.choices[0].text, last)
  } else {
    assert.deepEqual(first,data)
    await see('25%')
    await click('5 min')
    await click('TTFT')
    await see('450 ms')
    await click('Pause')
    const before = hits
    data.output_tokens = 77
    await page.waitForTimeout(1400)
    assert.equal(hits,before)
    await click('Resume')
    await see('77')
    status = 503
    await see('Model unavailable')
    await see('77')
    status = 200
    data = {}
    await see('Invalid metrics')
    status = 504
    await see('Cannot read engine metrics')
    status = 200
    data = sample()
    await see('Live')
    await see('36')
    if (process.env.CAPTURE) {
      // Feed a minute of deterministic test traffic for documentation only.
      await click('1 min')
      await click('Completion')
      for (let i=0; i<59; i++) {
        const load = Math.round(5 + 2*Math.sin(i/3) + 2*Math.cos(i/7))
        data.output_tokens += load
        data.output_tokens_per_second = Math.round(10*(5+2*Math.sin(i/5)+Math.cos(i/2)))/10
        data.queue_depth = Math.max(0,load-5)
        data.active_requests = Math.min(2,load)
        data.latency_ms = {count:8+i,p50:200+load*25,p95:400+load*40,p99:500+load*60}
        data.outcomes.completed = 8+i
        await page.waitForTimeout(1000)
      }
    }
  }
  await page.locator('.plot svg path.recharts-area-curve').first().waitFor({state:'attached'})
  for (const width of [1440,390]) {
    await page.setViewportSize({width,height:1000})
    await page.waitForTimeout(500)
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth))
    if (process.env.CAPTURE) await page.screenshot({path:'../build/overview-'+width+'.png',fullPage:true})
  }
  assert.deepEqual(errors,[])
  console.log('Dashboard browser checks passed')
} finally {
  await browser?.close()
  dashboard?.close()
  api?.close()
  await app?.close()
}
