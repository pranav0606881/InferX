import { valid } from '../../../lib/metrics.mjs'

export const dynamic = 'force-dynamic'

export async function GET() {
  const options = { cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(3000) }
  const reply = (value, status) => Response.json(value, {
    status, headers: { 'Cache-Control': 'no-store' }
  })
  try {
    const origin = process.env.INFERX_API_URL || 'http://127.0.0.1:8000'
    const response = await fetch(new URL('/metrics', origin), options)
    if (response.status === 503) return reply({error: 'Model unavailable'}, 503)
    if (!response.ok) return reply({error: 'Metrics request failed'}, 502)
    const data = await response.json()
    if (!valid(data)) return reply({error: 'Invalid metrics'}, 502)
    return reply(data, 200)
  } catch {
    return reply({error: 'Cannot read engine metrics'}, options.signal.aborted ? 504 : 502)
  }
}
