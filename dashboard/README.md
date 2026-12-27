# Monitoring dashboard

[Project overview](../README.md) · [Page components](app/page.jsx) · [Browser checks](tests/browser.mjs)

**Overview** tracks output rate, active and waiting jobs, latency percentiles, cache occupancy and outcomes. [LLM Responses](http://127.0.0.1:3000/#responses) displays up to 100 recent results from the host load client, newest first.

| Browser route | Data source | Failure behavior |
|---|---|---|
| [`/api/metrics`](app/api/metrics/route.js) | FastAPI snapshot validated by [metrics.mjs](lib/metrics.mjs) | The page retains the last reading and marks it stale. |
| [`/api/load-test`](app/api/load-test/route.js) | [Load client](../load_test.py) snapshot in the parent build directory | A missing file returns null. An unreadable snapshot returns 503. |

## Run without Docker

Start the [local API](../docs/engineering-log.md#phase-19--nextjs-monitoring-dashboard) first. In a second PowerShell terminal, use Node.js 22 from the repository root.

```powershell
Set-Location dashboard
npm.cmd ci
npm.cmd test
npm.cmd run build
npm.cmd start
```

Open [localhost:3000](http://127.0.0.1:3000). Use `npm.cmd run dev` for development. To test the production build against simulated traffic and outages, run `npm.cmd run smoke` with Edge installed.

The browser polls its own origin. Only the Next.js server needs `INFERX_API_URL`. The deployment sets it to the Compose service address. Local load-test answers may contain sensitive text, so keep the dashboard on loopback.
