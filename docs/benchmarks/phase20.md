# InferX serving measurements

2026-12-26T16:09:27.700070+00:00 · Qwen/Qwen2.5-0.5B-Instruct · fp32 · 4 PyTorch threads

Windows-11-10.0.26300-SP0 · Intel64 Family 6 Model 170 Stepping 4, GenuineIntel · Python 3.13.14 · PyTorch 2.15.0+cpu · Transformers 5.27.0

Uvicorn start through ready took 9.97 s after imports. The first request reached visible text in 430.3 ms and DONE in 819.1 ms. Startup and first request are excluded below.

## Direct generation

One warmup per mode, then 3 measurements per mode. Median wall time and tokens divided by that median. Compare the first three rows together and the final two together.

| Mode | Output IDs | Median ms | IDs/s |
|---|---:|---:|---:|
| uncached | 8 | 1083.5 | 7.38 |
| dense | 8 | 697.3 | 11.47 |
| paged | 8 | 1167.2 | 6.85 |
| serial | 16 | 2507.1 | 6.38 |
| batched | 16 | 2079.4 | 7.69 |

Uncached time / dense time = 1.55×. Uncached time / paged time = 0.93×. Serial time / batched time = 1.21×.

## Streaming HTTP bursts

3 bursts per case on one local server with 2 active slots and 8 waiting slots. Rates divide totals by summed burst time. OK counts completed streams. Rejected counts overload responses.

| Case | Clients | Prompt IDs | Limit | OK | Rejected | IDs | IDs/s | OK/s | Polls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| burst-1 | 1 | 5 | 4 | 3 | 0 | 12 | 6.13 | 1.53 | 0 |
| burst-2 | 2 | 5 | 4 | 6 | 0 | 24 | 8.65 | 2.16 | 0 |
| burst-4 | 4 | 5 | 4 | 12 | 0 | 48 | 8.68 | 2.17 | 0 |
| burst-8 | 8 | 5 | 4 | 24 | 0 | 96 | 8.03 | 2.01 | 0 |
| burst-12 | 12 | 5 | 4 | 30 | 6 | 120 | 7.79 | 1.95 | 0 |
| long-input | 1 | 69 | 4 | 3 | 0 | 12 | 2.25 | 0.56 | 0 |
| long-output | 1 | 5 | 8 | 3 | 0 | 24 | 5.39 | 0.67 | 0 |
| poll-4 | 4 | 5 | 4 | 12 | 0 | 48 | 7.64 | 1.91 | 8 |

## Request timings in milliseconds

Each cell shows nearest-rank P50 / P95 / P99 across successful requests. Small samples often put both tail ranks at the maximum. Client timings include loopback HTTP and parsing. Engine timings start at submission.

| Case | Client first text | Client DONE | Engine first ID | Engine completion |
|---|---:|---:|---:|---:|
| burst-1 | 225.4 / 225.5 / 225.5 | 634.7 / 699.6 / 699.6 | 218.9 / 220.1 / 220.1 | 629.6 / 693.9 / 693.9 |
| burst-2 | 292.0 / 293.2 / 293.2 | 909.4 / 954.2 / 954.2 | 283.0 / 284.3 / 284.3 | 901.9 / 945.5 / 945.5 |
| burst-4 | 299.3 / 1226.6 / 1226.6 | 950.3 / 1896.4 / 1896.4 | 289.1 / 1199.8 / 1199.8 | 941.0 / 1869.7 / 1869.7 |
| burst-8 | 1264.5 / 3433.5 / 3434.4 | 1963.5 / 4175.5 / 4176.1 | 1248.1 / 3409.0 / 3410.1 | 1945.4 / 4151.9 / 4153.1 |
| burst-12 | 2479.4 / 4816.7 / 4817.9 | 3234.7 / 5547.5 / 5548.2 | 2455.2 / 4784.0 / 4786.6 | 3211.6 / 5514.9 / 5517.6 |
| long-input | 1262.0 / 1321.8 / 1321.8 | 1771.6 / 1814.1 / 1814.1 | 1254.7 / 1316.9 / 1316.9 | 1764.8 / 1809.2 / 1809.2 |
| long-output | 222.9 / 223.9 / 223.9 | 1446.3 / 1590.6 / 1590.6 | 217.0 / 218.1 / 218.1 | 1441.0 / 1586.2 / 1586.2 |
| poll-4 | 400.6 / 1411.1 / 1411.1 | 1087.6 / 2228.3 / 2228.3 | 387.7 / 1394.3 / 1394.3 | 1074.4 / 2214.5 / 2214.5 |

## Monitoring and memory

With a metrics reader targeting one GET per second, four-client throughput changed by -12.02%. This comparison includes noise and excludes Next.js and browser work. Both cases keep engine instrumentation enabled.

Process RSS before startup was 244.3 MiB, after loading 2304.9 MiB. The largest post-run reading was 2319.0 MiB. These are samples of the shared client/server process, not a peak or isolated model allocation.

KV tensor capacity was 96.0 MiB across 256 blocks of 16 positions. All bursts drained with zero occupied and zero reserved blocks.
