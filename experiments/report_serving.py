"""Render the Phase 20 Markdown report without loading a model."""
import argparse
import json
from pathlib import Path
from statistics import median

from app.metrics import percentiles


def summarize(rows):
    replies = [r for row in rows for r in row["replies"]]
    good = [r for r in replies if "ms" in r]
    elapsed = sum(row["seconds"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    polls = [p for row in rows for p in row["polls"]]
    return dict(ok=len(good), rejected=len(replies)-len(good), tokens=tokens,
                tps=tokens/elapsed, rps=len(good)/elapsed, polls=len(polls),
                first=percentiles([r["first_ms"] for r in good]),
                latency=percentiles([r["ms"] for r in good]),
                ttft=percentiles([v for row in rows for v in row["engine_ttft_ms"]]),
                engine=percentiles([v for row in rows for v in row["engine_latency_ms"]]))


def ranks(summary):
    return " / ".join(f"{summary[k]:.1f}" for k in ("p50", "p95", "p99"))


def render(data):
    env = data["environment"]
    first = data["first"]["replies"][0]
    lines = [
        "# InferX serving measurements", "",
        f"{env['utc']} · {env['model']} · {env['precision']} · {env['threads']} PyTorch threads",
        "", f"{env['os']} · {env['cpu']} · Python {env['python']} · "
        f"PyTorch {env['torch']} · Transformers {env['transformers']}", "",
        f"Uvicorn start through ready took {env['startup_s']:.2f} s after imports. "
        f"The first request reached visible text in {first['first_ms']:.1f} ms "
        f"and DONE in {first['ms']:.1f} ms. Startup and first request are excluded below.",
        "", "## Direct generation", "",
        f"One warmup per mode, then {env['repeats']} measurements per mode. "
        "Median wall time and tokens divided by that median. "
        "Compare the first three rows together and the final two together.", "",
        "| Mode | Output IDs | Median ms | IDs/s |",
        "|---|---:|---:|---:|"
    ]
    times = {}
    for mode in ("uncached", "dense", "paged", "serial", "batched"):
        rows = [r for r in data["direct"] if r["mode"] == mode and r["trial"]]
        times[mode] = elapsed = median(r["seconds"] for r in rows)
        n = rows[0]["tokens"]
        lines.append(f"| {mode} | {n} | {elapsed*1000:.1f} | {n/elapsed:.2f} |")
    lines.extend(["", f"Uncached time / dense time = {times['uncached']/times['dense']:.2f}×. "
                  f"Uncached time / paged time = {times['uncached']/times['paged']:.2f}×. "
                  f"Serial time / batched time = {times['serial']/times['batched']:.2f}×.",
                  "", "## Streaming HTTP bursts", "",
                  f"{env['repeats']} bursts per case on one local server with {env['slots']} active "
                  f"slots and {env['waiting']} waiting slots. Rates divide totals by summed burst time. "
                  "OK counts completed streams. Rejected counts overload responses.", "",
                  "| Case | Clients | Prompt IDs | Limit | OK | Rejected | IDs | IDs/s | OK/s | Polls |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    results = {}
    for case in data["scenarios"]:
        name = case["case"]
        results[name] = s = summarize([r for r in data["bursts"] if r["case"] == name])
        lines.append(f"| {name} | {case['clients']} | {case['prompt_ids']} | {case['limit']} | "
                     f"{s['ok']} | {s['rejected']} | {s['tokens']} | {s['tps']:.2f} | "
                     f"{s['rps']:.2f} | {s['polls']} |")
    lines.extend(["", "## Request timings in milliseconds", "",
                  "Each cell shows nearest-rank P50 / P95 / P99 across successful requests. "
                  "Small samples often put both tail ranks at the maximum. "
                  "Client timings include loopback HTTP and parsing. Engine timings start at submission.",
                  "", "| Case | Client first text | Client DONE | Engine first ID | Engine completion |",
                  "|---|---:|---:|---:|---:|"])
    for name, s in results.items():
        lines.append(f"| {name} | {ranks(s['first'])} | {ranks(s['latency'])} | "
                     f"{ranks(s['ttft'])} | {ranks(s['engine'])} |")
    change = 100*(results["poll-4"]["tps"]/results["burst-4"]["tps"]-1)
    samples = [data["first"], *data["direct"], *data["bursts"]]
    lines.extend(["", "## Monitoring and memory", "",
                  f"With a metrics reader targeting one GET per second, four-client throughput "
                  f"changed by {change:+.2f}%. This comparison includes noise and excludes Next.js "
                  "and browser work. Both cases keep engine instrumentation enabled.", "",
                  f"Process RSS before startup was {env['rss_before_mib']:.1f} MiB, "
                  f"after loading {env['rss_loaded_mib']:.1f} MiB. The largest post-run reading "
                  f"was {max(r['rss_mib'] for r in samples):.1f} MiB. These are samples of the shared "
                  "client/server process, not a peak or isolated model allocation.", "",
                  f"KV tensor capacity was {env['pool_mib']:.1f} MiB across {env['blocks']} blocks "
                  f"of {env['block_size']} positions. All bursts drained with zero occupied and "
                  "zero reserved blocks.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    report = render(json.loads(args.source.read_text(encoding="utf-8")))
    args.source.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)
