"""Send concurrent requests to a running local InferX server."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
import json
import random
from pathlib import Path
import sys
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:8000/v1/chat/completions"
RESULTS = Path(__file__).resolve().parent / "build" / "load_test.json"
TOTAL_REQUESTS = 50
CONCURRENT_REQUESTS = 5
PROMPTS = [
    "Explain artificial intelligence.",
    "What is machine learning?",
    "Explain quantum computing.",
    "What is a transformer?",
    "Explain neural networks.",
    "What is Python?",
    "Explain cloud computing.",
    "What is deep learning?",
    "Explain operating systems.",
    "What is a GPU?",
]


def send_request(prompt, max_tokens):
    body = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "Explain clearly in two or three complete paragraphs. "
             "Include a simple example and finish with a complete sentence."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    request = Request(URL, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    start = perf_counter()
    try:
        with urlopen(request, timeout=1200) as response:
            data = json.load(response)
        tokens = data["usage"]["completion_tokens"]
        choice = data["choices"][0]
        answer = choice["message"]["content"]
        if type(tokens) is not int or tokens < 0 or not isinstance(answer, str):
            raise ValueError("Invalid completion")
        return dict(seconds=round(perf_counter()-start, 2), tokens=tokens,
                    answer=answer, truncated=choice.get("finish_reason") == "length")
    except HTTPError as exc:
        exc.close()
        error = f"HTTP {exc.code} {exc.reason}"
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        error = str(exc)
    return dict(seconds=round(perf_counter()-start, 2), error=error)


def publish(rows, completed, total):
    # Replace a complete snapshot so a concurrent dashboard read never sees half a JSON file.
    try:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        temp = RESULTS.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(rows=rows, completed=completed, total=total)), encoding="utf-8")
        temp.replace(RESULTS)
    except OSError as exc:
        print(f"Dashboard update failed: {exc}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=TOTAL_REQUESTS)
    parser.add_argument("--workers", type=int, default=CONCURRENT_REQUESTS)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    if min(args.requests, args.workers) < 1 or not 1 <= args.max_tokens <= 2048:
        parser.error("Use positive requests and workers, and 1-2048 max tokens.")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(f"Sending {args.requests} requests with up to {args.workers} workers to {URL} "
          f"(max {args.max_tokens} output tokens per answer)")
    rows = []
    publish(rows, 0, args.requests)
    start = perf_counter()
    success = total_tokens = 0
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        jobs = {}
        for index in range(1, args.requests + 1):
            prompt = random.choice(PROMPTS)
            jobs[pool.submit(send_request, prompt, args.max_tokens)] = (index, prompt)
        for completed, job in enumerate(as_completed(jobs), 1):
            index, prompt = jobs[job]
            row = dict(id=index, prompt=prompt, **job.result())
            if "error" not in row:
                success += 1
                total_tokens += row["tokens"]
                status = f"SUCCESS | {row['tokens']} tokens"
                if row["truncated"]:
                    status += " | Token limit reached"
                output = "Answer: " + (row["answer"] or "(empty response)")
            else:
                status = "FAILED"
                output = row["error"]
            print(f"\nRequest {index} | {row['seconds']}s | {status}\nQuestion: {prompt}\n{output}", flush=True)
            rows.insert(0, row)
            del rows[100:]
            publish(rows, completed, args.requests)
    except KeyboardInterrupt:
        print("Stopping queued requests. Waiting for active requests to finish.")
        return 130
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    elapsed = perf_counter() - start
    print(f"Successful: {success} | Failed: {args.requests - success} | "
          f"Total time: {elapsed:.2f}s | Output: {total_tokens / elapsed:.2f} tokens/s")
    return int(success != args.requests)


if __name__ == "__main__":
    raise SystemExit(main())
