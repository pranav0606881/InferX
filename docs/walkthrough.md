# InferX · Code walkthrough

[Phase 20 performance benchmarks](#29-phase-20-inference-performance-benchmarks)

[Phase 19 monitoring dashboard](#28-phase-19-nextjs-monitoring-dashboard)

[Phase 18 live inference metrics](#27-phase-18-live-inference-metrics)

[Phase 17 Intel GPU and NPU](#26-phase-17-intel-gpu-and-npu-feasibility) · [Phase 16 CPU INT8](#25-phase-16-weight-only-int8)

[Phase 15 streaming and cancellation](#24-phase-15-streaming-and-cancellation)

[Phase 14 HTTP serving](#23-phase-14-http-serving)

[Phase 13 Python and C++ integration](#22-phase-13-python-and-c-integration)

[Phase 12.5 mixed batching](#21-phase-125-mixed-batching)

[Phase 12 continuous batching](#20-phase-12-continuous-batching)

[Phase 5.4 QKV](#12-phase-54-qkv-projections) · [Phase 5.3 RMSNorm](#11-phase-53-rmsnorm)

[Phase 5.2](#10-phase-52-tokenization-and-tensors) | **Phase 5.1** · [One-minute revision](#9-phase-51-inspecting-qwen) · [Configuration](#read-the-inspector) · [Transformer](#inside-one-decoder-layer) · [Memory](#count-the-parameters) · [Next token](#from-logits-to-text) · [Self-check](#quick-self-check)

[Project status](../README.md) · [Run commands and measurements](../README.md#phase-4-experiment-log) · [Roadmap](../README.md#milestone-roadmap)

**Sabse pehle ek distinction.** Day 3 tak humne model ko memory mein load kiya tha. Phase 4 mein hum alag programs se study kar rahe hain ki multiple tasks kaise schedule hote hain. Abhi benchmark chalane par Qwen load nahi hota. Isliye 33 ms mein prime counting complete hone ka matlab 33 ms mein AI response milna nahi hai.

Source aur guide ko side by side kholo. Har section mein pehle entry point dekho, phir function call follow karo. Line numbers current source ke hain. Code badalne par function names se bhi navigate kar sakte ho.

## 1. Entry points

### Kaunsa file pehle chalta hai?

Project folder ka apna execution order nahi hota. Command decide karti hai ki control kahan se start hoga. Ye commands project root se run hoti hain.

| Command | Sabse pehle kya hota hai? | Program kahan rukta hai? |
|---|---|---|
| `python tests/test_model_run.py` | Script imports ModelLoader, then calls main | Model details ya failure print karke exit |
| `python -m uvicorn app.main:app` | Uvicorn imports app/main.py and finds the FastAPI object named app | HTTP requests ka wait karta hai, Ctrl+C se stop |
| `python -m experiments.concurrency.baseline` | Python loads baseline.py and calls its main | One-worker aur three-worker reports |
| `python -m experiments.concurrency.cpu_bound` | Python imports run_burst from baseline, then calls cpu_bound.main | Three configurations ka comparison |
| `.\build\cpu_bound.exe` | Compiled C++ program enters main | 15 successful trials ke baad exit 0, verification fail hone par exit 1 |

Python commands ke liye project environment activate karo ya `python` ki jagah `.\.venv\Scripts\python.exe` use karo. API command requires Uvicorn. Model script ko first load par weights download karne pad sakte hain. C++ executable ko pehle [build](../README.md#reproduce-from-the-repository-root) karo.

### Day 1 · Ek request ko follow karo

Open [request.py](../app/request.py) and [scheduler.py](../app/scheduler.py). Ye small example hai. Isse server automatically start nahi hota.

```python
from app.request import Request
from app.scheduler import RequestQueue

queue = RequestQueue()
first = Request("101", "Hello")
second = Request("102", "Hello")
queue.enqueue(first)
queue.enqueue(second)
result = queue.dequeue()
print(result.request_id)
```

| Statement | Front se back tak queue | Reason |
|---|---|---|
| RequestQueue() | [] | Constructor ek empty deque banata hai |
| Request(...) | [] | Object create hua, queue mein insert abhi baaki hai |
| enqueue(first) | [101] | append right end par add karta hai |
| enqueue(second) | [101, 102] | Same prompt ko ID distinguish karti hai |
| dequeue() | [102] | popleft ne 101 remove karke return kiya |
| print(...) | [102] | Output 101 hai, ID string hai |

Ek aur dequeue se 102 milega. Uske baad dequeue returns None. Caller ko empty case handle karna hai. Deque ke dono ends par insert/remove O(1) hai. Queue mein n pending requests ke liye O(n) references store honge.

**Concurrency risk.** Maan lo queue mein sirf A hai. T1 empty check karta hai. T2 bhi check karta hai. T1 A remove karta hai. Ab T2 popleft kare toh empty deque par IndexError aa sakta hai. Check aur remove ko ek protected operation banana hoga. Current experiment mein main thread akela dequeue karta hai.

### Day 2 · API aur tokenizer ke alag paths

Historical snapshot of the original echo exercise. [Phase 14](#23-phase-14-http-serving) replaces the handler and engine below.

[main.py](../app/main.py) import hote hi FastAPI object create hota hai. Decorator POST /generate ko handler se register karta hai. Handler ka body request aane par execute hota hai.

1. Client sends `{"prompt":"Hello"}`. [GenerateRequest](../app/schemas.py) missing values ko max_tokens 100 aur temperature 0.7 deta hai.
2. Agar max_tokens 0 ho, validation fail hoti hai. FastAPI ka normal validation response HTTP 422 hai. Ye code se expected behavior hai. Is walkthrough mein live HTTP test run nahi hua.
3. Valid input par handler `GenerateResponse(text=request.prompt)` banata hai. Expected JSON is `{"text":"Hello"}`. [Engine.generate](../app/engine.py) bhi echo karta hai, lekin current handler us method ko call nahi karta.
4. Future integration mein ID generate karke sampling settings bhi preserve karni hongi. Current internal Request mein sirf request_id aur prompt hain. Sirf in do fields ko copy karne par temperature aur max_tokens lose ho jayenge.

[tokenizer.py](../app/tokenizer.py) ko separately trace karo. Fresh SimpleTokeniser par `build_vocab("Red blue RED")` run karne ka dry run:

| Word | Forward lookup | Reverse lookup |
|---|---|---|
| red | red → 0 | 0 → red |
| blue | blue → 1 | 1 → blue |
| red again | Pehle se present, ID same | Koi change nahi |

`encode("BLUE red")` returns [1, 0]. Decode karne par "blue red" aata hai. Original capitalization aur spaces restore nahi hote. Unknown word ya ID par ValueError aata hai. SimpleTokenizer aur SimpleTokeniser same class ke do names hain. Qwen ke embedding rows uske pretrained vocabulary se linked hain, isliye yeh educational IDs Qwen ko directly pass nahi karte.

### Day 3 · Disk, RAM aur inference

[Test script](../tests/test_model_run.py) → [ModelLoader](../app/model_loader.py) → Hugging Face tokenizer and weights → CPU → metadata.

| Step | State after the step | Why it matters |
|---|---|---|
| Constructor | device is cpu, tokenizer and model are None | Object banana aur weights load karna separate operations hain |
| AutoTokenizer.from_pretrained | Matching tokenizer available | Prompt ko trained vocabulary ki IDs milengi |
| AutoModelForCausalLM.from_pretrained | Float32 parameters loaded | 494,032,768 × 4 bytes / 1024³ ≈ 1.84 GiB for parameters alone |
| model.to(device) | Model placed on configured device | Future input tensors ko compatible device par rakhna hoga |
| model.eval() | Evaluation behavior enabled | Gradient tracking separately control karni hoti hai |
| is_loaded() | True if both references exist | Forward pass, generated token ya output quality verify nahi hoti |
| Exception path | Both references reset to None, load_model returns False | Half-loaded object ko ready treat nahi karte |
| Script exit | Process memory released | Disk cache reh sakti hai. Persistent server ko model apne process mein retain karna padega |

## 2. Python baseline

Open [baseline.py](../experiments/concurrency/baseline.py). **Pehle lines 101–102 dekho**, phir main at line 86. Python top se imports aur definitions execute karta hai. Function body call hone par chalti hai.

```text
main
  run_burst(requests, simulate, 1)   → process → simulate → sleep
  print_results
  run_burst(requests, simulate, 3)   → pool.submit → process → simulate → sleep
  print_results
```

### Follow request B

| Lines | Statement or operation | B ke saath kya hota hai? |
|---|---|---|
| 3–10 | Imports and delays | B ki value 0.05 seconds hai. Dictionary create hone se sleep nahi chalta |
| 86–90 | Build requests | Loop B ko Request("B", "Simulated wait") banata hai |
| 92–98 | Call run_burst twice | Same requests use hote hain. Har call mein nayi queue banti hai |
| 36–45 | Validate, enqueue, record arrival | B second position par hai. Clock queue bharne ke baad start hota hai |
| 47–52 | One worker | Main thread pehle A finish karta hai, phir B dequeue karta hai |
| 26–33 | process | Start record karo, work(request) call karo, finish record karo |
| 21–23 | simulate | B ke liye sleep(0.05). OS wake-up thoda late bhi ho sakta hai |
| 13–18 | Timing constructor | Wait aur service store hote hain. Latency ek baar calculate hoti hai |
| 54–66 | Three workers | B ko submit karne ke liye A ka finish hona zaroori nahi hai |
| 69–83 | Print measurements | Seconds ko 1000 se multiply karke ms mein display karte hain |

**Three names jo confuse kar sakte hain.** Request ek task hai. Work ek function hai jo task par chalega. Worker ek execution unit hai jo function ko call karega. Single-worker branch current thread use karti hai. Pool branch maximum three worker threads allow karti hai.

### Function pass karna aur call karna

```python
work = simulate
request = Request("B", "Simulated wait")
work(request)
```

First line sirf function ka reference assign karti hai. Last line usko execute karti hai. Agar argument mein `simulate()` likh diya toh Python run_burst mein enter karne se pehle function call karega aur missing request ka TypeError milega. `simulate(request)` likhne par sleep immediately chalega aur return value None hogi. Baad mein None ko function ki tarah call karna fail hoga. Clock ke liye bhi same rule apply hota hai. Default `clock=perf_counter` ek function hai. `clock()` timestamp deta hai.

### Two loops kyun hain?

1. Main thread FIFO se request remove karta hai. `pool.submit(process, request, work, arrival, clock)` ek job schedule karta hai. Return object ko Future kehte hain. Ye pending, running ya finished task ko represent karta hai.
2. Pehla loop sab jobs submit karta hai. Job A first submit hui toh B aur C uske saath overlap kar sakti hain.
3. Doosra loop `job.result()` call karta hai. Agar A pending hai toh main thread wait karega. Meanwhile B aur C finish ho sakti hain. Exception aayi toh result() usko caller tak propagate karega.
4. Results list A, B, C order mein rahegi. Completion order ideally B, C, A ho sakta hai. With block exit par executor shutdown aur cleanup handle karta hai.

**Common bug.** Agar submit karte hi usi loop mein result() wait kar liya, toh next request submit hone se pehle current request finish ho jayegi. Three workers available hote hue bhi execution effectively sequential ho sakta hai.

### Stopwatch ka dry run

Illustrative times in milliseconds, overhead zero assume kiya hai.

| Mode | Request | Arrival | Start | Finish | Wait | Service | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| One | A | 0 | 0 | 300 | 0 | 300 | 300 |
| One | B | 0 | 300 | 350 | 300 | 50 | 350 |
| One | C | 0 | 350 | 450 | 350 | 100 | 450 |
| Three | A | 0 | 0 | 300 | 0 | 300 | 300 |
| Three | B | 0 | 0 | 50 | 0 | 50 | 50 |
| Three | C | 0 | 0 | 100 | 0 | 100 | 100 |

B ka wait = start − arrival. Service = finish − start. Latency = finish − arrival. Single worker par B ki 350 ms latency mein sirf 50 ms uska khud ka work hai. Baaki 300 ms A ke peeche wait hai. Isko head-of-line blocking kehte hain.

Same arrival ke kaaran burst duration maximum latency hai. Three workers mein last printed row C ki 100 ms hai, lekin A 300 ms par finish hota hai. Throughput = 3 / 0.300 = 10 requests per second for this ideal burst. Agar arrivals different hon, first arrival se last finish tak interval calculate karo.

**Current source vs earlier notes.** Simplified file mein explicit while loops, submit, result aur normal Timing class use hote hain. Purane generator, yield, pool.map aur property version ko current control flow mein mat dhundo. Simplified rerun mein 451.5 ms aur 301.6 ms record hue. [Original measurements](../README.md#phase-4-experiment-log) alag run se hain.

## 3. Python CPU work

Open [cpu_bound.py](../experiments/concurrency/cpu_bound.py). **Python benchmark kyun banaya?** Sleep experiment se pata chala ki blocked tasks ka wait overlap ho sakta hai. Ab same thread harness ko arithmetic denge. Is comparison se workload ka effect samajh aata hai. Phir C++ mein same arithmetic chalakar native worker scaling dekhenge.

### Actual execution order

| Lines | What executes | Detail |
|---|---|---|
| 3–12 | Imports and constants | Importing baseline defines run_burst. Its main guard is false during import. Underscores in 500_000 are digit separators |
| 61–62 → 42–44 | Enter main | Print interpreter version and GIL status. Reference starts at None because no result exists yet |
| 45–48 | Outer and inner loops | Workers 1, 2, 4. Each configuration gets a fresh samples list and five runs. The underscore variable means the repetition index is unused |
| 29–31 | run_once | Create 16 Request objects and 16 zero counts. IDs are strings to match the existing Request class. Prompt is unused here |
| 33–35 | Define compute | Defining the function schedules no work. It retains access to limit and counts from this run |
| 37–39 | Start timer, call run_burst, return | Baseline calls process, which invokes compute(request). Timing rows are ignored here. Results travel back through counts |
| 15–26 | count_primes | Check each number in the assigned interval. Count it only if no divisor was found |
| 49–53 | Validate | First run becomes the reference. Each run must have the right total and the same per-chunk counts. A new list per run keeps the reference intact |
| 54–58 | Summarize | Save the one-worker median and divide it by each configuration's median to get speedup |

### Trace chunk 2 in both languages

Python stores the ID as "2". C++ gets 2 directly from its loop. Dono ka calculation same hai.

```text
chunk  = 2
start  = 2 × 500000 / 16 = 62500
stop   = 3 × 500000 / 16 = 93750
first  = 62500
last   = 93749
output = counts[2]
```

Python uses integer floor division (//). C++ uses integer division here. Inputs nonnegative hain, isliye boundaries match karti hain. Start included hai aur stop excluded. Chunk 3 exactly 93750 par start hoga. Last chunk ka stop 500000 hai.

**Agar limit evenly divide nahi hoti?** Example mein 10 numbers ko 3 chunks mein baanto. Boundaries 0, 3, 6, 10 milengi. Ranges [0,3), [3,6), [6,10) hain. Agar pehle fixed size 10 // 3 = 3 calculate karke har chunk ko sirf 3 numbers diye, toh number 9 miss ho jayega.

### Python ke compact expressions ko kaise padhein

Line 30 ki list comprehension ka simple equivalent:

```python
requests = []
for i in range(CHUNKS):
    request = Request(str(i), "")
    requests.append(request)
```

Lines 20–25 mein else, while loop ka hai. Agar divisor mil gaya toh break hota hai, else skip hota hai. Agar loop condition naturally false hui toh else mein count increment hota hai. Iska simpler mental model ye hai:

```python
is_prime = True
divisor = 2
while divisor * divisor <= n:
    if n % divisor == 0:
        is_prime = False
        break
    divisor += 1

if is_prime:
    count += 1
```

Ye snippet original loop ke andar n ≥ 2 assume karta hai. Number 2 ke liye first comparison 4 ≤ 2 false hai, isliye 2 count hota hai. Number 49 ke liye divisor 7 test karna zaroori hai. Agar ≤ ko < kar diya toh 49 galti se prime count ho jayega.

### GIL ko experiment se connect karo

**Concurrency** mein multiple tasks ek overlapping time interval mein progress karte hain. **Parallel execution** mein different execution resources ek hi instant par work karte hain. Ek core par 5 seconds network wait aur 3 seconds CPU work overlap karke roughly 5 seconds le sakte hain. Usi core par 5 aur 3 seconds ka pure CPU work roughly 8 seconds lega, plus overhead.

Is machine par Python 3.13.14 ne GIL enabled report kiya. Ek interpreter mein ek time par ek thread Python bytecode execute karta hai. Sleep ke dauran GIL release ho sakta hai. Trial division repeatedly Python arithmetic karta hai, isliye threads ko baar-baar interpreter access chahiye. Lock handoffs aur scheduling ka extra cost aa sakta hai. Timings alone se exact overhead breakdown nahi milta.

GIL ko application lock assume mat karo. Queue check aur removal ke beech state change ho sakti hai. Native libraries bhi GIL release kar sakti hain. Qwen ke liye actual CPU utilization aur PyTorch thread settings measure karni hongi.

## 4. Cpp and OpenMP

Open [cpu_bound.cpp](../cpp/experiments/cpu_bound.cpp). **Reading order** — main at 46 → parallel block at 72 → count_primes at 31 → is_prime at 12 → return to 88 → verify at 98 → summarize at 138.

### Build aur run mein difference

[Exact PowerShell commands](../README.md#reproduce-from-the-repository-root) project root se run karo. Compile stage source ko object file mein convert karti hai. Link stage compiled code ko OpenMP runtime se connect karke executable banati hai. Benchmark tab start hota hai jab executable run karte ho.

| Flag or file | Kaam |
|---|---|
| -std=c++14 | C++ language version select karta hai |
| -O2 | Compiler optimizations enable karta hai. Performance compare karte waqt flags same rakho |
| -Wall -Wextra | Potential mistakes ke liye compiler warnings enable karte hain |
| -fopenmp | Compiler OpenMP directives process karta hai |
| -c | Object file banao, linking baad mein hogi |
| -lgomp | GNU OpenMP runtime link karta hai |
| -o | Output ka path specify karta hai |

**OpenMP kya provide karta hai?** Compiler directive parallel region aur loop identify karti hai. Runtime team arrange karta hai, workers ko iterations assign karta hai aur synchronization handle karta hai. OpenMP ka fork ek thread team start karne ka model hai. Yahan separate processes create nahi hote. Team reuse possible hai.

### Lines 1–44 · Ingredients aur prime check

| Lines | Meaning |
|---|---|
| 1–4 | algorithm gives sort, iomanip gives setprecision, iostream gives cout and cerr, omp.h declares runtime functions |
| 6–9 | LIMIT is exclusive. CHUNK_COUNT fixes the work partition. EXPECTED_PRIMES is the correctness check. RUN_COUNT fixes five samples per configuration |
| 12–17 | is_prime returns a boolean. Reject numbers below 2 before checking divisors |
| 19–25 | Try divisor 2, 3, 4 and so on while its square is at most number. Remainder zero means a factor was found. Return false immediately |
| 27–28 | No divisor found, so return true |
| 31–34 | count_primes starts a new local count at zero for each call |
| 35–41 | Visit each number from start through stop − 1. Increment count only when is_prime returns true |
| 43–44 | Return the count for this chunk. The caller stores it in counts[chunk] |

**Why square root?** Agar n = a × b aur dono factors √n se bade hain toh product n se bada ho jayega. Isliye composite n ka kam se kam ek factor √n tak milta hai. One number ka worst-case O(√n), full range ka upper bound O(N√N). Current limit par divisor square int mein fit hota hai. Much larger inputs ke liye overflow avoid karne ko wider arithmetic ya divisor ≤ number / divisor use karo.

**Small manual trace.** Imagine a call to count_primes(7, 11). Ye explanation ke liye example hai.

| Number | Divisors actually tested | Return | Running count |
|---|---|---|---:|
| 7 | 2, then 3² exceeds 7 | true | 1 |
| 8 | 2 divides exactly | false | 1 |
| 9 | 2 fails, 3 divides exactly | false | 1 |
| 10 | 2 divides exactly | false | 1 |

11 check nahi hota. Function 1 return karta hai. Multiple threads same function use karte hain, lekin har invocation ke number, divisor aur count alag hain.

### Lines 46–70 · Loops ke andar kya reset hota hai?

| Lines | Variable or call | Lifetime and purpose |
|---|---|---|
| 46–49 | main, omp_set_dynamic(0) | Runtime ko automatic team-size adjustment disable karne ko bolte hain. Actual count phir bhi verify karte hain |
| 51 | workerCounts | test 0 selects 1, test 1 selects 2, test 2 selects 4 workers |
| 52–53 | referenceCounts, baselineMs | Outer loop ke bahar hain, so all configurations share the same correctness reference and performance baseline |
| 55 | fixed and setprecision(2) | Print two decimal places. Calculations retain their original precision |
| 58–62 | test, workers, timesMs, totalPrimes | Each configuration gets a fresh five-slot timing array |
| 64–67 | run, counts, actualWorkers | Each trial gets 16 zeroed result slots and a fresh team-size check |
| 70 | startTime | Wall-clock timer starts after resetting the arrays |

**Three loop variables ko mix mat karo.** Test selects team size. Run selects repetition. Chunk selects numerical range. Three configurations × five trials = 15 measurements. Har measurement mein 16 ranges hain, so successful program mein count_primes 240 baar call hota hai.

### Lines 72–90 · Four workers ka actual execution model

```text
main thread records startTime
               |
        parallel region
        T0   T1   T2   T3
               |
      one thread records team size
         all reach the barrier
               |
     16 loop iterations shared across team
               |
      all chunk writes complete
               |
main thread records endTime
```

**Line 72 — parallel num_threads(workers).** Four workers request karne par original thread team ka member hota hai. Four additional threads plus one main assume mat karo. Team ke sab members parallel block mein enter karte hain.

**Lines 75–78 — single.** Runtime ek member choose karta hai. Ye member omp_get_num_threads() ka result actualWorkers mein write karta hai. Ye member T0 hona necessary nahi hai. Single ke end par default implicit barrier hai. Baaki members ko wait karna pad sakta hai. Agar sabhi threads same ordinary variable mein unsynchronized write karein, same value bhi C++ data race ban sakti hai.

**Lines 81–82 — omp for schedule(dynamic, 1).** Parallel directive team banati hai. For directive loop ka kaam baantti hai. For directive remove ki toh har team member poora loop independently chalayega aur same slots par writes race karengi. Dynamic schedule mein team ka free member ek aur iteration leta hai. Yahan 1 means one loop iteration, jisme 31,250 numbers hain.

| Thread availability, illustrative only | Assigned loop iteration | Written slot |
|---|---:|---|
| T0 starts | 0 | counts[0] |
| T1 starts | 1 | counts[1] |
| T2 starts | 2 | counts[2] |
| T3 starts | 3 | counts[3] |
| T1 finishes first | 4 | counts[4] |
| T0 finishes next | 5 | counts[5] |

Real assignment vary karega. Thread ID ko output index banane se ek thread apne pehle chunk ka result overwrite kar sakta hai. Isliye output index chunk number hai.

**Lines 84–88 — partition and store.** Chunk 2 ke liye count_primes(62500, 93750) call hota hai. Har thread ke start aur stop private hain. Counts array shared hai. Har iteration ek unique element write karti hai. Shared array safe tab hai kyunki concurrent writes alag elements par hain aur final reads synchronization ke baad hoti hain.

**Lines 89–90 — synchronization.** Loop end par implicit barrier hai. Parallel region close hone par team ka work complete ho chuka hai. Ab main thread poora array safely read kar sakta hai. Workers ko har run mein destroy karke recreate karna runtime ki requirement nahi hai.

| Two similar terms | Difference |
|---|---|
| omp_set_dynamic(0) | Team mein kitne threads honge, uske automatic adjustment ko control karta hai |
| schedule(dynamic, 1) | Existing team mein next iteration kaun lega, usko control karta hai |

**Static scheduling kab try karein?** Agar iterations nearly equal cost ki hain, fixed assignment dispatch overhead kam kar sakta hai. Prime checks vary karte hain. Even numbers jaldi reject hote hain aur large primes zyada divisors test karte hain. Dynamic schedule choose karne ka reason load balance hai. Static-vs-dynamic comparison abhi measure nahi hua.

### Lines 93–158 · Result par trust kaise karein?

| Lines | Check or calculation | What can go wrong |
|---|---|---|
| 93–95 | End minus start gives seconds. Multiply by 1000 to store ms at timesMs[run] | Seconds aur milliseconds mix hue toh 1000× reporting error |
| 98–102 | Compare actualWorkers with workers | Runtime ne requested team size provide nahi ki. Program error print karke exit 1 karega |
| 104–108 | Reset totalPrimes and add 16 result slots | Reset skip hua toh next run mein pichhla total add ho jayega |
| 110–114 | Check known total 41,538 | Missing work, extra work ya wrong prime logic detect ho sakta hai |
| 117–123 | First one-worker trial copies all counts into referenceCounts | Baseline ki per-chunk values baad mein overwrite nahi honi chahiye |
| 124–135 | Compare each later chunk against that reference | Ek chunk ka +1 aur doosre ka −1 total mein hide ho sakta hai |
| 138–141 | Sort five times. Index 0 gives min, 5 / 2 gives index 2 for median, index 4 gives max | Even sample count par conventional median ke liye middle two values ka average chahiye |
| 143–148 | Save one-worker median. Divide by current median | Baseline har configuration par reset kar di toh speedup hamesha 1× dikhega |
| 150–155 | Print worker count, total, range, median and speedup | Output timing region ke bahar hai |
| 158 | Return 0 after all configurations succeed | Exit code 0 confirms these checks, not every possible input |

**Reference aur baseline ka difference.** ReferenceCounts correctness compare karta hai. BaselineMs time compare karta hai. Agar first run mein hi systematic error hai, repeated agreement usko prove nahi kar sakta. Known total aur independent boundary tests isliye valuable hain. Python tests ka pass hona C++ helpers ka independent unit test nahi hai.

## 5. Results and interview practice

### Measured results ko kaise explain karein

Simplified C++ source ka recorded run. Each row summarizes five measurements. Ye actual output values hain.

| Workers | Min ms | Median ms | Max ms | Speedup | Primes |
|---:|---:|---:|---:|---:|---:|
| 1 | 112 | 120 | 124 | 1.00× | 41,538 |
| 2 | 63 | 67 | 75 | 1.79× | 41,538 |
| 4 | 30 | 33 | 41 | 3.64× | 41,538 |

- **Speedup** = 120 / 33 ≈ 3.64×. Same workload ko one-worker run ke comparison mein kitni jaldi finish kiya?
- **Elapsed time reduction** = (120 − 33) / 120 × 100 = 72.5%. Ye speedup se alag metric hai.
- **Parallel efficiency** = (120 / 33) / 4 × 100 ≈ 90.9%. Ye speedup divided by worker count hai. Isse CPU utilization directly measure nahi hota.
- **Variation** — Earlier run used 114 / 29 ≈ 3.93×. Different runs ke numerator aur denominator mix mat karo. Five trials se code rewrite ka causal performance effect establish nahi hota.

**Timing boundaries matter.** Python CPU timer starts before run_burst and stops after it returns. Queue construction, executor creation, scheduling and shutdown usmein included hain. C++ timer surrounds the parallel region, including team setup and synchronization. Validation, sorting aur printing baad mein hoti hai. Native runtime workers reuse kar sakta hai. Comparison mein pehle har implementation ko apne one-worker baseline se compare karo.

### Test code ko bhi padhna

| File | What it proves | What remains open |
|---|---|---|
| [test_scheduler.py](../tests/test_scheduler.py) | FIFO, empty queue, size | Multiple consumers ki safety |
| [test_tokenizer.py](../tests/test_tokenizer.py) | Vocabulary, encode, decode, unknown input | Pretrained Qwen tokenizer behavior |
| [test_concurrency_baseline.py](../tests/test_concurrency_baseline.py) | Fake timestamps verify arithmetic. A two-party barrier verifies overlapping jobs. Empty input and invalid worker count covered | CPU parallel speedup or server load capacity |
| [test_cpu_bound.py](../tests/test_cpu_bound.py) | Python checks half-open intervals, squares and uneven partitions with 1, 2, 4 workers | C++ helper unit coverage, negative limits, large-input overflow |

**Barrier test ka idea.** Pehla worker tab tak return nahi kar sakta jab tak second worker same barrier tak na aa jaaye. Agar submission accidentally sequential ho jaaye, first job timeout karegi. Is test ko pass karne ke liye overlapping jobs chahiye. Machine ko arbitrary millisecond deadline beat karne ki zarurat nahi hai.

### Debugging checklist

| Symptom | First thing to inspect |
|---|---|
| Python cannot import app | Project root aur selected interpreter verify karo. Module commands ke liye -m use karo |
| Three workers still take about 450 ms for sleeps | Check ki job.result() submission loop ke andar toh nahi aa gaya |
| Threaded prime counting slows down | Printed GIL status dekho. CPU-bound Python aur blocked sleep ka behavior alag hai |
| Linker reports missing pthread | README ka tested two-stage compile and link command use karo. Local compiler probe also failed for std::thread |
| Correct total, chunk mismatch | Start/stop boundaries aur output index inspect karo |
| Zero or unrealistic timings | Timer units aur work size check karo. Zero median se speedup meaningful nahi hai |

### Interview answers

**Why Python and C++ both?** “I first tested whether Python threads could overlap blocked work. Then I kept the Python harness and replaced sleeping with arithmetic. Finally I measured the same arithmetic with native workers. This separated the scheduling question from the choice of implementation language.”

**Why a custom pool after OpenMP?** “OpenMP distributes a known set of loop iterations. A server accepts requests over time. I want explicit control over admission, queue limits, cancellation and shutdown. The pool now handles bounded admission and shutdown. Cancellation remains future work. I will measure its benefit before connecting it to inference.”

**Which result can you defend?** “On my CPU, four OpenMP workers reduced the median for a fixed prime-counting workload from 120 ms to 33 ms. All trials returned 41,538 primes. I haven't measured Qwen generation throughput yet.”

**What would you measure next?** “I would first verify correctness under multiple producers and consumers. For inference I would track queue delay, time to first token, tokens per second and high-percentile latency with fixed prompts and generation limits. I would record PyTorch's native thread count to detect oversubscription.”

## 6. Race conditions and synchronization

**Status** — Counter experiment compile aur verify ho gaya. Queue ka dry run future pool ka design example hai.

### Last request ka owner kaun hai?

[RequestQueue.dequeue](../app/scheduler.py#L10) mein empty check aur popleft alag steps hain. [run_burst](../experiments/concurrency/baseline.py#L56) mein submitting thread dono steps karta hai. Future pool mein imagine karo ki workers khud queue se kaam lete hain.

| Step | T1 | T2 | Queue |
|---|---|---|---|
| 1 | Check kiya, A available hai | — | [A] |
| 2 | — | Check kiya, A available hai | [A] |
| 3 | A remove kiya | — | [] |
| 4 | — | popleft par IndexError | [] |

Step 2 par T2 ka observation sahi tha. Usne A reserve nahi kiya tha. Agar T2 ka check step 3 ke baad hota toh woh None return karta. Jab correctness threads ke steps ke order par depend kare, us bug ko **race condition** kehte hain.

**Mutex** ek lock hai jise ek waqt par ek thread hold kar sakta hai. Same queue ke sab users same mutex follow karein. Lock ke andar protected steps ko **critical section** kehte hain. T1 lock le, check kare, A ko apne local task mein le, queue se remove kare aur lock release kare. T2 ab lock lekar fresh check karega. Empty queue par nonblocking dequeue empty result dega. Blocking worker wait karega.

Task execute karne se pehle lock chhodo. Agar A 300 ms leta hai aur B already queued hai, lock hold karne se T2 ko B nikaalne ke liye bhi A ka wait karna padega.

### Counter se C++ memory rules samjho

[count_primes](../cpp/experiments/cpu_bound.cpp#L31) mein har call ka apna count hai. [Line 88](../cpp/experiments/cpu_bound.cpp#L88) par har chunk ek distinct int mein likhta hai. Parallel region complete hone ke baad main thread sum karta hai. Is design mein har prime par lock lene ki zarurat nahi padti.

Ab imagine karo do workers ek shared completed counter ko ek-ek baar increment karte hain. Read, add aur write ko conceptual steps samjho. Compiler ke exact instructions vary kar sakte hain.

| Step | T1 | T2 | Shared value |
|---|---|---|---:|
| 1 | Read 10 | — | 10 |
| 2 | — | Read 10 | 10 |
| 3 | Local result 11 | Local result 11 | 10 |
| 4 | Write 11 | — | 11 |
| 5 | — | Write 11 | 11 |

Expected 12 tha. Ek update lose ho gaya. Ordinary C++ int par different threads ke conflicting accesses mein kam se kam ek write ho, kam se kam ek access non-atomic ho aur dono ke beech happens-before ordering na ho, toh **data race** hai. Happens-before matlab language ke rules se ek operation doosre se pehle ordered hai. Same mutex ka unlock aur uske baad successful lock aisi ordering de sakte hain. Data race se undefined behavior hota hai, isliye table possible outputs ki guarantee nahi deti.

### Lost update experiment

Open [lost_update.cpp](../cpp/experiments/lost_update.cpp). Dono workers dono counters ko ek-ek baar increment karte hain. Do separate counters use karne se beech mein reset ya extra synchronization nahi chahiye.

| Lines | Kya hota hai aur kyun |
|---|---|
| 6–11 | Dynamic team adjustment disable karo. Parallel block ke bahar banaye dono counters shared hain. Dono 10 se start hote hain. |
| 13–18 | Two workers request karo. `single` ki wajah se sirf ek member actual team size record karta hai. Iske baad dono members remaining block chalate hain. |
| 20–23 | Block ke andar har worker ki apni localCopy hai. Atomic read sirf next statement protect karta hai. |
| 25–26 | Barrier par pehle pahunchne wala worker doosre ka wait karta hai. Ab dono copies 10 hain. Yahan barrier jaan-boojhkar problematic order reproduce karta hai. |
| 28–30 | Har worker privately 11 calculate karta hai. Atomic write old value ko replace karta hai. Doosri write bhi 11 hai. |
| 32–35 | Atomic update poora increment protect karta hai. Pehla increment 10 ko 11 aur doosra 11 ko 12 banata hai. Kaun pehle aaya, farq nahi padta. |
| 37–58 | Parallel region ke baad actual worker count verify karo. Agar split result 11 ya atomic result 12 se alag ho toh program failure report karta hai. |

**Interview question — Barrier hata dein toh kya bug fix hoga?** Agar T1 ki write ke baad T2 read kare toh 12 mil sakta hai. Dono pehle read karein toh 11 ab bhi possible hai. Barrier hataane se guarantee khatam hoti hai. Correct fix poore increment ko atomic banana hai.

PowerShell mein project root se run karo. MinGW ke two-stage build ka reason [README](../README.md#reproduce-from-the-repository-root) mein hai.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
g++ -std=c++14 -O2 -Wall -Wextra -fopenmp -c cpp/experiments/lost_update.cpp -o build/lost_update.o
g++ build/lost_update.o -lgomp -o build/lost_update.exe
.\build\lost_update.exe
```

Observed output on MinGW GCC 6.3.0, exit code 0

```text
Workers: 2
Initial value: 10
Expected after two increments: 12
Separate atomic read and write: 11
Atomic increment: 12
```

### Interview practice aur thread pool design

- **Kya end barrier lost update fix karega?** Sab workers finish ho jayenge, lekin overwrite ho chuki value recover nahi hogi.
- **Kya atomic queue size enough hai?** Capacity 1 aur size 0 par do producers same free slot dekh sakte hain. Simple design mein closed check, capacity check aur enqueue same mutex ke andar karo.
- **Worker empty queue par CPU kaise bachayega?** Condition variable par wait karte waqt mutex release hota hai. Wake hone par lock dobara milta hai. Work available ya queue closed hone ki condition phir check karo. Koi aur worker task le chuka ho sakta hai.
- **Shutdown kaise test karenge?** Proposed policy mein full ya closed queue new work reject karegi. Close par sab waiters ko jagao. Accepted tasks drain karo, closed aur empty par workers exit karein, phir join karo. Unique IDs se verify karo ki har accepted task exactly once execute hua aur rejected IDs execute nahi hui.

Portable LLVM-MinGW par std::thread aur std::mutex queue ke saath verify ho gaye. Blocking queue mein std::condition_variable bhi verify hua.

## 7. Cpp Request and RequestQueue

[Request](../cpp/request.h) aur [RequestQueue](../cpp/request_queue.h) C++14 headers hain. Inhe use karne ke liye caller apni .cpp file mein `#include "request_queue.h"` likhe agar file cpp folder mein hai. Header mein main nahi hai. Abhi Python API se connection nahi hai.

### Request ko padho

| Line | Meaning |
|---|---|
| 1 | #pragma once se compiler ek translation unit mein header ki definition repeat nahi karta. |
| 3 | string header se std::string milti hai. |
| 5–6 | struct Request ek type define karta hai. Members default se public hote hain. |
| 7–8 | request_id aur prompt apni strings store karte hain. Braces mein values isi order mein do. |
| 9 | Closing brace aur semicolon type definition complete karte hain. |

### RequestQueue ko padho

[request_queue.h](../cpp/request_queue.h) mein default capacity 1024 waiting requests hai. Pool constructor explicit capacity leta hai. Zero capacity invalid hai. enqueue same mutex ke andar closed, phir full check karta hai. Accepted par copy push hoti hai aur lock release ke baad notify_one hota hai.

dequeue empty par false deta hai. wait_dequeue unique_lock lekar closed ya work available hone tak wait karta hai. Wait ke dauran mutex release hota hai. Wake-up par predicate dobara check hota hai. Dono methods pop_locked mein oldest request move karke remove karte hain. False par output unchanged hai. size aur is_empty snapshots hain.

**Interview — Deadlock kaise avoid kiya?** Lock hold karte waqt public is_empty dobara same mutex leta. Isliye private helper direct container access karta hai. Worker handler aur join queue lock ke bahar chalte hain.

## 8. Phase 4 worker pool

[thread_pool.h](../cpp/thread_pool.h) fixed workers create karta hai. Har worker ka apna Request object hai. Handler concurrent calls support kare aur request reference callback ke baad retain na kare. Exception par failed count badhta hai aur worker next request leta hai. Automatic retry nahi hota.

[Verification](../tests/test_thread_pool.cpp) mein one worker aur one waiting slot ka dry run follow karo. A worker ko busy rakhta hai. B accept hota hai, C ko Full milta hai. A throw karta hai, worker B complete karta hai. Shutdown ke baad D ko Closed milta hai. Repeated shutdown safe hai.

Owner shutdown par queue close karta hai, notify_all idle workers ko jagata hai. Pending tasks drain hone ke baad workers exit hote hain. Owner join karta hai. Handler apne pool ko shutdown nahi kar sakta. Pool destroy karne se pehle submitters finish karo. Handler permanently block kare toh shutdown bhi wait karega.

[Python comparison](../experiments/concurrency/compare.py) mein asyncio.gather waits overlap karta hai. ProcessPoolExecutor 16 ranges distribute karta hai. Windows worker import par main guard recursive process creation rokta hai. [Commands aur results](../README.md#phase-4-progress) mein measured times hain. Qwen integration future phase mein hogi.

## 9. Phase 5.1 Inspecting Qwen

**One-minute revision.** Follow one token. Its ID selects a row of 896 learned numbers. Each of 24 decoder layers updates those numbers using the preceding context. The LM head converts the final representation into 151,936 scores. A decoding rule selects the next ID. The tokenizer turns IDs back into text.

| If you forget… | Remember | Review |
|---|---|---|
| 151,665 vs 151,936 | Tokenizer entries vs allocated model rows | [Vocabulary](#ids-embeddings-and-hidden-size) |
| 896 vs 4,864 | Width between layers vs temporary width inside the MLP | [One layer](#inside-one-decoder-layer) |
| 14 vs 2 | Query heads vs shared key/value heads, each 64 numbers wide | [Attention](#attention-in-four-steps) |
| 32,768 | Configured sequence positions, including the prompt and generated continuation | [Context budget](#context-budget) |
| 494,032,768 | Distinct learned scalar values, counting shared weights once | [Calculation](#count-the-parameters) |
| Scores vs probabilities | Logits are raw scores. Softmax converts them into probabilities. | [Decoding](#from-logits-to-text) |

### Read the inspector

Run from the repository root in PowerShell with the project environment available.

```powershell
.\.venv\Scripts\python.exe -m app.model_inspector
```

The [loader](../app/model_loader.py) loads Qwen2.5-0.5B-Instruct and its tokenizer. The [inspector](../app/model_inspector.py) prints configuration and tokenizes a prompt. The forward-pass examples below are study notes.

| Inspector lines | What to look for |
|---|---|
| 1-14 | Import dependencies and keep references to the loaded model and tokenizer. |
| 15-31 | Print the architecture, vocabulary counts, widths, layers and heads. |
| 32-57 | Inspect a single prompt and decode its IDs. |
| 58-76 | Pad a batch and check both decoded prompts. |
| 77-94 | Look up embeddings and compare them with the trained rows. |
| 95-118 | Compare InferX RMSNorm with Qwen's layer 0 input normalization. |
| 119-149 | Compute layer 0 projections and verify the head layout. |
| 150-167 | Load Qwen once and run the inspections. |

**Name and architecture.** Qwen2.5 identifies the model family, 0.5B rounds the number of learned values to half a billion, and Instruct indicates instruction tuning. The internal model type is `qwen2`. The class `Qwen2ForCausalLM` combines a decoder-only Transformer with a language modelling head. Causal means predictions at a position can use that position and earlier positions only.

**Parameters vs configuration.** In the simple formula `y = wx + b`, the weight w scales the input and the bias b shifts the output. Training adjusts these learned values to reduce prediction error. Architecture settings such as the number of layers determine how many values the network needs. Inference uses the trained values. The [published Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) describes the architecture. Our loader explicitly requests FP32 on CPU.

### IDs, embeddings and hidden size

An ID is a lookup index. Adjacent IDs need not mean similar things. A token can represent a word, part of a word, punctuation or a special marker.

- `len(tokenizer)` counted 151,665 entries in our earlier run. `config.vocab_size` reserves 151,936 rows. The gap is 271. Padding can help matrix alignment, but the configuration alone does not establish why this size was chosen. Check the tokenizer before treating a row as a valid text token.
- `embed_tokens` stores a learned matrix of shape [151936, 896]. Selecting row i gives the initial embedding of token ID i. A vector's meaning is distributed across its coordinates. There is no fixed dictionary assigning a human concept to each number.
- `hidden_size` is 896. Every layer returns a vector of that width per position. The same ID starts with the same embedding, but its later hidden state can differ in “river bank” and “savings bank” because different earlier tokens are visible.

A tensor is a multidimensional array. A scalar has no axes, a vector has one, and a matrix has two. Read [B, T, D] as batch size, token positions per sequence and features per token.

### Inside one decoder layer

A neural network composes learned transformations. A Transformer uses attention to exchange information between token positions. Qwen stacks 24 decoder blocks, indexed 0 through 23. Each receives the previous block's output and uses its own weights. Added depth enables successive refinements at the cost of more computation and memory. The choice of 24 is a design decision. No specific linguistic job is guaranteed for any one layer.

Follow a single unpadded sequence of five tokens. These are illustrative shapes for a full forward pass without a previous cache.

| Operation | Output shape | What changed? |
|---|---|---|
| Tokenizer | [1, 5] | Text became integer IDs |
| Embedding lookup | [1, 5, 896] | Each ID selected one learned vector |
| First RMSNorm | [1, 5, 896] | Scale normalized per token |
| Attention | [1, 5, 896] | Information gathered from allowed positions |
| First residual addition | [1, 5, 896] | Original input added to attention output |
| Second RMSNorm | [1, 5, 896] | Updated state prepared for the MLP |
| Gate and up projections | [1, 5, 4864] each | Two expanded representations computed |
| SiLU gate × up | [1, 5, 4864] | Gate modulated each expanded feature |
| Down projection and second residual | [1, 5, 896] | Update combined with the state entering the MLP sub-block |
| After all 24 blocks and final RMSNorm | [1, 5, 896] | Contextual states ready for prediction |
| LM head | [1, 5, 151936] | One vocabulary score vector per position |

**RMSNorm** divides each token vector by `sqrt(mean(x²) + epsilon)`, then multiplies elementwise by a learned scale vector. For [3, 4] the denominator is approximately 3.536. Before learned scaling the result is about [0.849, 1.131]. Epsilon protects against division by zero.

**Residuals** preserve a direct path for earlier information. With x as the block input, the two updates are:

```text
h = x + attention(input_norm(x))
output = h + mlp(post_attention_norm(h))
```

**MLP** means multi-layer perceptron. Unlike attention, this feed-forward network processes each position independently with shared weights across positions. The two 896 → 4864 projections provide room to combine features nonlinearly. The down projection restores 896 features so the update fits the residual path and next block.

```text
SiLU(x) = x / (1 + exp(-x))
SwiGLU feed-forward output = down_proj(SiLU(gate_proj(h_normalized)) × up_proj(h_normalized))
```

The multiplication is elementwise. A gate can suppress or amplify features. Without nonlinearities, a chain of linear layers with biases could collapse into one affine transformation.

### Attention in four steps

1. **Project.** A query describes what a position seeks. Keys supply matching features. Values carry the information to combine. Each head has 896 / 14 = 64 features. Query width is 14 × 64 = 896. Key and value widths are each 2 × 64 = 128. Grouped Query Attention shares each KV head among seven query heads, reducing KV storage sevenfold compared with 14 KV heads of the same width.
2. **Encode positions.** Rotary Position Embeddings (RoPE) rotate pairs of query and key coordinates according to position. Their dot products can reflect relative token distances.
3. **Score and mask.** Compute `QKᵀ / sqrt(64)` per head. Mask future positions before softmax. For five tokens the logical score shape is [1, 14, 5, 5]. Position 2 can see positions 0, 1 and 2. It cannot see 3 or 4.
4. **Combine.** Softmax across permitted keys gives attention weights. Use them to compute a weighted sum of values. Concatenate the 14 head outputs and apply `o_proj`. Attention softmax distributes weight across token positions. Output softmax distributes probability across vocabulary entries.

### Count the parameters

In PyTorch a linear layer applies `Y = XWᵀ + b`. The weight shape is [output features, input features]. Bias is optional. A parameter tensor can contain millions of individual learned numbers.

| Component | Calculation | Scalars |
|---|---|---:|
| One block's query and output | 2 × 896 × 896 + 896 query biases | 1,606,528 |
| One block's key and value | 2 × (128 × 896 + 128) | 229,632 |
| One block's gate, up and down | 3 × 896 × 4864 | 13,074,432 |
| One block's two RMSNorm scales | 2 × 896 | 1,792 |
| **One block** | Sum above | **14,912,384** |
| All blocks | 24 × 14,912,384 | 357,897,216 |
| Token embeddings | 151936 × 896 | 136,134,656 |
| Final RMSNorm | 896 | 896 |
| **Distinct total** | All blocks + embeddings + final norm | **494,032,768** |

**Weight tying.** The embedding lookup reads one row. The LM head compares a hidden state against all rows of the same matrix. With `tie_word_embeddings=True`, the output head adds no separate matrix. Sharing saves about 519.3 MiB at FP32.

**Memory.** 494,032,768 × 4 bytes = 1,976,131,072 bytes, about 1.84 GiB in FP32 or 0.92 GiB at two bytes per value. Runtime memory also includes activations, buffers and caches. CPU is the device. FP32 is the numerical format. The loader's `eval()` configures evaluation behavior. Gradient tracking is controlled separately.

**Inspection reference.** These expressions can be used inside an inspector method later. They are not extra commands in the current script.

| Expression | What it tells you |
|---|---|
| `print(self.model)` | Module hierarchy, including the backbone, decoder blocks and LM head |
| `self.model.model.layers[0].named_parameters()` | Names and tensors in the first decoder block |
| `p.shape`, `p.dtype`, `p.device` | Dimensions, numerical format and hardware for tensor p |
| `sum(p.numel() for p in self.model.parameters())` | Number of distinct scalar parameters using PyTorch's default deduplication |
| `sum(p.numel() * p.element_size() for p in self.model.parameters())` | Bytes occupied by those parameter values |

### Context budget

The configured context length is 32,768 token positions. The application supplies prior messages. Count the formatted input, including system instructions and special tokens, then allow space for the generated continuation.

```text
500 system + 10,000 history + 2,000 prompt + 100 formatting = 12,600 input tokens
32,768 − 12,600 = 20,168 positions remaining
```

This is a theoretical budget. Output settings and memory can reduce usable capacity. Dense prefill has a logical T × T attention score grid per head. Doubling prompt length quadruples the grid size. Optimized kernels can avoid storing the full grid.

### From logits to text

The **language modelling head** projects 896 features to 151,936 raw scores called **logits**. A logit can be negative or greater than one. It expresses relative preference. For an unpadded prompt, the last position predicts the next token after the entire prompt.

```text
outputs.logits                  [1, 5, 151936]
outputs.logits[:, -1, :]        [1, 151936]    all rows, last position, all scores
argmax over the last axis       [1, 1]         when keepdim=True
append ID to the prompt         [1, 6]
```

For right-padded batches, select each sequence's last real token. The final column might be padding.

**Dry run.** Imagine four candidate tokens after “The capital of France is”. These are invented scores for arithmetic practice.

| Candidate | Logit | Probability at temperature 1 |
|---|---:|---:|
| Paris | 3 | 64.39% |
| London | 2 | 23.69% |
| Berlin | 1 | 8.71% |
| Tokyo | 0 | 3.21% |

- **Greedy decoding** picks the largest score with `argmax`. Softmax preserves ordering, so this step can skip it.
- **Sampling** draws from probabilities. Softmax computes `exp(score) / sum(exp(all scores))`. A lower-scoring token can still win.
- **Temperature** divides logits by a positive T before softmax. Smaller T concentrates probability and larger T spreads it out. Handle zero separately with greedy selection to avoid division by zero.

**Autoregressive generation.** Append the chosen ID and predict again until an end-of-sequence (EOS) token, a stop rule or a token limit is reached. The initial prompt pass is prefill. Subsequent steps are decode. A KV cache can reuse previous keys and values. These are upcoming implementation steps.

### Quick self-check

Try answering before expanding the key.

1. Why can the same token have different representations in two sentences?
2. Why do keys have 128 output features while queries have 896?
3. Why does the MLP return to 896 features?
4. Why is the LM head absent from the parameter total as a separate matrix?
5. What is the difference between 32,768 and 151,936?
6. Which axis does attention softmax use? Which axis does next-token softmax use?
7. Does greedy decoding need probabilities?

<details>
<summary>Show answers</summary>

1. Its initial embedding is fixed. Attention mixes in different preceding context.
2. Two KV heads and fourteen query heads each use 64 features.
3. Its update must fit the residual addition and the next layer.
4. The input embedding and output head share weights.
5. Sequence positions vs vocabulary rows.
6. Available key positions vs candidate token IDs.
7. No. The largest logit also has the highest softmax probability.

</details>

## 10. Phase 5.2 Tokenization and tensors

Run `python -m app.model_inspector` from the project root with the virtual environment active. The inspector passes raw text to Qwen's tokenizer. The argument `return_tensors="pt"` requests PyTorch tensors.

**Observed on CPU.** `Hello InferX!` produced IDs `[[9707, 62658, 55, 0]]` and mask `[[1, 1, 1, 1]]`. The ID tensor has shape [1, 4] and type torch.int64. Its four values occupy 4 × 8 = 32 bytes.

**Indexing exercise.** Read `input_ids[0, 1]` as prompt zero, position one. It selects 62658, which decodes to `" Infer"` including the space. Selecting the whole row with `input_ids[0]` leaves shape [4].

**Interview question — Can we identify padding by checking for ID zero?** Here zero represents the exclamation mark. Its mask entry is 1 because it belongs to the prompt.

### Follow the inspector in execution order

Run from the InferX root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m app.model_inspector
```

1. **Read the IDs.** `ndim` counts axes. `shape[0]` counts prompts and `shape[1]` counts positions per prompt. The loop visits positions 0 through 3. `input_ids[0, position]` selects a scalar tensor. `.item()` extracts its Python integer.
2. **Recover the text.** `decode([token_id])` shows one piece. `repr` makes the leading space in ' Infer' visible. The four pieces are 'Hello', ' Infer', 'X' and '!'. Decode the entire row to reconstruct text reliably because a character can span several tokens.
3. **Look up embeddings.** `@torch.inference_mode()` disables gradient tracking during inspection. `get_input_embeddings()` returns Qwen's trained lookup layer. `.to(layer.weight.device)` puts IDs on the same device as its weights. Calling `layer(input_ids)` selects one vector of 896 learned numbers per position. For example, `embeddings[0, 1]` equals weight row 62658. `torch.equal` verified every value against direct indexing. The extra comparison tensor is for inspection only.
4. **Read the preview.** In `embeddings[0, :, :5]`, 0 selects the first prompt, the middle colon keeps all positions and the last slice keeps features 0 through 4.
5. **Batch two prompts.** `padding=True` extends the shorter sequence to the longest. The local tokenizer padded on the right with ID 151643. The observed CPU tensors were

```text
                 IDs                             Mask
Hello InferX!    [9707,  62658,     55,      0]   [1, 1, 1, 1]
Hello            [9707, 151643, 151643, 151643]   [1, 0, 0, 0]
```

`mask.sum(dim=1)` adds across positions to give lengths [4, 1]. `mask[row] == 1` selects real IDs before decoding. Both rows recovered their original prompts. This padding mask identifies valid positions. The causal mask separately prevents attention to future positions.

### Memory dry run

The embedding layer looks up every ID including padding. The mask does not remove rows from this tensor.

| Observed FP32 output | Calculation | Value storage |
|---|---|---|
| Single [1, 4, 896] | 1 x 4 x 896 x 4 bytes | 14,336 bytes |
| Batch [2, 4, 896] | 2 x 4 x 896 x 4 bytes | 28,672 bytes |

Three of eight positions are padding, or 37.5%. Those vectors occupy 10,752 bytes. These figures exclude model weights and temporary tensors.

**Interview question.** Where is the last real token of the second prompt? With right padding it is at index 0. Index -1 selects padding. This matters when choosing which position predicts the next token.

## 11. Phase 5.3 RMSNorm

The first decoder block normalizes each token before attention. For a vector x of width D, each output feature is `y[i] = weight[i] * x[i] / sqrt(sum(x²) / D + eps)`. The mean square measures magnitude without subtracting the mean. Epsilon keeps the denominator positive even for an all-zero vector.

**Dry run from the [tests](../tests/test_rmsnorm.py).** For [3, 4], the mean square is (9 + 16) / 2 = 12.5. With epsilon 0.000001 the denominator is about 3.535534. The normalized vector [0.848528, 1.131371] becomes [1.697056, 0.565685] after multiplying by [2, 0.5].

### Read the [implementation](../app/rmsnorm.py)

1. Convert to FP32 before squaring. Even 300 squared exceeds the largest finite FP16 value.
2. Square each coordinate and average over the last axis. Keeping that axis changes [2, 4, 896] to [2, 4, 1], one mean square per position.
3. Add epsilon and take the reciprocal square root. Multiplying by that value divides each feature by the same denominator for its token.
4. Restore the input type before applying the learned scale vector. All positions share the same 896 scales. The output shape stays [2, 4, 896].

### Verify with the loaded model

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rmsnorm.py
.\.venv\Scripts\python.exe -m app.model_inspector
```

The [inspector](../app/model_inspector.py#L95) reads the trained scales and epsilon from `self.model.model.layers[0].input_layernorm`. It passes the same embeddings through the custom function and Qwen2RMSNorm. Each value must satisfy `abs(actual - reference) <= 1e-6 + 1e-5 * abs(reference)`.

**Observed CPU FP32 run.** For Hello, the mean square across 896 features was 0.00019429349. Adding 0.000001 and taking the square root gave 0.013974745. Both paths produced [0.0864, 0.0167, 0.0189, 0.0749, 0.0052] for the first five features. Maximum absolute error was zero over 3,584 single-prompt values and 7,168 padded-batch values. The inspector runs the two paths side by side and leaves Qwen unchanged.

**Interview question — Can padding change another token's RMSNorm output?** Each denominator uses only one position's features. Padding positions get their own outputs. Attention will need the mask when combining positions.

## 12. Phase 5.4 QKV projections

After RMSNorm each token has 896 features. A query describes what to look for, a key provides matching features and a value carries the information that attention can combine. Each projection processes one position at a time using the same weights at every position.

### Dry run

The [unit test](../tests/test_qkv.py) uses a two-feature input [2, 3]. Each output is a dot product plus a bias.

| Feature | Weight row | Calculation | Result |
|---|---|---|---:|
| Q0 | [4, -1] | 2×4 + 3×(-1) + 0.5 | 5.5 |
| Q1 | [1, 2] | 2×1 + 3×2 - 1 | 7 |
| K0 | [1, -2] | 2×1 + 3×(-2) + 1 | -3 |
| V0 | [2, 1] | 2×2 + 3×1 + 0.5 | 7.5 |

### Follow [qkv.py](../app/qkv.py)

1. PyTorch stores one row per output feature. In `x @ layer.weight.T`, the transpose turns those rows into columns so matrix multiplication sums over the 896 input features.
2. Adding `layer.bias` applies one learned offset per output feature at every batch and token position.
3. `project_qkv` applies this calculation three times to the same normalized tensor with different weights.
4. `split_heads` checks that the width divides evenly. Reshape [B,T,width] to [B,T,heads,64], then swap axes 1 and 2 to get [B,heads,T,64]. Head 1 receives features 64 through 127 at every position.

**Interview question — Why are keys narrower?** Qwen uses grouped query attention. Each group of seven query heads shares one key head and one value head. All heads have width 64, so each query and its assigned key can still form a dot product.

### Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.model_inspector
```

The [inspector](../app/model_inspector.py#L120) compares against the loaded layer 0 projection modules and reproduces Qwen's view and transpose for the reference layout. The single prompt was Hello InferX! and the padded batch added Hello. Observed maximum absolute errors on CPU in FP32 were

| Projection | Weight shape | Head layout | Single | Batch |
|---|---|---|---:|---:|
| Q | [896,896] | [B,14,4,64] | 7.63e-6 | 7.63e-6 |
| K | [128,896] | [B,2,4,64] | 7.63e-6 | 1.53e-5 |
| V | [128,896] | [B,2,4,64] | 1.49e-8 | 1.49e-8 |

Both layouts passed the elementwise check `absolute error <= 1e-6 + 1e-5 × abs(reference)`. All 24 Python tests passed. The comparison stops before rotary position encoding and attention scores.

## 13. Phase 5.5 through 5.9

[Implementation](../app/transformer.py) · [Reference comparison](../app/verify_transformer.py) · [Tests](../tests/test_transformer.py)

| Phase | Completed |
|---|---|
| 5.5 | Rotary position embeddings |
| 5.6 | Grouped causal attention and padding masks |
| 5.7 | Output projection, residuals, post-attention RMSNorm and SwiGLU |
| 5.8 | All 24 blocks, final normalization, LM head and last valid position |
| 5.9 | Uncached greedy decoding and reference verification |

From PowerShell with Qwen cached locally, run

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.verify_transformer
```

CPU FP32 run — 32 tests passed. Maximum absolute logit errors at valid positions were 4.66e-5 for one prompt and 3.46e-5 for a padded pair. For `The capital of France is`, both paths generated [12095, 13, 1084, 374] with sampling disabled and repetition penalty 1.0. The HTTP endpoint remains separate.

## 14. Phase 6 uncached generation

Run from the repository root with Qwen cached locally.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.run_generation
.\.venv\Scripts\python.exe -m app.verify_transformer
.\.venv\Scripts\python.exe -m experiments.benchmark_generation
```

### Follow one prompt

1. [The example](../app/run_generation.py) loads Qwen once. [generate_text](../app/generation.py) validates the prompt and limit, tokenizes the raw text and moves both tensors to the model device. It accepts one EOS ID, several IDs or no configured EOS.
2. [greedy_ids](../app/transformer.py) removes padding. Prefill sends `[785, 6722, 315, 9625, 374]` through all 24 layers. The logits have shape `[1, 5, 151936]`. Position 4 sees the whole prompt. Its highest score selects ID 12095 (`" Paris"`). Softmax preserves score ordering, so argmax can use the raw logits.
3. Append 12095 along the token dimension. The first decode pass recomputes all six positions. Position 5 selects ID 13 (`"."`). Passing only 12095 would discard the previous attention context because this decoder has no KV cache.
4. The next two IDs are 1084 and 374. The wrapper decodes only the generated IDs, preserving the leading space in `" Paris. It is"`. An EOS ID ends the loop and remains in the ID list. Decoding hides special tokens. The loop also stops at the requested token count or before a pass at the configured context limit.

**Interview question — How much work repeats?** For P prompt tokens and N outputs, each layer processes NP + N(N−1)/2 positions. Four outputs here cost 5 + 6 + 7 + 8 = 26 positions per layer. This counts positions, not attention operations or elapsed time.

### Verification and timing

All 39 Python tests passed. [New tests](../tests/test_generation.py) cover validation, EOS configuration, text decoding, the exact inputs on successive passes, token callbacks and timing arithmetic. The independent Qwen comparison matched all four IDs above. Maximum absolute logit errors were 4.66e-5 for the single prompt and 3.46e-5 for the padded pair.

The [benchmark](../experiments/benchmark_generation.py) used CPU FP32, 16 PyTorch threads, one five-token prompt, one warm-up and five measured runs. All runs matched the warm-up IDs `[12095, 13, 1084, 374, 279, 7772, 3283, 304]`, yielding `" Paris. It is the largest city in"`. The reference comparison covers the first four IDs.

| Metric | Median | Minimum | Maximum |
|---|---:|---:|---:|
| First token (ms) | 156.852 | 115.318 | 299.060 |
| Time per subsequent token (ms) | 220.370 | 142.156 | 255.300 |
| Decode tokens/s | 4.538 | 3.917 | 7.035 |
| Time through token 8 (ms) | 1728.910 | 1126.280 | 2086.158 |

Timing starts immediately before calling `greedy_ids`. Its optional callback timestamps each selected ID. Subtract the first timestamp from the last and divide by seven intervals to get time per output token. Its reciprocal in seconds gives decode throughput. Each column summarizes per-run measurements independently. Loading, tokenization, final text conversion, queueing and HTTP are excluded. The spread limits conclusions from this single prompt.

### Concurrency regression runs

The Phase 4 commands were rerun separately. The Python wait baseline took 452.0 ms sequentially and 301.9 ms threaded. The comparison harness measured 451.7 ms sequentially, 301.7 ms threaded and 307.7 ms with asyncio. Serial prime counting took 2041.83 ms in that harness.

| Prime counting (ms) | 1 worker | 2 workers | 4 workers |
|---|---:|---:|---:|
| Python thread median | 2080.18 | 2138.26 | 2066.39 |
| Fresh Python process pool | 2407.54 | 1357.44 | 894.41 |
| C++ OpenMP median | 73 | 36 | 19 |

All configurations counted 41,538 primes. The rebuilt C++ pool passed 20,000 tasks in 15.99 ms with four producers and four workers. The lost-update experiment reproduced 11 for separate atomic reads and writes and 12 for atomic increments. These synthetic workloads measure concurrency independently of Qwen.

## 15. Phase 7 sampling

Run the Phase 6 test and verification commands above. Compare the default greedy run with this sampled run.

```powershell
.\.venv\Scripts\python.exe -m app.run_generation --temperature 0.8 --top-k 40 --top-p 0.9 --seed 7 --max-new-tokens 12
```

[generate_ids](../app/transformer.py) passes the last position's scores to [select_token](../app/sampling.py). Omitting sampling or setting temperature to zero uses argmax. Passing Sampling() explicitly enables sampling at temperature 1. The CLI defaults to zero. One generator advances across the request. Resetting the same seed on the same setup lets you replay a run.

1. Subtract the largest score for numerical stability and divide by positive temperature.
2. Keep the k highest scores. Zero disables top-k. Values above vocabulary size keep everything. At a boundary tie, torch.topk chooses exactly k entries and tied IDs may vary.
3. Sort scores and compute cumulative probabilities after top-k. Keep the shortest prefix reaching p. A value of 1 disables this filter. Mask discarded IDs with negative infinity in original vocabulary order.
4. Apply softmax and draw one ID with torch.multinomial. Append it and recompute the prefix as in Phase 6.

For probabilities [0.15, 0.50, 0.05, 0.30], k=2 retains IDs 1 and 3 with normalized weights [0.625, 0.375]. At p=0.6 only ID 1 survives. At p=0.7 both survive because ID 3 crosses the threshold.

All 56 tests passed. On the first prediction for the France prompt, the maximum probability difference against Hugging Face processors using the same logits was 1.19e-7 at T=0.8, k=40, p=0.9. The four greedy IDs still matched Qwen. HTTP integration remains separate.

## 16. Phase 8 KV cache

Run from the repository root with local weights.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.verify_transformer
.\.venv\Scripts\python.exe -m app.run_generation
.\.venv\Scripts\python.exe -m app.run_generation --no-cache
.\.venv\Scripts\python.exe -m experiments.benchmark_generation
```

Follow [generate_ids and cached_logits](../app/transformer.py) with `use_cache=True`. The CLI enables this by default. Python callers opt in. Each call strips padding from one prompt and owns a fresh cache.

1. **Prefill.** Process all five tokens of “The capital of France is” with the triangular mask. Each of 24 layers saves rotated keys and unrotated values of shape [1, 2, 5, 64] before expanding to 14 query heads. Only the last hidden state needs vocabulary scores. It predicts Paris.
2. **Decode.** Feed Paris at position 5. Append its key and value along dimension 2. The new query [1, 14, 1, 64] sees all six keys per expanded head. A triangular mask starting at row zero would incorrectly hide five keys. The result predicts the period.
3. **Stop.** Both paths share token selection, generator state, callbacks, EOS and context checks. Four predictions consume 5 + 1 + 1 + 1 = 8 positions per layer versus 26 uncached. The last output has yet to enter the model.

**Memory.** Each FP32 position costs 24 × 2 tensors × 2 heads × 64 elements × 4 bytes = 24 KiB. Eight positions measured 196,608 bytes of KV data. This excludes temporary allocations. Concatenation copies old entries on each step. Paged allocation and cross-request reuse remain future work.

**Verification.** All 60 tests passed. The [verifier](../app/verify_transformer.py) compared four last-position logit vectors on identical prefixes. Maximum absolute difference was 1.62e-5. Both paths emitted [12095, 13, 1084, 374] for greedy and for seed 7 at T=0.8, k=40, p=0.9. Greedy also matched Hugging Face. Small numerical differences can change sampled IDs near filter boundaries.

**CPU benchmark.** Same five-token prompt and eight greedy IDs as Phase 6, FP32 with 16 threads. After warming each path once, five pairs alternated execution order. Every run matched the baseline IDs. Medians use the callback timing defined in Phase 6.

| Mode | First token (ms) | Subsequent token (ms) | Decode tokens/s | Total (ms) |
|---|---:|---:|---:|---:|
| Uncached | 295.379 | 366.266 | 2.730 | 2903.426 |
| Cached | 286.011 | 143.261 | 6.980 | 1284.872 |

This short workload includes the benefit of projecting only the last position. Longer prompts and concurrent requests remain unmeasured.

**Interview question — Why skip old queries?** Causal masking keeps earlier representations unchanged. The newest output needs only its own query against all keys and values. Attention still reads a growing history, so its per-step work grows linearly with sequence length.

## 17. Phase 9 paged KV cache

Run from the repository root with the local model and LLVM toolchain.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m app.run_generation --paged --block-size 2
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.verify_transformer
.\.venv\Scripts\python.exe -m experiments.benchmark_generation
.\build\llvm-mingw-20240619-ucrt-x86_64\bin\clang++.exe -std=c++14 -Wall -Wextra -static tests/test_block_allocator.cpp -o build/test_block_allocator.exe
.\build\test_block_allocator.exe
```

Follow [generate_ids](../app/transformer.py) with use_cache=PagedPool(model, blocks=4, block_size=2). Keep the pool alive between calls. A single owner may interleave requests, each with its own table. The [C++ allocator](../cpp/block_allocator.h) models the policy independently. Python manages the actual tensors until the binding phase.

1. Prefill the five tokens of “The capital of France is”. Allocate ceil(5/2) = 3 blocks. With table [0,1,2], write slots 0 through 4. One slot is unused.
2. Feed Paris at logical position 5. divmod(5,2) gives block 2 and offset 1. Slot 2 × 2 + 1 = 5 fits. The next input at position 6 needs block 3. Rotary positions always use the logical length.
3. [PagedCache](../app/paged_cache.py) stores [layers, K/V, physical slots, KV heads, width]. Each layer writes rotated keys and values that have not been rotated. Decode gathers only valid slots in sequence order into [1,2,length,64] per tensor. Prefill uses its projections directly. Commit length once after all layers succeed.
4. On EOS, limit or exception, return all blocks in finally. A later request overwrites slots before reading them. This reuses capacity without sharing prefixes. Exhaustion raises MemoryError before taking any extra blocks. The CLI defaults to 64 × 16 slots in paged mode, or 24 MiB FP32 for this model. Returning blocks keeps that allocation alive.

**Verification.** 64 Python tests and the standalone C++ test passed. [Fragmentation tests](../tests/test_cache.py) cover disjoint owners, exhaustion, stale slots and cleanup. Four real Qwen steps had zero maximum absolute logit difference versus Phase 8. Greedy and seed-7 sampling matched [12095, 13, 1084, 374].

**CPU timing.** Five rotating trials after warm-up, 16 threads, five prompt tokens and eight identical generated IDs. The benchmark preallocates 64 blocks of four tokens outside timing. Medians in ms follow. Other verification work overlapped the benchmark process and timings varied substantially.

| Mode | First token | Subsequent token | Total |
|---|---:|---:|---:|
| Uncached | 205.068 | 229.715 | 1839.917 |
| Phase 8 | 151.016 | 117.675 | 1020.399 |
| Paged | 229.319 | 137.854 | 1204.112 |

**Interview question.** Why can paging be slower? Persistent KV writes touch only new positions, but index_select still copies the history for dense attention. A kernel reading blocks directly could avoid the gather. Long-context and concurrent serving performance remain unmeasured.

## 18. Phase 10 shared prefix caching

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.run_generation --prefix --block-size 2
.\.venv\Scripts\python.exe -m experiments.benchmark_prefix
```

Keep one [PrefixPool](../app/prefix_cache.py) per fixed model and inference configuration. Pass it as use_cache across calls. Like Phase 9 it supports single-owner interleaving only. The CLI primes the prompt once before generation. The five-token example reused four tokens and produced " Paris. It is".

1. With illustrative IDs [3,4,5,6,7,8] and block size two, [cached_logits](../app/transformer.py) publishes three full prompt blocks after all layers and the output projection succeed. Each lookup key pairs a parent block ID with the next token tuple. Equal tokens after different histories cannot collide. Decode additions and partial tails stay private.
2. For [3,4,5,6,7,9] the first five tokens match. Reuse 2 x floor(min(5,6-1)/2) = 4. Even an exact match needs a query because KV alone lacks next-token logits. With both requests live the tables can be [0,1,2] and [0,1,3], with active counts [2,2,1,1]. Private tails avoid copy-on-write. Sharing a partial tail would require copying its valid KV into a private block before a divergent append.
3. Project only [7,9] at positions [4,5]. Qwen queries [1,14,2,64] attend over six positions. Gathered K and V each have shape [1,2,6,64] before head expansion. The mask [1,1,2,6] allows keys 0 through 4 in row zero and 0 through 5 in row one.
4. Release decrements active counts even on exceptions. Private blocks return immediately. Indexed blocks remain reusable at zero references. Under pressure reclaim the least recently used eligible leaf. An ancestor stays resident until its descendants disappear. The available count includes reclaimable blocks. Lookup follows the prompt path, while eviction can scan the pool per victim.

**Verification.** 74 Python tests passed, including [ownership, rollback, eviction, logits, greedy and seeded generation](../tests/test_cache.py). The standalone Phase 9 allocator test passed. Prefix management remains Python-only.

**CPU prefill.** [Benchmark](../experiments/benchmark_prefix.py) with Qwen FP32, 16 threads, 128 input tokens and 256 paged slots. Median milliseconds across five rotating trials after one warm-up. Timing includes lookup, final logits and release, excluding tokenization, pool construction and priming. Every result matched dense logits within atol 0.001 and rtol 0.0001.

| Block size | Dense | Paged | Cold prefix | 64 reused | Exact repeat |
|---|---:|---:|---:|---:|---:|
| 8 | 399.01 | 443.75 | 448.84 | 201.08 | 71.31 (120 reused) |
| 16 | 435.23 | 432.47 | 442.42 | 265.41 | 108.93 (112 reused) |

Other verification processes overlapped part of this run. These figures describe prefill on one workload. Concurrent throughput and production hit rates remain unmeasured.

**Interview question.** Why protect a zero-reference ancestor? A descendant uses its physical ID as part of the history key. Recycling that ID early could silently associate old KV with a different prompt.

## 19. Phase 11 Request scheduling

The [scheduler](../app/decode_scheduler.py) takes tokenized prompts. Keep the pool exclusive to one scheduler. Submit new arrivals between calls to `step()`. Each returned state retains output IDs and timestamps in seconds. Use a separate seeded generator per sampled request for reproducible replay.

```python
from app.decode_scheduler import DecodeScheduler
from app.prefix_cache import PrefixPool

# Use the loaded CPU model and tokenizer from ModelLoader.
pool = PrefixPool(model, blocks=8, block_size=4)
with DecodeScheduler(pool, 2, [tokenizer.eos_token_id]) as scheduler:
    for key, text, limit in [("A", "What is gravity?", 6), ("B", "Hello", 2),
                             ("C", "What is light?", 4)]:
        data = tokenizer(text, return_tensors="pt")
        scheduler.submit(key, data.input_ids, data.attention_mask, limit)
    while scheduler.pending:
        print(scheduler.step())
```

**Admission.** Strip masked positions and clamp the output budget G to the remaining context. Zero work finishes immediately. For P prompt tokens and block size B, reserve ceil((P + G - 1) / B) blocks. Prefill produces token one, and only G - 1 generated tokens are fed back. For P = 5, G = 4 and B = 4, eight cached tokens occupy two blocks. Reject impossible requests before enqueueing. If the oldest waiting request cannot fit, younger ones wait too. This protects large requests at the cost of idle slots. Reservations assume no sharing. Physical allocation remains incremental and shared prefixes can still save prefill work.

**Service.** Each active request gets one turn in admission order. Prefill consumes [1, P] IDs, possibly skipping matched blocks internally. Decode consumes [1, 1]. Both produce [1, 1, vocabulary] logits. Equal turns can take different amounts of time. A long prefill delays later turns. Phase 12 can combine compatible decode rows while retaining separate histories and positions.

**Retirement.** EOS, budget and context stops close the request scope and return its reservation. Call `scheduler.cancel(key)` for waiting or active work. An inference error releases the failed request and propagates. Exiting the context cancels remaining work. A prefix block may remain indexed with zero owners and can be reclaimed. Check pool availability after the run.

**Verification.** 82 Python tests and the standalone C++ allocator test passed. The [benchmark](../experiments/benchmark_scheduler.py) checks greedy IDs against independent dense cached generation. CPU FP32 Qwen, three simultaneous prompts, fixed outputs of 6, 2 and 4 tokens, EOS disabled, fresh prefix pool per run. Medians of three alternating trials after warm-up, excluding loading, tokenization and pool construction.

| Slots | Tokens/s | Mean wait ms | Mean first token ms | Mean completion ms | Slot use |
|---|---:|---:|---:|---:|---:|
| 1 | 3.76 | 1132.16 | 1736.44 | 2195.94 | 100% |
| 2 | 3.71 | 616.76 | 1634.45 | 2732.82 | 100% |

Times start at submission. Wait ends at admission, first token time at sampling, and completion at retirement. Slot use divides emitted tokens by rounds times slot count. Both policies made 12 model calls. Two slots reduced waiting but increased mean completion time on this small burst. This run cannot establish a general throughput gain.

**Interview question.** Why is checking free blocks at admission insufficient? Two short prefills can fit today and both need the last free block during decode. Reserving future growth prevents this conflict.

## 20. Phase 12 Continuous batching

Run the example above with the default scheduler for Phase 12 or pass `batched=False` for Phase 11. Each round rebuilds the batch from returning requests. New arrivals get separate prefills, since they can have several queries and prefix hits. A lone returning row uses the existing cached path.

**Trace the benchmark.** A, B and C need 6, 2 and 4 outputs. With two slots the [scheduler](../app/decode_scheduler.py) runs these forwards.

| Round | Model calls | Outcome |
|---|---|---|
| 1 | Prefill A, prefill B | Both sample their first tokens |
| 2 | Decode AB together | B releases its blocks |
| 3 | Decode A, prefill C | C takes the vacancy |
| 4 to 6 | Decode AC together each round | Both finish in round 6 |

That gives eight calls for twelve tokens. Phase 11 makes twelve calls for the same events. Continuous refers to changing membership between rounds. No background thread is required.

**Worked example with illustrative IDs.** Suppose A and B hold 3 and 5 cached tokens and just sampled 9 and 11. The [forward](../app/transformer.py) embeds [[9], [11]] into [2, 1, hidden]. Rotary angles use positions 3 and 5. For a frequency of 0.1 radians per token the angles are 0.3 and 0.5 radians. The [page mapping](../app/paged_cache.py) reserves one destination per request. Each layer writes both new keys and values, then gathers histories in logical order into [2, KV heads, 6, head width] per tensor. The shorter row repeats a valid slot to avoid reading uninitialized memory.

After grouping heads, scores are Q times transposed K divided by the square root of head width. The [2, 1, 1, 6] mask broadcasts across heads. A allows 111100 and B allows 111111. With equal scores A averages four values and B averages six. A triangular mask starting at zero would hide most of the history. The output projection gives [2, 1, vocabulary]. Each request samples its own row with its own settings and generator. Floating point rounding can change close decisions.

Logical lengths advance after the vocabulary projection succeeds. On a failed shared forward the scheduler releases all participating caches. If sampling fails, later rows in that forward are cancelled because replay would append the same token twice. Keep the context manager around the loop to release other requests on exit.

**Interview question.** Why might batching be slower for very different lengths? Dense attention processes B times the longest history, even if most entries are masked. Grouping similar lengths could reduce waste at the cost of delaying some requests.

**Local measurements.** Qwen2.5-0.5B-Instruct, CPU FP32, same three capital-city prompts and timing boundaries as Phase 11. The [benchmark](../experiments/benchmark_scheduler.py) alternates forward and reverse order, warms up once and takes the median of three trials per mode. Every run checks greedy IDs against dense cached generation. Times are per-request means in milliseconds.

| CPU settings | Mode | Tokens/s | Wait | First token | Completion |
|---|---|---:|---:|---:|---:|
| Default | Serial | 2.83 | 1483.16 | 2399.14 | 2894.95 |
| Default | Phase 11 | 2.63 | 803.19 | 2411.46 | 3862.29 |
| Default | Phase 12 | 1.06 | 1845.50 | 4126.37 | 9376.25 |
| Four threads | Serial | 6.61 | 702.26 | 886.99 | 1307.55 |
| Four threads | Phase 11 | 6.68 | 244.61 | 576.54 | 1393.55 |
| Four threads | Phase 12 | 7.65 | 205.54 | 529.71 | 1239.86 |

Use the [README commands](../README.md) in a fresh PowerShell session. Omit the two thread settings for the default run. Four threads gave a 14.5% throughput improvement over interleaving. Default settings showed a regression despite fewer calls. These separate runs cannot isolate thread overhead from machine load or establish performance for long contexts or GPUs.

Verification passed with 88 Python tests (`.\.venv\Scripts\python.exe -m pytest -q`) and the standalone allocator (`.\build\test_block_allocator.exe`). The [scheduler tests](../tests/test_decode_scheduler.py) compare logits with full recomputation and check seeded sampling on a miniature Qwen.

## 21. Phase 12.5 Mixed batching

Phase 12 returns events only after the whole round. If B arrives while A is streaming, A can finish computing its token and then wait for B's entire prompt before the caller receives that token. Phase 12.5 breaks B's prompt into smaller pieces. Each piece can run in the same transformer call as A's next token.

### Run the example

Use the offline environment settings in the [README](../README.md). The following Python runs from the project root with the local model available.

```python
from app.model_loader import ModelLoader
from app.prefix_cache import PrefixPool
from app.token_scheduler import TokenScheduler

loader = ModelLoader()
assert loader.load_model()
pool = PrefixPool(loader.model, blocks=32, block_size=8)

def add(s, key, prompt, limit):
    data = loader.tokenizer(prompt, return_tensors="pt")
    return s.submit(key, data.input_ids, data.attention_mask, limit)

with TokenScheduler(pool, 2, token_budget=33, chunk_size=32) as s:
    a = add(s, "A", "The capital of France is", 8)
    print(s.step())
    b = add(s, "B", "Water flows downhill. " * 20 + "Why?", 3)
    while s.pending:
        events = s.step()
        print(s.last_plan, events)
    for state in (a, b):
        print(state.request_id, loader.tokenizer.decode(state.generated_ids))
```

The example disables EOS to fix output counts. Pass the model's EOS IDs to the scheduler for early stopping. A plan entry gives the request ID, operation and number of new input tokens. An empty event list is valid while prefill is incomplete. Always drain using `pending`.

### Scheduling and memory

The [scheduler](../app/token_scheduler.py) reuses FIFO admission and the [existing KV reservation](../app/decode_scheduler.py). Three controls have different units.

* `max_active` limits admitted requests.
* `token_budget` limits the sum of new queries per forward. Cached history and prefix hits cost no new queries, though attending to cached keys still takes work.
* `chunk_size` limits each prefill slice. A decoding request always takes one query.

Select up to the budget in active order and give each selected request one query. Spend remaining tokens in that order up to each chunk cap and remaining prompt length. Move served survivors behind skipped requests. This guarantees turns even with budget one. Earlier prefills can receive more spare tokens. There is no deadline guarantee. FIFO admission can still block behind a large reservation.

With a block size of eight, A reserves ceil((5 + 8 - 1) / 8) = 2 blocks and B reserves ceil((82 + 3 - 1) / 8) = 11. The last sampled token is never forwarded. Chunking bounds work per call while keeping future KV capacity reserved.

| Round | A input | B input | New queries | Output events |
|---|---|---|---:|---|
| 1 | Prompt 5 | Absent | 5 | A1 |
| 2 | A1 | Prompt 1–32 | 33 | A2 |
| 3 | A2 | Prompt 33–64 | 33 | A3 |
| 4 | A3 | Prompt 65–82 | 19 | A4, B1 |
| 5 | A4 | B1 | 2 | A5, B2 |
| 6 | A5 | B2 | 2 | A6, B3 |
| 7 and 8 | A6 then A7 | Retired | 1 each | A7 then A8 |

### Packed attention

In [mixed_logits](../app/transformer.py), let row i have cached length p_i and chunk length n_i. There are N = sum(n_i) queries and K = sum(p_i + n_i) keys. Concatenate the chunks along the token dimension. Query j within row i uses rotary position p_i + j. It may attend only to keys from i with local index at most p_i + j.

For example, A has two cached tokens and one new token, B has no cache and two new tokens. Local positions are [2, 0, 1]. The allowed mask is

```text
        A0 A1 A2 | B0 B1
A2       1  1  1 |  0  0
B0       0  0  0 |  1  0
B1       0  0  0 |  1  1
```

A global triangular mask would leak A's history to B. The [packed page mapping](../app/paged_cache.py) writes only new KV slots and gathers each full logical history in order. Shared read-only prefixes can occur in multiple histories. A prompt matches once on its first slice and publishes complete blocks after the final slice. Partial chunks consume no sampling randomness.

For round 2 above N = 33 and K = 38. Qwen embeddings are [1, 33, 896], Q is [1, 14, 33, 64], K and V are each [1, 2, 38, 64]. Grouped attention expands the two KV heads to fourteen query heads. The mask [1, 1, 33, 38] broadcasts over heads. Only A needs logits, so the vocabulary projection produces [1, 151936]. In round 4 the selected packed indices are 0 and 18. Pure decode rounds reuse the Phase 12 forward.

Cache lengths advance after successful computation. A failed shared step retires selected live requests and releases their references. Skipped rows can continue. Context exit cancels outstanding work. [Tests](../tests/test_token_scheduler.py) inspect the mask and layer calls, compare logits and output IDs with independent inference, and exercise budget-one rotation, prefix reuse, cancellation, EOS, context limits and partial writes.

### Local benchmark

Run `.\.venv\Scripts\python.exe -m experiments.benchmark_mixed` with the README environment. The [benchmark](../experiments/benchmark_mixed.py) uses the example above, Qwen2.5-0.5B-Instruct CPU FP32, four threads, a fresh pool per trial, one warm-up per mode and three measured trials alternating order. Each run matched dense cached greedy generation. Times exclude model loading, tokenization and pool construction.

| Mode | Output tokens/s | Largest A gap ms | B first token ms | Total ms | Rounds | Mixed rounds |
|---|---:|---:|---:|---:|---:|---:|
| Phase 12 | 2.94 | 1553.74 | 1070.23 | 3747.62 | 8 | 0 |
| Chunk 16, budget 17 | 2.12 | 857.04 | 2998.03 | 5192.24 | 9 | 6 |
| Chunk 32, budget 33 | 3.77 | 608.06 | 1708.01 | 2921.00 | 8 | 3 |

Each cell is a median. The A gap measures the longest interval between visible A events in a trial, starting at first sampling and then using step returns. B first-token time runs from submission to sampling. Throughput counts eleven output tokens. The 32-token configuration improved streaming continuity and throughput here while delaying B. Smaller chunks required more rounds. This short CPU experiment cannot establish a universal optimum.

Dense packed attention still computes N times K scores per head, including masked cross-request entries. A query budget alone cannot bound history memory or wall time. Native variable-length attention, GPU performance and long-context tail latency remain unverified.

**Interview question.** Why skip the vocabulary projection for partial prompts? Every layer must store KV for future queries, but the next prompt token is already known. Only the final prompt position needs a distribution to start generation.

Verification passed with 102 Python tests and the standalone C++ allocator. Run `.\.venv\Scripts\python.exe -m pytest -q` and `.\build\test_block_allocator.exe`.
## 22. Phase 13 Python and C++ integration

### Choosing the experiment

I warmed up the Phase 12.5 run at 0793ee6 and profiled one more call to run(model, jobs, 32) with cProfile. This measures elapsed time attributed to Python calls, including synchronous CPU work below them. Nested times overlap.

| Function | Calls | Cumulative ms |
|---|---:|---:|
| Whole run | 1 | 2394 |
| project | 1352 | 1874 |
| grouped_attention | 192 | 139 |
| rms_norm | 392 | 91 |
| rotate | 384 | 58 |
| Both batch write_layer methods combined | 192 | 50 |

The largest cost is matrix multiplication inside project. PyTorch already dispatches it to optimized native routines. Replacing those would require competitive matrix kernels. The standalone C++ block allocator also lacks the prefix trie's shared ownership rules. I chose the most frequently called normalization operation because it has several small tensor operations and a simple boundary. Even a free normalization would give only 2394 / (2394 − 91) ≈ 1.040× speedup here if other costs stayed fixed.

### One token by hand

A token has a vector of features. RMSNorm rescales its magnitude without subtracting its mean. For width D, compute s = 1 / √(ε + Σᵢ xᵢ² / D), then yᵢ = xᵢ s wᵢ. The learned weight w gives each feature its own scale. Positive ε keeps the denominator nonzero.

Try this illustrative example after building the DLL. For [3, 4], mean square is 25/2. Choosing ε = 3.5 makes the denominator 4. Multiplying [0.75, 1] by [2, 0.5] gives [1.5, 0.5].

```python
import torch
from app.rmsnorm import native_rms, rms_norm

with torch.inference_mode(), native_rms():
    print(rms_norm(torch.tensor([[3., 4.]]), torch.tensor([2., .5]), 3.5))
```

### Following a real batch

1. [TokenScheduler.step](../app/token_scheduler.py) starts A with five tokens. After its first output, B arrives with 82 tokens. The next forward packs one A decode query and 32 B prompt queries. The hidden tensor is [1, 33, 896]. Each row is normalized independently, so no request can influence another through RMSNorm.
2. [decoder_block](../app/transformer.py) normalizes before attention and before the feed-forward network. Eight forwards × (24 layers × 2 + one final normalization) explains 392 calls. Final normalization can see fewer rows because only ready requests need logits.
3. [native_rms](../app/rmsnorm.py) loads a versioned C symbol with ctypes, declares pointer and integer widths and selects it in the current context. The finally block restores the prior selection even on exceptions. Wrap the scheduler loop once to avoid loading per layer. Missing DLLs fail explicitly on opt-in. Regular imports need no compiler.
4. In inference mode, contiguous CPU FP32 inputs and a matching weight vector can go directly to [inferx_rms_v1](../cpp/rms.cpp). Python allocates a separate result. data_ptr gives the address of the first element. A contiguous row starts at offset r × D, so the kernel treats all leading dimensions as rows. It sums squares in double precision, computes a float scale and writes the scaled features in a second pass. No intermediate squared or normalized tensor is allocated.
5. PyTorch owns the memory throughout the synchronous call. The raw function trusts buffer lengths and alignment. Never pass arbitrary pointers or mutate inputs concurrently. It rejects nulls, invalid sizes and nonpositive or nonfinite epsilon. Other layouts, dtypes and ordinary gradient-enabled execution use the reference expression. This is an inference experiment with ordinary finite activations. Reduction order and overflow behavior differ from FP32 PyTorch, so bitwise equality is not guaranteed.

### Reading the measurements

[benchmark_native.py](../experiments/benchmark_native.py) times five groups of 1,000 calls per shape and reports the median in microseconds per call. Inputs are synthetic FP32 with width 896 and ε = 0.000001.

| Rows | Reference | Full native wrapper | Preallocated ctypes call | Null rejection |
|---:|---:|---:|---:|---:|
| 1 | 92.74 | 28.15 | 3.99 | 2.71 |
| 33 | 132.24 | 93.31 | 60.10 | 2.77 |

The preallocated call includes the language crossing and arithmetic. The null probe skips arithmetic but includes Python argument preparation and error checking inside C++. It approximates the cost of a tiny call. For one row the full wrapper adds about 24 µs over the preallocated call for dispatch, checks, allocation and extracting pointers. These isolated timings cannot be multiplied by 392 to predict a live run.

The second test reuses [benchmark_mixed.run](../experiments/benchmark_mixed.py) with chunk 32 and budget 33 on local Qwen2.5-0.5B-Instruct CPU FP32 with four threads. One warm-up each, six measured trials each in alternating order. The reference uses the Phase 12.5 formula with the new disabled dispatch check. Both exclude DLL loading, model loading, tokenization and pool creation. Every run matched all 11 IDs from dense cached greedy generation and released the pool. Both took eight rounds including three mixed rounds.

| Median | Output tok/s | Longest A gap ms | B first token ms | Total ms |
|---|---:|---:|---:|---:|
| Phase 12.5 path | 4.704 | 510.74 | 1412.51 | 2338.92 |
| Native RMSNorm | 4.696 | 515.07 | 1417.74 | 2342.34 |

Total milliseconds in trial order, rounded to integers, were 2452, 2408, 2302, 2263, 2374, 2304 for the reference and 2340, 2358, 2368, 2345, 2313, 1659 for native. The last native trial was unusually fast and was retained. The 0.15% median latency regression is much smaller than the variation. Leave native execution opt-in. This small sample cannot establish a reliable speedup or slowdown, parity for all prompts, or performance on GPUs.

### Interview questions

**Why can a faster kernel leave throughput unchanged?** Most time goes to projections. A small local saving competes with binding costs and run-to-run variation.

**Why does inference mode matter?** Raw writes create no autograd graph. Training needs the PyTorch expression to compute gradients.

**How would you verify correctness?** Compare tensors within tolerance, then compare actual generated IDs. Even a small change can reverse two nearly tied logits. [Tests](../tests/test_native_rms.py) also cover odd widths, zero vectors, missing libraries, error recovery and fallback. See the [README](../README.md) for commands.

## 23. Phase 14 HTTP serving

This section describes the Phase 14 baseline at `fcc4c21`. Phase 15 replaces the future, streaming rejection and unbounded queue. See [current startup commands](../README.md#run-phase-15-on-windows).

### What changed and why

Before this phase a successful HTTP response proved that FastAPI could parse a string. Now another program can call InferX without importing PyTorch. The client supplies JSON, the server owns model weights and temporary attention memory, and the response contains only the continuation. The [HTTP smoke test](../experiments/smoke_api.py) starts its own server on a free loopback port.

### Follow one request from the socket to a token

1. Uvicorn imports [main.py](../app/main.py). Import registers routes. On startup, lifespan calls Engine.load once per process. [ModelLoader](../app/model_loader.py) loads the pretrained tokenizer and FP32 weights and sets evaluation mode. Evaluation changes training-dependent layers. Separately, inference mode in [TokenScheduler.step](../app/token_scheduler.py) avoids recording a gradient graph.
2. Send the following body to POST /v1/completions. [CompletionRequest](../app/schemas.py) checks types and ranges. The route checks the model name and rejects streaming before scheduling. The generated request ID distinguishes even identical prompts. The created field counts Unix seconds.

```json
{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"The capital of France is","temperature":0,"max_tokens":4}
```

3. In [Engine.generate](../app/engine.py), a future represents one answer that will become available later. The handler enqueues the ID, options and future, then awaits that future. This releases the event loop to accept another HTTP request. The worker keeps a dictionary keyed by ID so responses can finish in a different order.
4. Engine._submit calls the tokenizer. A tensor is an array with a shape, element type and device. Here input_ids is a CPU integer array of shape [1, 5]. One row contains five vocabulary indices. The attention mask has five ones because every position is real. The worker saves the input length now because the scheduler later replaces the prompt with a single new ID.
5. [DecodeScheduler.submit](../app/decode_scheduler.py) reserves enough capacity at admission for the worst case. With prompt length P, generation limit G and block size B, the reservation is ceil((P + G - 1) / B). The last predicted token never needs to become an input. Here ceil(8 / 16) = 1 block. Allocation happens as KV entries are written. Two requests of at most 2,048 tokens each fit in 256 blocks of 16 positions.
6. During prefill the embedding lookup selects five rows of width 896. Each decoder layer mixes information from allowed earlier positions and the current one. The final projection gives one score per vocabulary entry for the next token. The mixed path returns one such vector per ready sequence. A long prompt can consume several 32-token chunks before it has any output. An empty event list alone cannot mean completion.
7. For temperature zero, argmax selects the index of the largest score. With positive temperature T, probabilities are proportional to exp((z_i - max(z)) / T). Subtracting the maximum prevents overflow without changing ratios. [Sampling](../app/sampling.py) optionally keeps the k largest scores and then the smallest sorted prefix reaching probability p, renormalizes and draws once. A seeded request gets its own CPU generator so another client's draws do not advance its random stream.
8. For this prompt the first selected ID was 12095. The next forward receives [[12095]] with shape [1, 1] and reads the previous five positions from the cache. Three more selections give 13, 1084 and 374. The scheduler retires the request, closes its cache scope and returns the block. The engine decodes the four generated IDs together, preserving the leading space.

The following excerpt omits the varying ID, timestamp and model fields.

```json
{
  "object": "text_completion",
  "choices": [{"index": 0, "text": " Paris. It is", "finish_reason": "length", "logprobs": null}],
  "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
}
```

An EOS selection gives finish_reason "stop". It counts as a generated ID even when skip_special_tokens hides it. Counting words or re-encoding the displayed string would give misleading usage.

### Try the client and inspect the tensors

With the README server running, save this client as a Python script and run it with the project interpreter. It uses the standard library. Change max_tokens to 32 to give the chat answer more room.

```python
import json
from urllib.request import Request, urlopen

def post(path, **body):
    req = Request("http://127.0.0.1:8000" + path,
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)

print(post("/generate", prompt="The capital of France is", temperature=0, max_tokens=4))
chat = post("/v1/chat/completions", model="Qwen/Qwen2.5-0.5B-Instruct",
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            temperature=0, max_tokens=4)
print(chat["choices"][0]["message"], chat["usage"])
```

For a separate offline exercise, run this in Python from the repository root. Only tokenizer files are needed. Compare the raw and formatted inputs.

```python
from transformers import AutoTokenizer
from app.model_loader import ModelLoader

tok = AutoTokenizer.from_pretrained(ModelLoader.MODEL_NAME, local_files_only=True)
x = tok("The capital of France is", return_tensors="pt")
print(x.input_ids.shape, x.input_ids.tolist(), x.attention_mask.tolist())
print(repr(tok.decode([12095, 13, 1084, 374])))
messages = [{"role": "user", "content": "What is 2 + 2?"}]
formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(repr(formatted))
print(tok(formatted, add_special_tokens=False, return_tensors="pt").input_ids.shape)
```

Chat history is supplied afresh on each request. Qwen's template inserts role boundaries and an assistant generation cue. The second tokenizer call disables extra special tokens because the template already supplies them. In the local run the full chat input occupied 37 positions. The four output IDs [17, 488, 220, 17] decoded to "2 + 2". The limit cut off the answer before a result appeared. This exercise checks serving fidelity, not arithmetic quality.

### Contract and failure experiments

| Route | Behavior |
|---|---|
| GET /health | 200 when loaded. A failed load leaves the process reachable with 503 until restarted. |
| GET /v1/models | Lists the configured model, even when unavailable. The zero creation timestamp is a placeholder. |
| POST /generate | Single prompt, no model field. Returns a text field. Schema failures retain 422. |
| POST /v1/completions | Required model and one prompt. Read choices[0].text. |
| POST /v1/chat/completions | Required model and 1 to 128 text messages with system, user or assistant roles. Read choices[0].message.content. |

Each prompt or message must contain non-whitespace text and fit 32,768 characters. Shared defaults are max_tokens 100, temperature 0.7, top_p 1, top_k 0 and no seed. Temperature ranges from 0 to 2, top_p is in (0, 1], top_k is a nonnegative integer and seeds range from 0 through 2^63 - 1. The /v1 routes accept n=1 and stream=false. Arrays of prompts, tools, custom stop strings, log probability requests and unknown fields are unsupported. This is a subset of the wire format. No SDK compatibility matrix was tested.

Try setting max_tokens to 0, sending the string "4" or adding stream=true to the text request. Each returns HTTP 400 on /v1. For example, the streaming response is

```json
{"error":{"message":"Streaming is unsupported","type":"invalid_request_error","param":"stream","code":"unsupported"}}
```

A wrong model returns 404. Setting max_tokens to 2048 with the five-token prompt passes numeric validation but fails the combined context check with 400 before KV allocation. The service cap is deliberately smaller than Qwen's model context. An inference exception returns 500 with a generic message. The server logs details locally. A failed shared forward can have partially updated several layers, so the worker fails the current group and clears remaining reservations before processing more requests.

### Ownership and tradeoffs

The essential scheduling loop is shown in abbreviated pseudocode. Compare it with Engine._run.

```python
while work_remains:
    admit_up_to_two_requests()
    await asyncio.to_thread(scheduler.step)
    resolve_futures_for_finished_requests()
```

The worker awaits each submission and step before touching the scheduler again. Different executor threads may run successive calls, but only one call mutates this pool at a time. Each round has a 64-query budget shared across prefill and decode. A second arrival can join between rounds without waiting for the first answer. A lock around an entire generation would simplify ownership but serialize clients. Multiple independent worker processes would duplicate model memory.

Shutdown places a sentinel behind accepted work and drains it before closing the scheduler. Shielding the future lets accepted work finish even if a handler is cancelled. This spends CPU on disconnected clients. The input queue is unbounded, and schema checks do not cap raw HTTP body size. Keep this local. Phase 15 should bound waiting work, reject overload, stream tokens and reclaim disconnected requests. There is no authentication, cross-request prefix reuse or production load test here.

### Verification and interview practice

Run the following from the repository root with the offline and thread variables set as in the README.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.smoke_api
```

[API tests](../tests/test_api.py) use a tiny randomly initialized Qwen and controlled tokenizer. They exercise actual scheduler code, both stop reasons, malformed inputs, legacy response compatibility, four concurrent seeded clients, a failed forward followed by success, unavailable startup and shutdown cleanup. The full suite passed 127 tests in 37.84 seconds with the Phase 13 DLL available.

The smoke test used offline Qwen on CPU FP32 with four OpenMP and MKL threads. Two clients sent the requests above over real loopback HTTP. A test-only wrapper recorded IDs by response ID. Dense cached generate_ids independently processed each input, including direct template tokenization for chat. Both sets of four IDs, decoded strings and token counts matched. All 256 blocks were available with no pending states. This compares two InferX paths sharing decoder code. It cannot establish correctness against an independent implementation or a throughput improvement.

**Why use async when the model is CPU-bound?** Awaiting the worker leaves the event loop free for other sockets. The model still pays the full computation cost.

**Why check usage separately from text?** Special tokens can disappear during decoding. Correct-looking text can hide a wrong prompt template or EOS count.

**Why distinguish 400 from 503?** The client can correct an invalid token budget. A valid request sent to an unloaded model requires the service to recover.

**Can a seed guarantee identical answers on every device?** It controls draws. Numerical differences in logits or changes to sampling algorithms can still change the selected IDs.

## 24. Phase 15 streaming and cancellation

### From one tensor to one visible fragment

[Run the server and both curl clients](../README.md#run-phase-15-on-windows). Start with the France prompt, temperature zero, max_tokens four and stream true. Leave stream out for the Phase 14 JSON shape, including usage. The legacy /generate route still accepts only its original fields.

1. FastAPI validates the body. [CompletionResponse](../app/main.py#L110) runs a disconnect listener alongside generation. After the body has been read, the server can signal http.disconnect even while the response is waiting for its first token.
2. [Engine.submit](../app/engine.py#L115) inserts an ID and job into a FIFO dictionary and wakes the worker. A dictionary lets a departing client remove its own waiting job directly. Only the event loop edits this dictionary. No await separates the capacity check from insertion.
3. [The worker](../app/engine.py#L149) admits up to two sequences. The tokenizer produces five integer indices in a [1, 5] tensor. The embedding matrix maps each index to 896 numbers. Attention caches keys and values for those five positions. The last hidden vector h gives scores z = W h, one per vocabulary entry. In simplified PyTorch, for one ready row, selection looks like this.

```python
# logits has shape [ready_rows, vocabulary_size]
next_id = logits[0].argmax().item()  # scalar tensor to Python integer
next_input = torch.tensor([[next_id]], dtype=torch.long)
```

4. The first selected ID was 12095. It decodes to " Paris" including its space. The next forward takes that single ID with the prior KV history. ID 13 adds a period. The last two IDs add " It" and " is". Neither the tensor math nor sampling depends on HTTP framing.
5. [Job.publish](../app/engine.py#L59) decodes the generated prefix, skips special tokens and holds trailing Unicode replacement characters until more bytes arrive. If decoding two successive prefixes gives " Paris" and " Paris.", only "." is new. A partial prefill may yield nothing. At completion the full decode supplies the remaining suffix, including any final replacement character. A changed previously emitted prefix is an error. Repeated decoding costs up to 1 + ... + G = G(G+1)/2 token visits for G generated IDs. An incremental byte decoder could reduce this work but would need tokenizer-specific tests.
6. [The SSE formatter](../app/main.py#L81) writes UTF-8 data lines separated by blank lines. The first output is awaited before committing HTTP 200 so prompt errors still get a JSON status. Each JSON chunk repeats its request ID, model, creation time and object. Text uses text_completion. Chat uses chat.completion.chunk and begins with the assistant role. The examples below omit shared metadata, index and logprobs. They illustrate the end of the text stream.

```text
data: {"choices":[{"text":" is","finish_reason":null}]}

data: {"choices":[{"text":"","finish_reason":"length"}]}

data: [DONE]

```

For chat, concatenate delta.content when present. The last delta is empty. An EOS token yields stop and the generation cap yields length. A transport read can contain multiple frames or part of one. This client reads lines because InferX writes each event on one data line. Run it with the local server up.

```python
import json
from urllib.request import Request, urlopen

body = dict(model="Qwen/Qwen2.5-0.5B-Instruct", stream=True, temperature=0,
            max_tokens=4, messages=[dict(role="user", content="What is 2 + 2?")])
req = Request("http://127.0.0.1:8000/v1/chat/completions",
              json.dumps(body).encode(), {"Content-Type": "application/json"})
with urlopen(req, timeout=120) as response:
    for line in response:
        if line.strip() == b"data: [DONE]":
            break
        if line.startswith(b"data: "):
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            print(event["choices"][0]["delta"].get("content", ""), end="", flush=True)
    else:
        raise EOFError("Stream ended early")
```

### Ownership, capacity and failure paths

| Situation | Client observation | Worker behavior |
|---|---|---|
| Eight waiting slots occupied | 503 overloaded with Retry-After 1 | No tokenization or KV allocation for the rejected job |
| Invalid context | 400 context_length_exceeded | Reject before scheduler submission |
| Client leaves while queued | Connection ends | Remove its dictionary entry |
| Client leaves during a forward | Connection ends | Finish the in-flight call, discard output and cancel any remaining state |
| Output queue already holds eight items | slow_consumer error if writable | Discard buffered items, signal failure and retire that sequence |
| Shared forward fails | Generic 500 before headers or SSE error after headers | Fail affected work and release outstanding reservations |
| Engine context exits | Unfinished readers receive unavailable | Stop admission, wake the worker, await in-flight work and close the scheduler |

After headers, an error frame and [DONE] end a writable stream without a successful finish reason. A broken socket may deliver neither. Retrying after partial output can duplicate text. The server has no replay cursor. The engine bounds jobs and output items. Socket buffers, already parsed HTTP bodies and connections are separate resources. A slow network may be absorbed by OS buffering before the queue fills. The limits are initial choices, not tuned capacity estimates.

The ownership invariant is that no handler calls scheduler.cancel while a thread may still be writing KV. The handler marks cancellation in a finally block. The worker awaits the thread before checking the flag. [DecodeScheduler._retire](../app/decode_scheduler.py#L87) removes the reservation and closes the cache scope. For five prompt tokens and a limit of four, ceil((5 + 4 - 1) / 16) = 1 block. For the disconnect test the limit is 64 so the reservation is five blocks. Physical blocks are allocated as positions are written. Returning a block to the pool makes it reusable within the process. Process memory need not fall.

### Reproduce the checks

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.smoke_api
```

The full suite passed 136 tests in 22.03 seconds with the native DLL available. [API tests](../tests/test_api.py) use tiny Qwen weights. A one-item queue forces a slow reader to fail alongside a healthy reader. A held forward verifies that the block stays owned until the worker returns during cancellation and shutdown.

[Loopback HTTP verification](../experiments/smoke_api.py) used cached Qwen2.5-0.5B-Instruct on CPU FP32 with four OpenMP and MKL threads. The server ran concurrent text and chat calls in each mode. The test recorded scheduler selections and compared both modes with dense cached generation. One run measured these client times from request construction.

| Request | Prompt tokens | Generated IDs | Joined output | First SSE frame | Through DONE |
|---|---:|---|---|---:|---:|
| France | 5 | 12095, 13, 1084, 374 | " Paris. It is" | 644 ms | 1387 ms |
| Arithmetic chat | 37 | 17, 488, 220, 17 | "2 + 2" | 915 ms | 1506 ms |

The first chat frame carries the role. These are single-run observations, not a latency distribution. Four tokens truncate the math reply. Parity tests agreement between paths sharing model code, not answer quality.

A test-only gate held the second forward. With one waiting slot occupied by chat, another stream got 503. The client closed after reading the first text frame. Two IDs were generated out of a possible 64. The waiting chat matched its original reply, reservations and pending work returned to zero and all 256 blocks were free. The test exercises an actual socket close. Deterministic slow-reader testing happens at the engine queue. Proxy buffering, sustained production load, full SDK compatibility and streamed usage are unverified or outside this subset.

### Interview practice

**Why avoid awaiting a full output queue?** One worker advances both rows. Blocking that worker on one client also delays every other row. A bounded nonblocking write trades the stalled stream for continued progress.

**Why wait for a forward to finish after cancellation?** A running thread still has references to KV storage. Reusing its block too soon could let it overwrite another request's keys and values.

**Does streaming reduce the number of matrix multiplications?** For the same completed token sequence the work is essentially unchanged. Streaming lets the caller read earlier, and cancellation can avoid future forwards.

**Why measure IDs and text separately?** Byte fragments and special tokens break a one-to-one correspondence. Matching IDs checks generation while matching the reconstructed string checks delivery.

## 25. Phase 16 weight-only INT8

### What changes inside a projection?

Take a token represented by 896 floats. A Qwen query projection has 896 output features. Each output is the dot product of that token with one row of weights, plus a bias. For a batch of hidden states with shape [B,T,K] and weights [N,K], PyTorch computes $Y=XW^T+b$ with shape [B,T,N]. Most of these trained numbers never change during inference. We can store them more compactly.

For output row $i$, pick $s_i=\max_j |W_{ij}|/127$ and use 1 for a zero row. Store

$$q_{ij}=\mathrm{clip}(\mathrm{round}(W_{ij}/s_i),-127,127),\qquad \hat W_{ij}=s_i q_{ij}.$$

Signed bytes also represent -128. Leaving it unused makes the range symmetric around zero. Each row gets its own FP32 scale so a large weight in one row does not coarsen the grid in all other rows. No calibration prompts or training are needed.

For [−1.27, 0.234, 0.50], the step is 0.01. Codes [−127, 23, 50] reconstruct [−1.27, 0.23, 0.50]. With input [1, 2, 3] and zero bias, the result moves from 0.698 to 0.690. Each weight changes by at most half a step up to floating point rounding. The triangle inequality gives $|\Delta y_i|\le s_i\|x\|_1/2$ for fixed input. Later layers receive changed inputs, so this is only a local bound.

### Follow the code

[ModelLoader](../app/model_loader.py) loads the normal FP32 checkpoint and calls [quantize_decoder](../app/quantization.py) only for int8. Each of 24 blocks replaces Q, K, V, attention output, gate, up and down. The original Linear leaves the model. Codes, scales and optional FP32 bias are buffers, meaning tensors owned by the module but absent from model.parameters(). Counting parameters alone would miss the compressed weights.

```python
# Equivalent reference computation for one converted layer and FP32 input x
w_hat = layer.codes.float() * layer.scale[:, None]
reference = torch.nn.functional.linear(x, w_hat, layer.bias)
```

The production path avoids constructing that full FP32 copy in Python. [project](../app/qkv.py) calls Int8Linear for converted layers. It flattens batch and time into rows, calls torch._weight_int8pack_mm with codes and scales, adds bias and restores the leading dimensions. The private operator may change across PyTorch versions. Use the tested CPU build if unavailable. This is W8A32, with FP32 inputs and outputs. It makes no guarantee about hardware instructions. The tied vocabulary embedding and output head stay shared in FP32, as do norms, attention math and KV storage. The scheduler, sampling rules and HTTP payloads stay unchanged. Choose precision once per server process. Invalid modes fail startup.

### Reproduce from the repository root

Install requirements.txt and cache Qwen/Qwen2.5-0.5B-Instruct first. Use separate processes so one loaded model cannot inflate the other's memory reading.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
foreach ($mode in "fp32","int8") {
    & $py -m experiments.benchmark_quantization $mode
    $env:INFERX_PRECISION = $mode
    & $py -m experiments.smoke_api
}
$env:INFERX_PRECISION = "fp32"
& $py -m app.run_generation --precision int8 --prefix --max-new-tokens 8
```

### Offline measurements

Windows, PyTorch 2.15.0+cpu, four threads. [Benchmark](../experiments/benchmark_quantization.py) uses one warmup and five timed dense KV runs on the five-token prompt “The capital of France is”. Greedy generation runs exactly eight steps with EOS stopping disabled. Timing excludes loading and tokenization and ends at the token callback. The first and last timestamps are summarized independently.

| Metric | FP32 | INT8 |
|---|---:|---:|
| Logical model MiB | 1884.59 | 862.00 |
| Warm process RSS MiB | 2286.86 | 1290.36 |
| Median first ID ms | 213.34 | 1849.52 |
| Median eight IDs ms | 1232.90 | 3998.71 |
| Mean next-token loss in nats | 3.2350 | 3.1440 |

Logical bytes count unique parameters plus converted buffers. RSS is one process working-set snapshot after generation, including runtime and allocator effects. Neither measures peak memory. Conversion starts from FP32 and needs temporary tensors. Disk checkpoint size is unchanged.

Both runs gave [12095, 13, 1084, 374, 279, 7772, 3283, 304], decoding to “ Paris. It is the largest city in”. For a second check, feed the same true prefixes to both models on four short sentences about Paris, freezing, triangles and Python. At position t compare logits to token t+1. Average $-\log p(x_{t+1}|x_{\le t})$ over 23 targets. Top predictions agreed on 21/23. A lower loss here cannot establish a general quality improvement. A tiny change near a tie can flip the winner and change every later prefix.

The [HTTP smoke test](../experiments/smoke_api.py) used concurrent JSON and SSE requests. INT8 matched dense INT8 on text [12095, 13, 1084, 374] and chat [17, 488, 220, 17]. The four-token chat excerpt “2 + 2” is incomplete. Overload returned 503, disconnect stopped generation after two IDs, the queued chat succeeded and all 256 blocks were free. This checks delivery and cleanup. It does not measure sustained throughput.

### Interview practice

**Why only 54% less logical memory?** A converted matrix approaches fourfold compression, but the shared vocabulary matrix alone occupies about 520 MiB and remains FP32. Scales also cost four bytes per output row.

**Why was INT8 slower?** Moving fewer bytes only helps if it saves more time than conversion and kernel costs add. The first token was particularly expensive. Profiling would be needed to isolate the cause. Keep FP32 for latency on this setup.

**Can this increase KV capacity automatically?** No. The same FP32 pages are allocated. More blocks would require a separate pool sizing change and memory measurements.

**Why test both logits and generated IDs?** Greedy decoding discards every score except the winner. Teacher forcing exposes distribution changes while keeping the input fixed.

## 26. Phase 17 Intel GPU and NPU feasibility

**Question.** Can the integrated Arc GPU or AI Boost neural processing unit run InferX's actual Qwen decoder? A driver listing only shows that Windows knows the hardware. [The probe](../experiments/benchmark_intel.py#L17) compiles a small graph for each named target, evaluates $x(2I)$ and checks every result against $2x$. Each target gets a turn even if the other fails. Next we compile the entire model and demand stable, finite results. The program rejects empty, mixed or mismatched execution device lists. There is no automatic CPU retry.

### From PyTorch to a device graph

A PyTorch module normally executes Python operations as it goes. [StaticQwen](../app/intel.py#L13) wraps the same [forward pass](../app/transformer.py#L77) used in earlier phases. OpenVINO traces tensor operations with an example, then saves a graph (XML) and constants (BIN) under ignored build/. The device compiler chooses kernels and layouts. We request FP16 weight compression at save time. That describes stored constants, with no guarantee about the arithmetic precision of every operation. This is separate from Phase 16's CPU INT8 packing.

For a linear layer with $X\in\mathbb R^{16\times d}$ and $W\in\mathbb R^{m\times d}$ we still compute $XW^T+b$. Different rounding and reduction orders can perturb a close result. A static shape gives the compiler known buffer sizes and keeps the same graph across steps. Tracing warnings about Python shape checks are expected here. Changing the width requires re-exporting and retesting. Dynamic shapes and stateful KV inputs are future experiments.

### Follow one request

The tokenizer maps “The capital of France is” to five IDs. Here is the core idea in PyTorch, with a loaded FP32 model and tokenizer.

~~~python
from app.intel import StaticQwen, WIDTH
import torch

ids = tokenizer.encode("The capital of France is")
x = torch.zeros((1, WIDTH), dtype=torch.int32)
x[0, :len(ids)] = torch.tensor(ids)
scores = StaticQwen(model)(x)               # [1, 16, vocabulary]
next_id = scores[0, len(ids) - 1].argmax().item()
ids.append(next_id)
~~~

The first real prediction comes from row 4 (zero-based), then row 5 after appending Paris. Why can we treat the whole input as valid? At row $i$, causal attention computes

$$
h_i=\sum_{j=0}^{i}\frac{\exp(q_i^Tk_j/\sqrt d)}
{\sum_{k=0}^{i}\exp(q_i^Tk_k/\sqrt d)}v_j.
$$

Future filler tokens cannot influence earlier rows. Normalization and the MLP operate independently on each row, so this holds through every block. Left padding would break that reasoning. [IntelLogits](../app/intel.py#L43) crops the output before [greedy selection](../experiments/benchmark_intel.py#L31). For prompt length $p$ and $n$ generated IDs, the last input has $p+n-1$ tokens. Hence 16 inputs can predict a seventeenth token. We always generate the requested count, even across EOS.

### Reproduce offline

Install the optional runtime once with network access. Cache Qwen/Qwen2.5-0.5B-Instruct as in Phase 3. Run from the repository root in PowerShell with Intel drivers installed.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install openvino==2026.5.1
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $py -m experiments.benchmark_intel probe
& $py -m experiments.benchmark_intel export
foreach ($mode in "fp32","int8","GPU","NPU") {
    & $py -m experiments.benchmark_intel $mode
}
& $py -m experiments.benchmark_intel GPU --once --prompt "Water freezes at" --tokens 4
& $py -m pytest -q
~~~

Re-export if the checkpoint or forward implementation changes. The tokenizer must match the exported weights. A missing plugin or compiler error means that configuration remains unverified. Check the device list and driver, then rerun the individual mode. [Unit tests](../tests/test_intel.py) exercise padding, placement rejection and generation boundaries without requiring Intel hardware.

### Offline measurements

Windows, Core Ultra 7 155H, Arc driver 32.0.101.8424, AI Boost driver 32.0.100.4512, Python 3.13.14, PyTorch 2.15.0 CPU, Transformers 5.27.0 and OpenVINO 2026.5.1. Both matrix probes passed. Each benchmark ran in a fresh process, with one warmup and five timed runs of the same five-ID prompt. All four modes use 16 positions, no KV cache and host greedy selection. The two medians are independent. Timing includes input preparation through host ID selection, excluding tokenization, loading, compilation and text decoding.

| Mode | First ID ms | Eight IDs ms | Warm process RSS MiB | Mean loss (nats) | Top IDs matching FP32 |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 180.29 | 1468.52 | 2287.36 | 3.2350 | 23/23 |
| CPU INT8 | 20322.74 | 119189.32 | 930.61 | 3.1440 | 21/23 |
| Arc GPU.0 | 100.08 | 751.30 | 1966.54 | 3.2292 | 22/23 |
| AI Boost NPU.0 | 69.70 | 586.44 | 2833.97 | 3.2364 | 22/23 |

All produced [12095, 13, 1084, 374, 279, 7772, 3283, 304], or “ Paris. It is the largest city in”. Both Intel targets changed prediction seven from 72030 to 4271 in the Phase 16 sentence set. The NPU delivered the shortest warm time here, about 1468.52 / 586.44 = 2.50 times as fast as the matched CPU FP32 control. This compares complete software paths. OpenVINO and PyTorch use different kernels and weight formats.

The exported BIN is 942.29 MiB on disk. RSS is a single Windows process working-set sample after generation. It excludes some driver allocations and can include shared pages. It cannot establish peak usage, device memory consumption or total system savings. Phase 16's logical CPU weight counts remain useful separately.

The repeat GPU and NPU compile calls took 15.93 and 19.25 seconds. Earlier calls overlapping CPU work took 29.03 and 212.37 seconds. We did not clear driver caches or control laptop clocks, so the cause of the variation is unresolved. Use the table for warm comparisons only. Phase 16's cached CPU numbers answer a different question.

The INT8 repeat took 119.19 seconds per eight IDs versus 95.08 seconds during overlapping work. Budget time for six generations plus quality checks. The CPU packed operator processes 16 rows on every step here, whereas Phase 16 used a five-row prefill followed by single rows. That explains the extra work, but profiling is needed to explain the magnitude. The slower repeat rules out concurrent compilation as the sole cause.

### Interview practice

**What proves execution?** We requested one plugin, read EXECUTION_DEVICES from the compiled model, and synchronously retrieved real outputs. This is runtime placement evidence. Tokenization, array preparation, finite checks and argmax still run on the host. We did not profile individual kernels or measure power.

**Why can a faster accelerator feel slower?** If compilation costs $C$ seconds and a warm request saves $\Delta t$, the compilation cost alone takes more than $C/\Delta t$ requests to recover. A new CLI process recompiles. A persistent worker could reuse the compiled model. A fair cold-start comparison must also include loading on both sides.

**Why keep CPU serving?** Each eight-ID run here processes $8\times16=128$ token positions. With a five-token prompt and KV reuse, only $5+7=12$ positions need new projections. The static path also returns all vocabulary scores for every row. A serving experiment should keep KV state on device, return only needed scores and test cancellation, concurrency and tail latency before changing the default.

**Does agreement imply equal quality?** Greedy decoding asks only which logit wins. Teacher forcing measures the probability assigned to each true next token under identical prefixes. We average $-\log p(y_t\mid x_{<t})$ over 23 targets, weighting each token equally. One flipped winner can coexist with a tiny loss difference. Four sentences cannot establish general model quality.

## 27. Phase 18 live inference metrics

Phase 17 timed a fixed workload. A running service has a different problem. If a user waits two seconds for an answer, how much time passed before generation started producing IDs? Was another request waiting? Did the engine have cache space left? A snapshot gives us clues. It cannot prove which operation caused a delay.

### Follow one request

Start the server using the [README](../README.md). In a second PowerShell window run the following.

~~~powershell
$base = "http://127.0.0.1:8000"
$body = @{
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt = "The capital of France is"
    max_tokens = 4
    temperature = 0
} | ConvertTo-Json
Invoke-RestMethod "$base/v1/completions" -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod "$base/metrics" | ConvertTo-Json -Depth 4
~~~

1. [CompletionResponse](../app/main.py) passes the validated request to the engine. Both regular and streaming calls enter [Engine.submit](../app/engine.py). A full waiting queue increments `overloaded` immediately. Otherwise a Job records a monotonic start time and joins the queue. A monotonic clock measures elapsed time even if someone changes the system date.
2. The worker removes the job from the queue and counts it as active, including tokenization. The default engine allows eight waiting and two active. Prefill processes the prompt in chunks. An unfinished chunk can yield zero IDs.
3. After each successful scheduler step the event loop compares the generated list length with the previous observation. For lengths 0, 1, 2, 3, 4 the increments are 0, 1, 1, 1, 1. Only the first positive change records time to first token (TTFT). An EOS ID counts, a chat role frame does not. A partial Unicode character may need another ID before the client sees text.
4. When publication of the final result succeeds, the worker records completion latency. This includes waiting, tokenization, prefill, decoding and final text conversion. It excludes HTTP parsing and subsequent socket delivery. A disconnect before completion marks the job cancelled. A running forward can still produce IDs before cleanup. A disconnect after completion cannot undo the completed outcome.
5. [Metrics](../app/metrics.py) keeps a finished flag on each job so context cleanup cannot count a second outcome. Scheduler work runs in a thread. Only the event loop updates metrics, copying cache counts at safe boundaries. During a forward, the endpoint returns the previous cache observation without waiting for the model.

### Read the JSON

| Field | Interpretation |
|---|---|
| queue_depth, active_requests | Waiting jobs and occupied worker slots. A cancelled slot may remain occupied until a forward returns. |
| output_tokens | Lifetime generated IDs observed after successful steps, including partial work. |
| output_tokens_per_second | Sum of IDs in the current monotonic second and previous nine divided by ten. The partial second makes this approximate. Startup is zero padded and idle buckets expire on reads too. |
| ttft_ms | Last 1,024 first-ID observations, including jobs that later fail or disconnect. |
| latency_ms | Last 1,024 successful jobs. Each timing object has count, p50, p95 and p99. Empty values are null. |
| outcomes | Lifetime completed, cancelled, overloaded, invalid (engine prompt rejection), failed, unavailable and slow_consumer counts. HTTP schema errors and unknown models never enter the engine. |
| kv_cache | total_blocks, used_blocks, reserved_blocks and utilization (used / total). Reservations budget future growth. Never add them to physical usage. The pool storage is preallocated, so freeing a block need not reduce process memory. |

**Worked example, illustrative only.** A job joins at 1.00 s, produces its first ID at 1.25 s and finishes at 2.25 s. TTFT is 250 ms and latency is 1,250 ms. Four IDs alone in the ten buckets give 0.4 IDs/s. The same request's post-first-token rate is (4 − 1) / (2.25 − 1.25) = 3 IDs/s. That second number answers a different question from aggregate service throughput.

For sorted durations [100, 120, 140, 900] ms the nearest rank is ceil(p × n / 100), counting from one. p50 selects item 2 (120 ms), p95 and p99 select item 4 (900 ms). Sorting two bounded copies on each poll keeps the generation path simple. At high scrape rates consider histograms. Percentiles cannot be averaged across workers.

### Verify offline

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $py -m pytest -q
& $py -m experiments.smoke_api
~~~

[Clock tests](../tests/test_metrics.py) control elapsed time without sleeping. [API tests](../tests/test_api.py) use a small model. The [HTTP experiment](../experiments/smoke_api.py) starts its own loopback server on a free port, checks concurrent text and chat responses against dense cached generation, repeats with SSE, then pauses a forward and reduces waiting capacity to one to force overload and cancellation.

### Observed results

Windows, Python 3.13.14, cached Qwen2.5-0.5B-Instruct, CPU FP32, four OpenMP and MKL threads. All 149 tests passed in 151.78 s. The HTTP run overlapped the suite. The five-ID text prompt produced [12095, 13, 1084, 374] (" Paris. It is"). The 37-ID templated chat asking "What is 2 + 2?" produced [17, 488, 220, 17] ("2 + 2"). The four-token limit truncates the answer. Regular, streamed and dense cached IDs agreed.

| Snapshot | Waiting / active | Output IDs | IDs/s | Used / reserved blocks |
|---|---:|---:|---:|---:|
| Startup | 0 / 0 | 0 | 0 | 0 / 0 |
| After four jobs and dense checks | 0 / 0 | 16 | 0 | 0 / 0 |
| Paused after overload | 1 / 1 | 17 | 0.1 | 1 / 5 |
| After queued chat | 0 / 0 | 22 | 0.1 | 0 / 0 |

The paused stream used 1/256 = 0.390625% of the pool. The excess request got HTTP 503 with Retry-After. The disconnected stream generated two IDs. Five successes × four IDs plus those two equals the scheduler total of 22. All 256 blocks returned. The dense comparison took long enough for the first 16 IDs to age out of the rate window.

| Final metric | Samples | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| TTFT | 6 | 30038.19 | 49279.14 | 49279.14 |
| Completion | 5 | 63496.20 | 84862.83 | 84862.83 |

Client text SSE first frame / total took 3,930 / 45,259 ms and chat took 36,891 / 63,501 ms. This run was unusually slow. The cause is unresolved. Concurrent testing, different prompt sizes and an intentional pause make these poor speed estimates. We did not isolate instrumentation overhead. Repeat under controlled load in the benchmarking phase.

### Dashboard and interview practice

Poll GET /metrics from the Next.js server once per second with caching disabled. Plot utilization multiplied by 100. Show missing percentiles as “no samples” and HTTP 503 as unavailable. Keep the last good reading marked stale on connection errors. Short spikes can fall between polls. The endpoint is local JSON with no prompt text or request IDs. Protect access before external deployment.

**Why six TTFTs but five completions?** The cancelled stream produced its first ID. The overloaded request never entered the queue. Showing outcomes beside successful latency exposes dropped work.

**Why can the queue grow with low cache use?** The worker can be busy computing with both active slots occupied. Increasing cache capacity alone cannot remove that constraint.

**Why use in-memory JSON?** One worker and a local dashboard need no storage service. Restarts lose history and multiple workers report separate views. Use an external collector and mergeable histogram buckets for fleet-wide reporting.

## 28. Phase 19 Next.js monitoring dashboard

Phase 18 produces one snapshot. Phase 19 keeps enough snapshots to see how load, output rate and latency move together. Start with the [README commands](../README.md#phase-19--nextjs-monitoring-dashboard). The page starts empty until a real snapshot arrives.

![Dashboard with simulated test traffic](dashboard.png)

*Illustration from the browser test using a minute of synthetic data. The measured Qwen results are listed separately below.*

### Follow one request through the code

With both servers running, open http://127.0.0.1:3000 and leave the tab visible. In a third PowerShell terminal run this command.

~~~powershell
$body = @{
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt = "The capital of France is"
    temperature = 0
    max_tokens = 4
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/completions -ContentType "application/json" -Body $body
Invoke-RestMethod http://127.0.0.1:3000/api/metrics | ConvertTo-Json -Depth 4
~~~

1. The POST goes directly to FastAPI. Phase 18 counts generated IDs and records the elapsed times. The dashboard only reads metrics. Clicking Pause leaves generation running.
2. The [React page](../dashboard/app/page.jsx) runs a polling loop in the browser. Its fetch targets /api/metrics on the same origin as the page. A Next.js route handler is server code that answers an HTTP request.
3. The [route handler](../dashboard/app/api/metrics/route.js) reads INFERX_API_URL on the server, constructs a fixed /metrics path, refuses redirects and disables caching. This avoids opening FastAPI to cross-origin browser requests. A URL passed by a visitor cannot change the target.
4. [Validation](../dashboard/lib/metrics.mjs) checks the expected fields before the browser plots anything. Request counts must be nonnegative integers, percentiles must be ordered, and cache utilization must agree with the block counts. Zero timing samples require null percentiles. An unavailable model returns 503, a malformed snapshot or failed connection returns 502, and a three-second upstream timeout returns 504.
5. A successful response gets a browser receipt timestamp. React state holds the recent rows. Changing state renders updated cards and Recharts SVG paths. Hover over a point for values. Switch between Completion and TTFT to inspect each distribution. The summary cards always show median TTFT and P95 completion latency.
6. The next poll waits for the previous request to finish. For a 120 ms fetch the remaining wait is about 880 ms. A slow fetch gets at least 100 ms of rest before retrying. A six-second browser timeout bounds a stalled proxy call. The effect cleanup aborts the pending request and clears the timer on pause or unmount.

### Reading the display

| Display | Calculation and scope |
|---|---|
| Throughput | Server's ten-bucket count divided by 10, in generated IDs/s. Each poll reads the already calculated rate. |
| First token and tail latency | P50 TTFT and P95 completion time, in ms. With no observations the value is a dash. |
| Output tokens | Engine lifetime total, including work done before cancellation. |
| Latency lines | P50, P95 and P99 from the last 1,024 observations of the selected metric. A point is a snapshot of percentiles, never the duration of the poll. |
| Request load | Active includes processing slots, queued counts waiting jobs. Both can return to zero between polls. |
| KV cache | Ring uses 100 × used / total. Reservations are shown separately. |
| Outcomes | Each bar width is 100 × category count / sum of all seven counts. With no outcomes all widths are zero. |

**Illustrative arithmetic.** If 64 of 256 blocks are occupied then the ring reads 25%. If 8 jobs completed, 1 was cancelled and 2 were overloaded, the completed share is 8 / 11 × 100 ≈ 72.73%. If the next poll also reports eight completions, the total stays eight. Adding cumulative counts would double count work.

### What happens if the server disappears?

A healthy but idle engine reports Live, zero activity and possibly no timing samples. A failed poll retains the last good snapshot, marks it stale and retries. The chart ends at the last successful update. On recovery, a gap greater than 2.5 seconds inserts a missing point so the chart does not imply continuous observations. A decrease in a cumulative counter or a backwards browser clock clears the history. A restart can go undetected if all counters catch up between polls.

The one-minute and five-minute switches change the visible time range. They do not recalculate server percentiles. At one sample per second, five minutes is about 300 observations. A 301-row cap bounds memory even with gap markers. Refreshing the page clears browser history. Each open tab polls independently. Background tabs may be throttled. Use a single inference worker and keep both services local. A shared deployment would need access controls, aggregation across workers and a persistent history store.

### Reproduce the tests

Run from the repository root after installing dependencies. The browser tests use an installed Microsoft Edge. Set BROWSER_CHANNEL to chrome to use installed Chrome instead. The browser checks start temporary loopback servers, so stop any development build using the same .next directory first.

~~~powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
Push-Location dashboard
npm.cmd ci
npm.cmd test
npm.cmd run build
npm.cmd run smoke
Pop-Location
& $py -m experiments.smoke_dashboard
~~~

- [Unit tests](../dashboard/tests/metrics.test.mjs) cover nulls, invalid fields, retention, gaps and resets.
- [Browser tests](../dashboard/tests/browser.mjs) use a controlled upstream to test polling, controls, stale readings, invalid data, timeouts and recovery. They check for horizontal overflow at 1440 and 390 CSS pixels. For documentation previews create a build directory in the repository root, set CAPTURE=1 for the simulated run and inspect build/overview-1440.png and build/overview-390.png.
- [Live check](../experiments/smoke_dashboard.py) starts a fresh engine, opens the production page in headless Edge, submits the four-token request and verifies the browser count against the API result. Both temporary servers shut down afterward.

### Observed results

Windows, Node 22.20.0, npm 10.9.3, Next.js 16.5.3, Python 3.13.14, cached Qwen2.5-0.5B-Instruct on CPU FP32 with four OpenMP and MKL threads. The Python suite passed 149 tests in 36.60 s. All three dashboard unit tests passed. The production build and the simulated and live Edge checks passed.

One real request returned “ Paris. It is”. The engine reported four output IDs, one completion, 430.30 ms TTFT and 885.05 ms completion time. All 256 blocks were free afterward. Four IDs in ten buckets gave 0.4 tok/s. With only one sample all three percentiles coincide. The request lasted less than a polling interval, so the browser could miss its active state while still displaying the completed count. These are engine observations. We did not measure browser rendering overhead or establish a speedup over Phase 18.

A repeat on the final build returned the same text and four IDs, 404.04 ms TTFT, 858.73 ms completion and zero occupied blocks at the final snapshot. Each run started a fresh engine.

### Interview practice

**Why poll instead of opening a WebSocket?** The API already returns small snapshots and a one-second target is sufficient for a local overview. Push delivery could reduce idle requests and capture shorter transitions if the engine emitted events.

**Why keep the last successful snapshot?** Replacing a connection error with zeros would suggest that all requests finished and memory was reclaimed. Stale status and the last update time preserve the distinction.

**Why keep a server-side proxy?** The browser uses one origin. The proxy applies consistent validation, timeouts and cache rules. It also adds a network hop and one upstream fetch per poll.

**Can you infer the cause of high latency from the chart?** A growing queue with stable throughput suggests demand exceeds current capacity. Separate queue, prefill and decode timing or traces would be needed to identify the bottleneck.

## 29. Phase 20 inference performance benchmarks

The dashboard tells you what is happening now. A controlled benchmark asks what changes when you alter one part of the workload. The key finding here is that two and four clients reached nearly identical throughput, yet the slowest four-client responses took about twice as long. See the [tables](benchmarks/phase20.md) and [individual observations](benchmarks/phase20.json).

### Reproduce the experiment

Use the [README commands](../README.md#phase-20--inference-performance-benchmarks) in PowerShell. Close unrelated heavy workloads first. The [runner](../experiments/benchmark_serving.py) uses loopback HTTP on an automatically allocated port. It runs clients, Uvicorn and the model in one process. Neither the dashboard nor a separate API instance is required.

For a longer run, use the same environment and increase the number of bursts per case. Run these commands independently of the timed run when checking the code.

~~~powershell
& $py -m experiments.benchmark_serving --repeats 10 --output build/longer.json
& $py -m experiments.report_serving build/longer.json
& $py -m pytest -q
Push-Location dashboard
npm.cmd test
Pop-Location
~~~

The [report generator](../experiments/report_serving.py) reads the JSON and writes a sibling Markdown file. Use a new filename for each comparison. Preserve the environment, prompt strings, limits and trial counts. Changing machine, model, thread count or power mode changes the experiment.

### Follow one completion

The client submits this JSON to POST /v1/completions.

~~~json
{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"The capital of France is","temperature":0,"max_tokens":4,"stream":true}
~~~

1. The server starts with offline weights. Startup timing begins immediately before starting the server thread and ends at readiness. Imports, model download and process launch are outside the interval. The first successful metrics read precedes the first generation.
2. Client threads meet at a barrier. Releasing them together creates a burst. Each client opens a fresh connection and starts its own timer before sending the POST. Wall time for the burst includes scheduling the clients and waiting for the last response.
3. Phase 18 records time from engine submission to the first generated ID and to successful result publication. The HTTP client records the first nonempty text frame and the SSE [DONE] marker. Text buffering and network delivery can separate these clocks. Engine samples are copied from the drained server's most recent observations. Client order and engine sample order need not match.
4. The five-ID prompt produced “ Paris. It is”. The first generation reached an engine ID in 350.4 ms, visible text in 430.3 ms and DONE in 819.1 ms. A dense greedy reference verifies the final text and expected output count. Generated IDs come from the difference between engine counters before and after the burst. An SSE frame can carry more than one ID.
5. HTTP 503 counts as overload only with the matching error code. A malformed stream, missing final marker, wrong text, unexpected rejection at widths up to eight, outcome mismatch, or leftover cache reservation fails the run. HTTP controls bracket each burst outside its timing interval. A successful run writes the complete raw dataset.

### Direct comparisons

Every mode has an excluded warmup and three measured runs. Mode order reverses between rounds. Input tokenization and pool allocation are outside timing. For each direct comparison the runner requires identical greedy IDs and a fully returned pool. These direct loops disable EOS stopping to hold the output length fixed.

| Experiment | Work held constant | Change |
|---|---|---|
| Cache | Five prompt positions, eight greedy IDs | Recompute, dense cache or preallocated paged cache |
| Scheduler | Four jobs with output limits 6, 2, 4 and 4, same prompt, token budget 64, chunk size 32 | One active slot or two |

With prompt length P and output length G, recomputing every prefix processes G × P + G × (G − 1) / 2 input positions. Caching processes P + G − 1. The last sampled token is returned without a further forward. Here those counts are 68 and 12. Attention still reads past keys and values. Memory traffic, allocation, indexing and projection costs mean the position ratio is not a speed prediction.

The uncached, dense and paged medians were 1,083.5, 697.3 and 1,167.2 ms. Dense reduced median wall time by about 35.6%. Paged took about 7.7% longer than uncached in this sample. The pool supports concurrent allocation and reuse, but extra indexing can cost time. Individual trials varied substantially. Profiling would be required to identify the cause. The scheduler completed the same 16 IDs in 2,507.1 ms versus 2,079.4 ms, a 1.21× ratio. That test changes concurrency and batch membership together.

### Read the load curve

The eight HTTP cases run in forward, reverse and forward order. They use ordinary EOS handling. Across 24 timed bursts, 99 attempts produced 93 completed streams, six overloads and 384 IDs. The first request and direct tests are excluded. Four clients generated 48 IDs in about 5.53 total seconds over three bursts, giving 8.68 IDs/s. Summing per-request durations would count concurrent time more than once. The dashboard's rolling ten-bucket rate answers a different question.

For each timing series sort successful samples and take item ceil(p × n / 100), starting at one. At four clients there are 12 successful requests, so P95 and P99 both select item 12. At eight clients P95 selects item 23 of 24. The P95 client completion times were 954.2 ms at two clients, 1,896.4 ms at four and 4,175.5 ms at eight. Two clients are a reasonable starting point for this interactive workload. This is not a hard limit.

The twelve-client bursts each admitted ten and rejected two. Two active slots plus eight waiting slots explain the observed occupancy limit for a burst that fills those slots before a departure. Arrival order and service time matter. The six rejections out of 36 attempts represent 16.7%. Latency statistics exclude rejections, while the report exposes their count alongside throughput.

### Prompt length, generation length and monitoring

| One client | Median first text | Median DONE |
|---|---:|---:|
| 5 input IDs, 4 output | 225.4 ms | 634.7 ms |
| 69 input IDs, 4 output | 1,262.0 ms | 1,771.6 ms |
| 5 input IDs, 8 output | 222.9 ms | 1,446.3 ms |

The longer input adds 64 repetitions of “ hello” before the prompt. With a 32-position chunk limit, 69 positions need at least three prefill chunks. Longer output adds decode steps after the initial token. This synthetic input also changes content, so avoid generalizing to all prompts of that length.

Four-client throughput was 8.68 IDs/s normally and 7.64 with a concurrent reader targeting one GET /metrics per second. The observed difference was −12.02% across just eight extra reads. Both paths retain instrumentation. Thread scheduling, thermal changes and trial order can contribute. This does not isolate collector overhead or measure the full Next.js dashboard.

### Memory and limitations

RSS rose from 244.3 MiB after imports to 2,304.9 MiB at readiness. The largest post-run sample was 2,319.0 MiB. This includes the Python runtime, clients, model, allocator and server. The KV tensor has 96 MiB of logical capacity for 4,096 positions, or 24 KiB per position and 384 KiB per 16-position block. Reclaiming a block restores capacity inside this pool. It need not reduce RSS. Because all modes share a process and an allocated pool, these readings cannot establish per-mode RAM savings or peak memory.

This CPU FP32 test uses short local bursts and no sustained arrival stream, remote network, GPU or NPU. It does not measure distributed throughput, true cold disk startup or statistically stable tail latency. For a capacity study use longer independent repetitions, realistic prompt mixes, arrival rates, rejection limits and explicit latency objectives.

### Verification and interview practice

All 158 Python tests and three dashboard unit tests passed. [Phase 20 tests](../tests/test_benchmark_serving.py) check stream parsing, rejection accounting, cache cleanup, throughput arithmetic and exact regeneration of the published report from JSON.

**Why can more clients hurt latency without improving throughput?** Once two slots are busy, extra requests mostly wait. The queue stores work without creating compute capacity.

**Why measure first text separately from the first ID?** Some IDs produce no immediately displayable text. The client includes HTTP setup, serialization and receipt. The engine can only observe its internal events.

**Why publish raw samples?** They make medians, tail ranks and failed requests auditable. They also reveal variation that a single speedup ratio hides.

## 30. Phase 21 Local deployment and continuous integration

Phase 20 measured one machine. Phase 21 packages the same serving path so someone else can start it and check the interfaces. Start with the [PowerShell commands](../README.md#phase-21--local-deployment-and-continuous-integration).

### Follow one request

```text
Windows host                            Compose network
load_test.py  -> 127.0.0.1:8000  -----> api (FastAPI, one CPU engine)
     |                                     ^              ^
     v                                     |              | read-only
build/load_test.json                       | /metrics     Qwen cache
     | read-only                           |
     +-------------------------------> dashboard (Next.js)
browser       -> 127.0.0.1:3000  ---------^
```

1. The [API image](../Dockerfile) starts one Uvicorn worker. FastAPI calls Engine.load during startup. One process owns the weights, scheduler, KV pool and counters. Extra workers would each allocate another model and split the metrics. Four OpenMP and MKL threads control CPU math independently of the worker count.
2. Compose waits for HTTP 200 from /health. A running process can still return 503 when model loading fails. Next.js then starts and its health check fetches /api/metrics, testing the proxy as well as the web server.
3. The browser calls the same origin for metrics. Inside Next.js, INFERX_API_URL points to http://api:8000 because Compose resolves service names. Inside the dashboard, localhost means the dashboard itself. Both servers listen on all interfaces inside their containers so port forwarding works. Only 127.0.0.1 is published on Windows.
4. [load_test.py](../load_test.py) sends chat requests directly to FastAPI and replaces the JSON snapshot after each result. The dashboard reads ../build/load_test.json from /srv/dashboard. Mounting the directory keeps file replacements visible. The dashboard can read all of build, so keep sensitive files out of it. Anyone with local access to the dashboard can see prompts and answers.
5. Streaming clients connect directly to /v1/completions or /v1/chat/completions. Each server-sent event carries a piece of JSON until the final [DONE] marker. No dashboard proxy buffers that path.

### Images, files and offline operation

An image packages files and startup instructions. A container is a running instance. Compose describes how the two instances connect. A bind mount makes a host directory visible inside a container. Taking the stack down leaves host files intact.

The root build installs CPU PyTorch first, then the pinned Python requirements. The [dashboard build](../dashboard/Dockerfile) installs the npm lockfile, compiles Next.js and removes development dependencies. Both services run as non-root users. Each build context uses an allowlist so local secrets, model weights, build outputs and Windows dependencies stay outside the images. Base image tags and indirect Python dependencies can change. For byte-level repeatability, lock image digests and all dependency hashes too.

For a fresh machine with Python dependencies installed and internet access, populate the standard cache once. Skip this step if the model is already cached.

```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='main', allow_patterns=['*.json','*.safetensors','merges.txt'])"
$env:HF_HUB_OFFLINE = "1"
$env:INFERX_MODEL_CACHE = "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
Get-Content "$env:INFERX_MODEL_CACHE/refs/main"
```

Windows used revision `7ae557604adf67be50417f59c2c2f167def9a775`. The upstream main branch can move. Keep a copy of the complete repository cache for repeat runs. With a custom Hugging Face cache, set INFERX_MODEL_CACHE to that model's directory. Include blobs when snapshots contain links. Compose mounts only this repository under /hub. The API uses HF_HUB_OFFLINE=1. After building both images, use `docker compose up -d --no-build --pull never --wait` for an offline restart.

### Inspect and troubleshoot

```powershell
docker compose ps
docker compose logs --tail 80 api dashboard
Invoke-RestMethod http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:3000/api/metrics
Invoke-RestMethod http://127.0.0.1:3000/api/load-test
```

- If Docker is missing, install or start Docker Desktop with Linux containers. If a port is occupied, stop the earlier local server. The load client expects port 8000.
- For missing mounts or 503, check the cache variable in the current shell, Docker file sharing, cache permissions and the revision under snapshots. Check Docker memory limits if the process exits during load. Recreate the API after correcting the cache.
- If direct metrics work but the dashboard fails, inspect the service URL and dashboard logs. A null load-test response is normal until the first snapshot. Run the load client from this checkout. Four output tokens test wiring and usually truncate the reply. Try 128 for readable answers.

### Verification and CI

The [workflow](../.github/workflows/ci.yml) runs on pushes and pull requests with read-only repository access. It tests the dashboard, builds both images, runs pytest inside the API image with the checkout mounted, and creates a [tiny random Qwen](../experiments/ci_model.py) in the runner's ignored build directory. Linux skips optional Windows DLL tests when that library is absent. The [integration check](../experiments/smoke_compose.py) verifies the home page, a completed chat result, streaming termination and increased output tokens via the metrics proxy. Failure logs aid diagnosis and cleanup runs even on failures. Nothing is published or deployed to a cloud endpoint.

Windows verification used Python 3.13.14 and Node 22.20.0. All 158 Python tests passed in 113.11 seconds. All three dashboard tests and the production build passed. The live Edge test with FP32 Qwen recorded four tokens, 521.23 ms to first token, 918.04 ms to completion and zero used or reserved KV blocks afterward. This is one functional sample. Docker was unavailable locally. The tiny model checks integration only and cannot measure language quality or real-model memory use.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m pytest -q
Push-Location dashboard
npm.cmd ci
npm.cmd test
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe -m experiments.smoke_dashboard
```

**Why test beyond health?** A tokenizer can load successfully and produce an empty prompt. Sending a real request caught that exact problem in the first CI fixture.

**Why check the mount separately?** The initial Linux run built both images and passed 152 tests with six skips, then failed to open model.safetensors. The runner creates the disposable model under its own user ID. CI grants read access to that fixture and checks loading as the API user before waiting for Compose. To diagnose your own cache without changing permissions, use the following command.

```powershell
docker compose run --rm --no-deps api python -c "from app.model_loader import ModelLoader; assert ModelLoader().load_model()"
```

**What remains before public deployment?** Authentication, transport security, access controls for prompts, resource limits and sustained capacity testing need separate design. Keep the current ports local.

### Verified container result

[GitHub Actions run 52064951427](https://github.com/pranav0606881/InferX/actions/runs/52064951427) passed at `f986977`. Both images built. Linux pytest reported 152 passed and six skipped in 3.90 seconds. The API user loaded the fixture successfully. Both services became healthy, the load client reported one success and zero failures, and the smoke check confirmed the homepage, response snapshot, streaming finish event, [DONE] and increased output tokens through the dashboard proxy. Compose cleanup succeeded. The fixture's speed has no bearing on the Phase 20 benchmark.
