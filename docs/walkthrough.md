# InferX · Code walkthrough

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
