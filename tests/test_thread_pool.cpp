#include "../cpp/thread_pool.h"
#include <cassert>
#include <chrono>
#include <future>
#include <iostream>

int main()
{
    using Status = SubmitResult;
    RequestQueue queue(2);
    Request item{"old", ""};
    assert(!queue.dequeue(item) && item.request_id == "old");
    assert(queue.enqueue({"A", ""}) == Status::Accepted);
    assert(queue.enqueue({"B", ""}) == Status::Accepted);
    assert(queue.enqueue({"C", ""}) == Status::Full);
    queue.close();
    assert(queue.wait_dequeue(item) && item.request_id == "A");
    assert(queue.wait_dequeue(item) && item.request_id == "B");
    assert(!queue.wait_dequeue(item));

    // Hold one worker so the next request fills the only waiting slot.
    std::promise<void> started, release;
    auto gate = release.get_future();
    std::vector<std::string> seen;
    ThreadPool pool(1, 1, [&](const Request& request) {
        seen.push_back(request.request_id);
        if (request.request_id == "A")
        {
            started.set_value();
            gate.wait();
            throw std::runtime_error("handler failure");
        }
    });
    assert(pool.submit({"A", ""}) == Status::Accepted);
    started.get_future().wait();
    assert(pool.submit({"B", ""}) == Status::Accepted);
    assert(pool.submit({"C", ""}) == Status::Full);
    release.set_value();
    pool.shutdown();
    pool.shutdown();
    assert(pool.failed() == 1);
    assert(pool.submit({"D", ""}) == Status::Closed);
    assert((seen == std::vector<std::string>{"A", "B"}));

    ThreadPool idle(4, 1, [](const Request&) {});
    idle.shutdown();

    const int total = 20000;
    std::vector<int> completed(total);
    std::mutex results;
    auto start = std::chrono::steady_clock::now();
    ThreadPool concurrent(4, 128, [&](const Request& request) {
        std::lock_guard<std::mutex> guard(results);
        ++completed.at(std::stoi(request.request_id));
    });
    std::vector<std::thread> producers;
    for (int p = 0; p < 4; ++p)
    {
        producers.emplace_back([&, p] {
            for (int i = p; i < total; i += 4)
            {
                Request task{std::to_string(i), "Hello"};
                while (concurrent.submit(task) == Status::Full)
                    std::this_thread::yield();
            }
        });
    }
    for (auto& producer : producers)
        producer.join();
    concurrent.shutdown();
    auto elapsed = std::chrono::steady_clock::now() - start;
    assert(concurrent.failed() == 0);
    for (int count : completed)
        assert(count == 1);
    std::cout << "PASS: 20000 tasks, 4 producers, 4 workers, "
              << std::chrono::duration<double, std::milli>(elapsed).count() << " ms\n";
}
