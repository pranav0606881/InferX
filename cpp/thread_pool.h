#pragma once

#include "request_queue.h"
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

class ThreadPool
{
    RequestQueue queue;
    std::function<void(const Request&)> handler;
    std::vector<std::thread> workers;
    std::once_flag stopped;
    std::atomic<std::size_t> failures{0};

    static ThreadPool*& current_pool()
    {
        static thread_local ThreadPool* current = nullptr;
        return current;
    }

    void work()
    {
        current_pool() = this;
        Request request;
        while (queue.wait_dequeue(request))
        {
            try
            {
                handler(request);
            }
            catch (...)
            {
                ++failures;
            }
        }
        current_pool() = nullptr;
    }

public:
    ThreadPool(std::size_t count, std::size_t capacity,
               std::function<void(const Request&)> process)
        : queue(capacity), handler(std::move(process))
    {
        if (!count || !handler)
            throw std::invalid_argument("Workers and handler required");
        workers.reserve(count);
        try
        {
            for (std::size_t i = 0; i < count; ++i)
                workers.emplace_back(&ThreadPool::work, this);
        }
        catch (...)
        {
            shutdown();
            throw;
        }
    }

    SubmitResult submit(const Request& request)
    {
        return queue.enqueue(request);
    }

    std::size_t failed() const
    {
        return failures.load();
    }

    void shutdown()
    {
        if (current_pool() == this)
            throw std::logic_error("A worker cannot join its own pool");
        std::call_once(stopped, [this] {
            queue.close();
            for (auto& worker : workers)
                worker.join();
        });
    }

    ~ThreadPool()
    {
        shutdown();
    }
};
