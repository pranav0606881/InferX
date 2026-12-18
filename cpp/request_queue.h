#pragma once

#include <cstddef>
#include <condition_variable>
#include <stdexcept>
#include <utility>
#include <mutex>
#include <queue>
#include "request.h"

enum class SubmitResult { Accepted, Full, Closed };

class RequestQueue
{
private:
    std::queue<Request> requests;
    mutable std::mutex queue_mutex;
    std::condition_variable available;
    const std::size_t capacity;
    bool closed = false;

    bool pop_locked(Request& result)
    {
        if (requests.empty())
            return false;
        result = std::move(requests.front());
        requests.pop();
        return true;
    }

public:
    explicit RequestQueue(std::size_t limit = 1024) : capacity(limit)
    {
        if (capacity == 0)
            throw std::invalid_argument("Queue capacity must be positive");
    }

    SubmitResult enqueue(const Request& request)
    {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (closed)
                return SubmitResult::Closed;
            if (requests.size() >= capacity)
                return SubmitResult::Full;
            requests.push(request);
        }
        available.notify_one();
        return SubmitResult::Accepted;
    }

    // Return false on an empty queue and leave result unchanged.
    bool dequeue(Request& result)
    {
        std::lock_guard<std::mutex> lock(queue_mutex);

        return pop_locked(result);
    }

    bool wait_dequeue(Request& result)
    {
        std::unique_lock<std::mutex> lock(queue_mutex);
        available.wait(lock, [this] { return closed || !requests.empty(); });
        return pop_locked(result);
    }

    void close()
    {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            closed = true;
        }
        available.notify_all();
    }

    std::size_t size() const
    {
        std::lock_guard<std::mutex> lock(queue_mutex);
        return requests.size();
    }

    bool is_empty() const
    {
        std::lock_guard<std::mutex> lock(queue_mutex);
        return requests.empty();
    }
};
