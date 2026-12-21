#pragma once

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// One scheduler owns the pool. Each request owns an ordered block table.
class BlockAllocator {
    using Table = std::vector<std::size_t>;
    Table free_;
    std::unordered_map<int, Table> tables_;
    const std::size_t block_size_;

public:
    BlockAllocator(std::size_t blocks, std::size_t block_size) : block_size_(block_size) {
        if (!blocks || !block_size)
            throw std::invalid_argument("Pool dimensions must be positive");
        free_.reserve(blocks);
        while (blocks) free_.push_back(--blocks);
    }

    std::size_t available() const { return free_.size(); }

    // Grow to cover tokens. Exhaustion leaves existing ownership unchanged.
    bool reserve(int request, std::size_t tokens) {
        if (!tokens) return true;
        const auto count = 1 + (tokens - 1) / block_size_;
        auto found = tables_.find(request);
        const auto owned = found == tables_.end() ? 0 : found->second.size();
        if (count <= owned) return true;
        if (count - owned > available()) return false;
        auto& table = tables_[request];
        table.reserve(count);
        while (table.size() < count) {
            table.push_back(free_.back());
            free_.pop_back();
        }
        return true;
    }

    std::size_t block(int request, std::size_t logical) const {
        return tables_.at(request).at(logical);
    }

    bool release(int request) {
        auto found = tables_.find(request);
        if (found == tables_.end()) return false;
        for (auto id : found->second) free_.push_back(id);
        tables_.erase(found);
        return true;
    }
};
