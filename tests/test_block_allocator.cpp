#include "../cpp/block_allocator.h"
#include <cassert>

int main() {
    try {
        BlockAllocator invalid(3, 0);
        assert(false);
    } catch (const std::invalid_argument&) {}

    BlockAllocator pool(3, 4);
    assert(pool.reserve(1, 1));
    assert(pool.reserve(1, 4) && pool.available() == 2);
    assert(pool.reserve(2, 4));
    assert(!pool.reserve(1, 9) && pool.available() == 1);
    assert(pool.reserve(1, 5));
    assert(pool.block(1, 0) == 0 && pool.block(1, 1) == 2);
    assert(pool.block(2, 0) == 1);
    assert(!pool.reserve(3, 1) && !pool.release(3));
    assert(pool.release(1) && !pool.release(1));
    assert(pool.reserve(3, 8));
    assert(pool.block(3, 0) == 2 && pool.block(3, 1) == 0);
    assert(pool.release(2) && pool.release(3));
    assert(pool.available() == 3);
}
