#include <ghost/pool_allocator.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "ghost_test.h"

using namespace ghost;
using namespace ghost::test;

namespace {

const size_t kMB = size_t(1) << 20;

bool aligned(void* p) {
  return reinterpret_cast<uintptr_t>(p) % PoolAllocator::kAlignment == 0;
}

// A host allocator that records what it handed out, returns pointers that are
// deliberately not 64-byte aligned, and checks that it only gets back its own.
class RecordingSource : public Allocator {
 public:
  std::atomic<int> allocCalls{0};
  std::atomic<int> freeCalls{0};
  std::atomic<int> bufferAllocCalls{0};
  std::atomic<int> bufferFreeCalls{0};
  std::atomic<int> foreignFrees{0};
  std::atomic<bool> decline{false};

  size_t outstanding() {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_.size();
  }

  void* allocateHostMemory(size_t bytes) override {
    if (decline) return nullptr;
    allocCalls.fetch_add(1);
    void* p = static_cast<uint8_t*>(::malloc(bytes + 8)) + 8;
    std::lock_guard<std::mutex> lock(mutex_);
    live_.insert(p);
    return p;
  }

  void freeHostMemory(void* ptr) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (live_.erase(ptr) == 0) {
        foreignFrees.fetch_add(1);
        ::free(ptr);
        return;
      }
    }
    freeCalls.fetch_add(1);
    ::free(static_cast<uint8_t*>(ptr) - 8);
  }

  void* allocateBuffer(size_t bytes, const BufferOptions&) override {
    bufferAllocCalls.fetch_add(1);
    return ::malloc(bytes);
  }

  void freeBuffer(void* handle, size_t) override {
    bufferFreeCalls.fetch_add(1);
    ::free(handle);
  }

 private:
  std::mutex mutex_;
  std::set<void*> live_;
};

}  // namespace

TEST(PoolAllocatorTest, BlockSizeRoundsToEightStepsPerPowerOfTwo) {
  const size_t min = PoolAllocator::kMinPooledBytes;
  EXPECT_EQ(PoolAllocator::blockSize(0), 0u);
  EXPECT_EQ(PoolAllocator::blockSize(100), 100u);
  EXPECT_EQ(PoolAllocator::blockSize(min - 1), min - 1);
  EXPECT_EQ(PoolAllocator::blockSize(min), min);
  EXPECT_EQ(PoolAllocator::blockSize(min + 1), min + min / 8);
  EXPECT_EQ(PoolAllocator::blockSize(kMB), kMB);
  EXPECT_EQ(PoolAllocator::blockSize(kMB + 1), kMB + kMB / 8);
  EXPECT_EQ(PoolAllocator::blockSize(2 * kMB - 1), 2 * kMB);
  EXPECT_EQ(PoolAllocator::blockSize(1000000), kMB);
  EXPECT_EQ(PoolAllocator::blockSize(SIZE_MAX), SIZE_MAX);
  for (size_t bytes = min; bytes < 600 * kMB; bytes += bytes / 7 + 13) {
    size_t block = PoolAllocator::blockSize(bytes);
    EXPECT_GE(block, bytes);
    EXPECT_LE(block - bytes, bytes / 8) << bytes;
    EXPECT_EQ(PoolAllocator::blockSize(block), block) << bytes;
  }
}

TEST(PoolAllocatorTest, FreedBlockServesNextRequestOfItsClass) {
  PoolAllocator pool;
  void* a = pool.allocateHostMemory(1000000);
  ASSERT_NE(a, nullptr);
  memset(a, 0xAB, 1000000);
  EXPECT_EQ(pool.cachedBytes(), 0u);
  pool.freeHostMemory(a);
  EXPECT_EQ(pool.cachedBytes(), kMB);

  // A request of nearly the same size shares the block.
  void* b = pool.allocateHostMemory(1040000);
  EXPECT_EQ(b, a);
  EXPECT_EQ(pool.cachedBytes(), 0u);
  memset(b, 0xCD, 1040000);

  // Another class, and a second block of the first while it is in use.
  void* c = pool.allocateHostMemory(3 * kMB);
  void* d = pool.allocateHostMemory(1000000);
  EXPECT_NE(c, a);
  EXPECT_NE(d, a);
  pool.freeHostMemory(b);
  pool.freeHostMemory(c);
  pool.freeHostMemory(d);
  EXPECT_EQ(pool.cachedBytes(), 5 * kMB);

  // The block freed last is reused first.
  EXPECT_EQ(pool.allocateHostMemory(kMB), d);
  EXPECT_EQ(pool.allocateHostMemory(kMB), a);
  pool.freeHostMemory(a);
  pool.freeHostMemory(d);
}

TEST(PoolAllocatorTest, SmallBlocksAreNotKept) {
  auto source = std::make_shared<RecordingSource>();
  PoolAllocator pool(source);
  for (int i = 0; i < 3; i++) {
    void* p = pool.allocateHostMemory(4096);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(aligned(p));
    memset(p, 1, 4096);
    pool.freeHostMemory(p);
    EXPECT_EQ(pool.cachedBytes(), 0u);
  }
  EXPECT_EQ(source->allocCalls.load(), 3);
  EXPECT_EQ(source->freeCalls.load(), 3);

  void* zero = pool.allocateHostMemory(0);
  EXPECT_NE(zero, nullptr);
  pool.freeHostMemory(zero);
  pool.freeHostMemory(nullptr);
  EXPECT_EQ(source->foreignFrees.load(), 0);
}

TEST(PoolAllocatorTest, EveryBlockIsAligned) {
  auto source = std::make_shared<RecordingSource>();
  for (int withSource = 0; withSource < 2; withSource++) {
    PoolAllocator pool(withSource ? source : nullptr);
    std::vector<void*> blocks;
    for (size_t bytes : {size_t(1), size_t(63), size_t(4096), size_t(65536),
                         size_t(100000), 3 * kMB + 5}) {
      void* p = pool.allocateHostMemory(bytes);
      ASSERT_NE(p, nullptr);
      EXPECT_TRUE(aligned(p)) << bytes;
      memset(p, 0x5A, bytes);
      blocks.push_back(p);
    }
    for (void* p : blocks) pool.freeHostMemory(p);
  }
  EXPECT_EQ(source->outstanding(), 0u);
  EXPECT_EQ(source->foreignFrees.load(), 0);
}

TEST(PoolAllocatorTest, SourceSeesEveryBlockAndGetsEachBack) {
  auto source = std::make_shared<RecordingSource>();
  {
    PoolAllocator pool(source);
    for (int render = 0; render < 10; render++) {
      void* a = pool.allocateHostMemory(8 * kMB);
      void* b = pool.allocateHostMemory(2 * kMB);
      void* c = pool.allocateHostMemory(2 * kMB);
      pool.freeHostMemory(c);
      pool.freeHostMemory(a);
      pool.freeHostMemory(b);
    }
    // Ten renders, three blocks.
    EXPECT_EQ(source->allocCalls.load(), 3);
    EXPECT_EQ(source->freeCalls.load(), 0);
    EXPECT_EQ(pool.cachedBytes(), 12 * kMB);
    EXPECT_EQ(source->outstanding(), 3u);
  }
  EXPECT_EQ(source->freeCalls.load(), 3);
  EXPECT_EQ(source->outstanding(), 0u);
  EXPECT_EQ(source->foreignFrees.load(), 0);
}

TEST(PoolAllocatorTest, LimitReturnsLeastRecentlyFreedFirst) {
  auto source = std::make_shared<RecordingSource>();
  PoolAllocator pool(source, 4 * kMB);
  EXPECT_EQ(pool.limit(), 4 * kMB);

  void* a = pool.allocateHostMemory(2 * kMB);
  void* b = pool.allocateHostMemory(1 * kMB);
  void* c = pool.allocateHostMemory(2 * kMB);
  pool.freeHostMemory(a);
  pool.freeHostMemory(b);
  EXPECT_EQ(pool.cachedBytes(), 3 * kMB);
  EXPECT_EQ(source->freeCalls.load(), 0);

  // 5 MB would be kept: `a`, freed first, goes back.
  pool.freeHostMemory(c);
  EXPECT_EQ(pool.cachedBytes(), 3 * kMB);
  EXPECT_EQ(source->freeCalls.load(), 1);
  EXPECT_EQ(pool.allocateHostMemory(2 * kMB), c);
  EXPECT_EQ(pool.allocateHostMemory(1 * kMB), b);
  pool.freeHostMemory(b);
  pool.freeHostMemory(c);

  // A block larger than the limit is never kept.
  void* big = pool.allocateHostMemory(8 * kMB);
  pool.freeHostMemory(big);
  EXPECT_EQ(pool.cachedBytes(), 3 * kMB);
  EXPECT_EQ(source->freeCalls.load(), 2);

  pool.trim(2 * kMB);  // returns `b`, freed before `c`
  EXPECT_EQ(pool.cachedBytes(), 2 * kMB);
  EXPECT_EQ(source->freeCalls.load(), 3);
  EXPECT_EQ(pool.allocateHostMemory(2 * kMB), c);
  pool.freeHostMemory(c);

  pool.setLimit(0);
  EXPECT_EQ(pool.cachedBytes(), 0u);
  void* d = pool.allocateHostMemory(1 * kMB);
  pool.freeHostMemory(d);
  EXPECT_EQ(pool.cachedBytes(), 0u);
  EXPECT_EQ(source->outstanding(), 0u);
  EXPECT_EQ(source->allocCalls.load(), source->freeCalls.load());
}

TEST(PoolAllocatorTest, TrimLeavesMemoryInUseAlone) {
  PoolAllocator pool;
  void* a = pool.allocateHostMemory(kMB);
  void* b = pool.allocateHostMemory(kMB);
  memset(a, 7, kMB);
  pool.freeHostMemory(b);
  pool.trim();
  EXPECT_EQ(pool.cachedBytes(), 0u);
  EXPECT_EQ(static_cast<uint8_t*>(a)[kMB - 1], 7);
  pool.freeHostMemory(a);
  EXPECT_EQ(pool.cachedBytes(), kMB);
}

TEST(PoolAllocatorTest, DecliningSourceNeverSeesThePoolsOwnBlocks) {
  auto source = std::make_shared<RecordingSource>();
  source->decline = true;
  {
    PoolAllocator pool(source);
    void* a = pool.allocateHostMemory(kMB);
    void* small = pool.allocateHostMemory(100);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(small, nullptr);
    EXPECT_TRUE(aligned(a));
    pool.freeHostMemory(a);
    pool.freeHostMemory(small);
    EXPECT_EQ(pool.allocateHostMemory(kMB), a);

    // The source starts accepting: old and new blocks each go home.
    source->decline = false;
    void* b = pool.allocateHostMemory(kMB);
    pool.freeHostMemory(a);
    pool.freeHostMemory(b);
  }
  EXPECT_EQ(source->allocCalls.load(), 1);
  EXPECT_EQ(source->freeCalls.load(), 1);
  EXPECT_EQ(source->foreignFrees.load(), 0);
}

TEST(PoolAllocatorTest, UnknownPointerGoesToSource) {
  auto source = std::make_shared<RecordingSource>();
  PoolAllocator pool(source);
  pool.freeHostMemory(::malloc(64));
  EXPECT_EQ(source->foreignFrees.load(), 1);

  PoolAllocator bare;
  bare.freeHostMemory(::malloc(64));  // ::free; checked by sanitizers
}

TEST(PoolAllocatorTest, BuffersAndImagesGoToSource) {
  auto source = std::make_shared<RecordingSource>();
  PoolAllocator pool(source);
  EXPECT_EQ(pool.source(), source.get());
  void* handle = pool.allocateBuffer(256, BufferOptions());
  EXPECT_NE(handle, nullptr);
  pool.freeBuffer(handle, 256);
  EXPECT_EQ(source->bufferAllocCalls.load(), 1);
  EXPECT_EQ(source->bufferFreeCalls.load(), 1);
  // RecordingSource declines the rest, and so does the pool.
  EXPECT_EQ(pool.allocateMappedBuffer(256, BufferOptions()), nullptr);

  PoolAllocator bare;
  EXPECT_EQ(bare.source(), nullptr);
  EXPECT_EQ(bare.allocateBuffer(256, BufferOptions()), nullptr);
  EXPECT_EQ(bare.allocateMappedBuffer(256, BufferOptions()), nullptr);
}

TEST(PoolAllocatorTest, ConcurrentAllocateAndFree) {
  auto source = std::make_shared<RecordingSource>();
  {
    PoolAllocator pool(source, 16 * kMB);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++) {
      threads.emplace_back([&pool, &failures, t] {
        const size_t sizes[] = {100, 70000, 300000, kMB, 3 * kMB};
        for (int i = 0; i < 300; i++) {
          size_t bytes = sizes[(i + t) % 5] + size_t(i);
          uint8_t* p = static_cast<uint8_t*>(pool.allocateHostMemory(bytes));
          if (!p || !aligned(p)) {
            failures.fetch_add(1);
            continue;
          }
          // No other thread holds this block.
          p[0] = uint8_t(t);
          p[bytes - 1] = uint8_t(t);
          std::this_thread::yield();
          if (p[0] != uint8_t(t) || p[bytes - 1] != uint8_t(t)) {
            failures.fetch_add(1);
          }
          pool.freeHostMemory(p);
          if (i % 97 == 0) pool.trim(kMB);
        }
      });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(failures.load(), 0);
    EXPECT_LE(pool.cachedBytes(), 16 * kMB);
    EXPECT_LT(source->allocCalls.load(), 8 * 300);
  }
  EXPECT_EQ(source->outstanding(), 0u);
  EXPECT_EQ(source->foreignFrees.load(), 0);
}

TEST(PoolAllocatorTest, InstalledOnADevice) {
  auto source = std::make_shared<RecordingSource>();
  auto pool = std::make_shared<PoolAllocator>(source);
  {
    DeviceCPU device{SharedContext()};
    device.setAllocator(pool);
    EXPECT_EQ(device.allocator(), pool.get());

    void* a = device.allocateHostMemory(4 * kMB);
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(aligned(a));
    device.freeHostMemory(a);
    EXPECT_EQ(device.allocateHostMemory(4 * kMB), a);
    device.freeHostMemory(a);
    EXPECT_EQ(source->allocCalls.load(), 1);

    // Buffers still reach the host's allocator through the pool.
    {
      auto buffer = device.allocateBuffer(1024);
      EXPECT_EQ(source->bufferAllocCalls.load(), 1);
    }
    EXPECT_EQ(source->bufferFreeCalls.load(), 1);
  }
  pool.reset();
  EXPECT_EQ(source->outstanding(), 0u);
}
