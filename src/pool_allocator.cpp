// Copyright (c) 2025 Digital Anarchy, Inc. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this
// file except in compliance with the License. You may obtain a copy of the
// License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations under
// the License.

#include <ghost/pool_allocator.h>

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace ghost {

namespace {

void* alignedAllocate(size_t bytes) {
#if defined(_WIN32)
  return ::_aligned_malloc(bytes, PoolAllocator::kAlignment);
#else
  void* p = nullptr;
  if (::posix_memalign(&p, PoolAllocator::kAlignment, bytes) != 0) {
    return nullptr;
  }
  return p;
#endif
}

void alignedFree(void* p) {
#if defined(_WIN32)
  ::_aligned_free(p);
#else
  ::free(p);
#endif
}

}  // namespace

struct PoolAllocator::State {
  // A block as it was obtained: `base` is what the source (or the C runtime)
  // returned, which is not the caller's pointer when the source's memory had
  // to be aligned.
  struct Block {
    void* base;
    size_t bytes;
    bool fromSource;
  };

  struct Cached {
    void* ptr;
    Block block;
    uint64_t freedAt;
  };

  std::shared_ptr<Allocator> source;

  mutable std::mutex mutex;
  size_t limit;
  size_t cachedBytes = 0;
  uint64_t clock = 0;
  // Every block handed out and not yet freed, by the caller's pointer.
  // freeHostMemory carries no size, so this is where it comes from.
  std::unordered_map<void*, Block> live;
  // Blocks kept, by size. Each queue is in the order freed: the back is
  // reused first (most likely still in the CPU cache), the front is returned
  // to the source first.
  std::map<size_t, std::deque<Cached>> cached;

  // Removes kept blocks, least recently freed first, until at most `keep`
  // bytes remain. The caller releases `out` after unlocking.
  void evict(size_t keep, std::vector<Block>& out) {
    while (cachedBytes > keep && !cached.empty()) {
      auto oldest = cached.begin();
      for (auto it = cached.begin(); it != cached.end(); ++it) {
        if (it->second.front().freedAt < oldest->second.front().freedAt) {
          oldest = it;
        }
      }
      out.push_back(oldest->second.front().block);
      cachedBytes -= oldest->second.front().block.bytes;
      oldest->second.pop_front();
      if (oldest->second.empty()) cached.erase(oldest);
    }
  }

  void release(const Block& block) {
    if (block.fromSource) {
      source->freeHostMemory(block.base);
    } else {
      alignedFree(block.base);
    }
  }

  void release(const std::vector<Block>& blocks) {
    for (const Block& block : blocks) release(block);
  }
};

PoolAllocator::PoolAllocator(std::shared_ptr<Allocator> source,
                             size_t limitBytes)
    : _state(new State) {
  _state->source = std::move(source);
  _state->limit = limitBytes;
}

PoolAllocator::~PoolAllocator() { trim(0); }

void PoolAllocator::setLimit(size_t bytes) {
  std::vector<State::Block> released;
  {
    std::lock_guard<std::mutex> lock(_state->mutex);
    _state->limit = bytes;
    _state->evict(bytes, released);
  }
  _state->release(released);
}

size_t PoolAllocator::limit() const {
  std::lock_guard<std::mutex> lock(_state->mutex);
  return _state->limit;
}

void PoolAllocator::trim(size_t keepBytes) {
  std::vector<State::Block> released;
  {
    std::lock_guard<std::mutex> lock(_state->mutex);
    _state->evict(keepBytes, released);
  }
  _state->release(released);
}

size_t PoolAllocator::cachedBytes() const {
  std::lock_guard<std::mutex> lock(_state->mutex);
  return _state->cachedBytes;
}

Allocator* PoolAllocator::source() const { return _state->source.get(); }

size_t PoolAllocator::blockSize(size_t bytes) {
  if (bytes < kMinPooledBytes) return bytes;
  size_t power = kMinPooledBytes;
  while (power <= bytes / 2) power *= 2;
  // power <= bytes < 2 * power (or bytes is past the last power of two).
  size_t step = power / 8;
  size_t rounded = (bytes + step - 1) / step * step;
  return rounded < bytes ? bytes : rounded;  // overflow: no rounding
}

void* PoolAllocator::allocateBuffer(size_t bytes, const BufferOptions& opts) {
  return _state->source ? _state->source->allocateBuffer(bytes, opts) : nullptr;
}

void PoolAllocator::freeBuffer(void* handle, size_t bytes) {
  if (_state->source) _state->source->freeBuffer(handle, bytes);
}

void* PoolAllocator::allocateMappedBuffer(size_t bytes,
                                          const BufferOptions& opts) {
  return _state->source ? _state->source->allocateMappedBuffer(bytes, opts)
                        : nullptr;
}

void PoolAllocator::freeMappedBuffer(void* handle, size_t bytes) {
  if (_state->source) _state->source->freeMappedBuffer(handle, bytes);
}

void* PoolAllocator::allocateImage(const ImageDescription& descr) {
  return _state->source ? _state->source->allocateImage(descr) : nullptr;
}

void PoolAllocator::freeImage(void* handle, const ImageDescription& descr) {
  if (_state->source) _state->source->freeImage(handle, descr);
}

void* PoolAllocator::allocateHostMemory(size_t bytes) {
  State& s = *_state;
  const size_t size = blockSize(bytes ? bytes : 1);

  if (size >= kMinPooledBytes) {
    std::lock_guard<std::mutex> lock(s.mutex);
    auto it = s.cached.find(size);
    if (it != s.cached.end()) {
      State::Cached hit = it->second.back();
      it->second.pop_back();
      if (it->second.empty()) s.cached.erase(it);
      s.cachedBytes -= size;
      s.live.emplace(hit.ptr, hit.block);
      return hit.ptr;
    }
  }

  // A miss. The source's memory has no stated alignment, so ask for enough
  // to align it; the block remembers what the source returned.
  State::Block block{nullptr, size, false};
  void* ptr = nullptr;
  if (s.source && size <= SIZE_MAX - kAlignment) {
    block.base = s.source->allocateHostMemory(size + kAlignment);
    if (block.base) {
      block.fromSource = true;
      uintptr_t address = reinterpret_cast<uintptr_t>(block.base);
      address = (address + kAlignment - 1) & ~uintptr_t(kAlignment - 1);
      ptr = reinterpret_cast<void*>(address);
    }
  }
  if (!block.base) {
    block.base = ptr = alignedAllocate(size);
    if (!ptr) {
      // Out of memory with blocks of other sizes kept: give them back and
      // try once more.
      trim(0);
      block.base = ptr = alignedAllocate(size);
    }
    if (!ptr) return nullptr;
  }

  try {
    std::lock_guard<std::mutex> lock(s.mutex);
    s.live.emplace(ptr, block);
  } catch (...) {
    s.release(block);
    throw;
  }
  return ptr;
}

void PoolAllocator::freeHostMemory(void* ptr) {
  if (!ptr) return;
  State& s = *_state;
  State::Block block;
  std::vector<State::Block> released;
  {
    std::unique_lock<std::mutex> lock(s.mutex);
    auto it = s.live.find(ptr);
    if (it == s.live.end()) {
      // Not ours: memory the device's default path allocated after this pool
      // failed to, or that was allocated before the pool was installed.
      lock.unlock();
      if (s.source) {
        s.source->freeHostMemory(ptr);
      } else {
        ::free(ptr);
      }
      return;
    }
    block = it->second;
    s.live.erase(it);
    if (block.bytes >= kMinPooledBytes && block.bytes <= s.limit) {
      try {
        s.cached[block.bytes].push_back({ptr, block, s.clock++});
        s.cachedBytes += block.bytes;
        block.base = nullptr;  // kept
      } catch (...) {
        // Could not record it: return it instead.
        auto entry = s.cached.find(block.bytes);
        if (entry != s.cached.end() && entry->second.empty()) {
          s.cached.erase(entry);
        }
      }
      try {
        s.evict(s.limit, released);
      } catch (...) {
        // Over the limit until the next free; nothing is lost.
      }
    }
  }
  if (block.base) s.release(block);
  s.release(released);
}

}  // namespace ghost
