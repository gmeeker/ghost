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

#ifndef GHOST_POOL_ALLOCATOR_H
#define GHOST_POOL_ALLOCATOR_H

#include <ghost/allocator.h>

#include <cstddef>
#include <memory>

namespace ghost {

/// @brief An @c Allocator that keeps freed host memory for the next request
/// instead of returning it.
///
/// Linux and Windows hand out large blocks as fresh pages and take them back
/// on free, so code that allocates its working memory per render pays for the
/// first touch of every page, every time. Reusing the blocks removes that
/// cost (1.2x to 2.6x on CPU image filters over a 4K frame). macOS shows no
/// such cost, and the pool is harmless there.
///
/// The pool wraps another allocator, @p source, and only ever obtains memory
/// from it and returns memory to it. A host that must account for every byte
/// therefore still sees every allocation: fewer of them, with longer
/// lifetimes. Without a source the pool allocates from the C runtime.
///
/// @code
/// device.setAllocator(std::make_shared<ghost::PoolAllocator>(hostAllocator));
/// @endcode
///
/// The pool is opt in. The application that owns the device installs it; a
/// host whose own allocator already pools installs that one bare.
///
/// **Host memory.** A request of @ref kMinPooledBytes or more is rounded up
/// to a size class (@ref blockSize) so that requests of nearly the same size
/// share blocks. A freed block is kept and handed to the next request of its
/// class. The blocks kept are bounded by the limit: past it, those freed
/// longest ago are returned to the source. Smaller requests are never kept.
///
/// **Alignment.** Every block returned by @ref allocateHostMemory is aligned
/// to @ref kAlignment bytes, whatever the source's alignment.
///
/// **Declining.** If the source declines a host memory request (or there is
/// no source), the pool allocates the block itself and frees it itself; the
/// source is not passed a pointer it did not allocate. The pool does not
/// decline unless memory is exhausted.
///
/// **Buffers and images** are forwarded to the source unchanged (declined
/// when there is none). They are not pooled.
///
/// **Threads.** All methods may be called from any thread.
///
/// **Lifetime.** Blocks kept are returned when the pool is destroyed. The
/// device holds the pool, so that is after the device's last free.
class PoolAllocator : public Allocator {
 public:
  /// @brief Alignment of every block from @ref allocateHostMemory.
  static constexpr size_t kAlignment = 64;

  /// @brief Requests smaller than this are not rounded up and not kept.
  static constexpr size_t kMinPooledBytes = size_t(64) << 10;

  /// @brief Default bound on the memory kept.
  static constexpr size_t kDefaultLimitBytes = size_t(256) << 20;

  /// @param source Where memory comes from and returns to, and where every
  ///   call other than host memory goes. May be null.
  /// @param limitBytes Bound on the memory kept for reuse. 0 keeps nothing.
  explicit PoolAllocator(std::shared_ptr<Allocator> source = nullptr,
                         size_t limitBytes = kDefaultLimitBytes);
  ~PoolAllocator() override;

  PoolAllocator(const PoolAllocator&) = delete;
  PoolAllocator& operator=(const PoolAllocator&) = delete;

  /// @brief Change the bound on the memory kept. Blocks over the new bound
  /// are returned to the source before this returns.
  void setLimit(size_t bytes);

  /// @brief The bound on the memory kept.
  size_t limit() const;

  /// @brief Return kept blocks to the source, those freed longest ago first,
  /// until no more than @p keepBytes are kept. For a host's low-memory or
  /// purge notification. Memory in use is not affected.
  void trim(size_t keepBytes = 0);

  /// @brief Bytes currently kept for reuse (not in use by any caller).
  size_t cachedBytes() const;

  /// @brief The allocator this pool draws from, or null.
  Allocator* source() const;

  /// @brief The size of the block that serves a request of @p bytes.
  ///
  /// From @ref kMinPooledBytes up, the next of eight steps per power of two:
  /// at most 12.5% over the request. Below it, @p bytes itself.
  static size_t blockSize(size_t bytes);

  void* allocateBuffer(size_t bytes, const BufferOptions& opts) override;
  void freeBuffer(void* handle, size_t bytes) override;
  void* allocateMappedBuffer(size_t bytes, const BufferOptions& opts) override;
  void freeMappedBuffer(void* handle, size_t bytes) override;
  void* allocateImage(const ImageDescription& descr) override;
  void freeImage(void* handle, const ImageDescription& descr) override;
  void* allocateHostMemory(size_t bytes) override;

  /// @brief Free host memory. A pointer that did not come from this pool is
  /// passed to the source (to @c ::free when there is none).
  void freeHostMemory(void* ptr) override;

 private:
  struct State;
  std::unique_ptr<State> _state;
};

}  // namespace ghost

#endif
