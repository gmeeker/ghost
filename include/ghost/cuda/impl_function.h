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

#ifndef GHOST_CUDA_IMPL_FUNCTION_H
#define GHOST_CUDA_IMPL_FUNCTION_H

#include <ghost/cuda/cu_ptr.h>
#include <ghost/implementation/impl_function.h>

#include <atomic>

namespace ghost {
namespace implementation {
class DeviceCUDA;

class FunctionCUDA : public Function {
 public:
  CUfunction kernel;

  FunctionCUDA(const DeviceCUDA& dev, CUfunction k);

  virtual void execute(const ghost::Encoder& s, const LaunchArgs& launchArgs,
                       const std::vector<Attribute>& args) override;

  /// @brief Build the @c CUDA_KERNEL_NODE_PARAMS for @p launchArgs / @p args
  /// (kernel func + grid/block dims + shared mem + the kernel-param pointer
  /// array), reusing the same arg binding as @ref execute. @p paramStorage
  /// receives the @c void* array @c out.kernelParams points at — keep it alive
  /// across the @c cuGraphExecKernelNodeSetParams call. Used by
  /// @c ExecutableCUDA's in-place per-frame node-param patching.
  void buildKernelNodeParams(const LaunchArgs& launchArgs,
                             const std::vector<Attribute>& args,
                             std::vector<void*>& paramStorage,
                             CUDA_KERNEL_NODE_PARAMS& out);

  virtual Attribute getAttribute(FunctionAttributeId what) const override;

  virtual void setAttribute(FunctionAttributeId what,
                            const Attribute& value) override;

  virtual uint32_t preferredSubgroupSize() const override;

 private:
  /// @brief Append the kernel-param pointers for @p args to @p params and
  /// accumulate dynamic shared memory into @p localMem (shared by @ref execute
  /// and @ref buildKernelNodeParams).
  void collectParams(const std::vector<Attribute>& args,
                     std::vector<void*>& params, size_t& localMem);

  /// @brief Resolve the block (threads per block) and grid (blocks) sizes
  /// for a launch. An explicit @c local_size is used as given. Without one
  /// the block defaults to about 256 threads (256 / 16x16 / 8x8x4 for 1/2/3
  /// dimensions, no larger than the global size or the kernel's limit) and
  /// the grid is rounded up to cover the global size.
  void launchDims(const LaunchArgs& launchArgs, size_t grid[3],
                  size_t block[3]) const;

  /// @brief The owning device. Throws if it has been destroyed.
  const DeviceCUDA& dev() const;

  // Only dereferenced through dev(), which checks _devAlive first.
  const DeviceCUDA& _dev;
  std::weak_ptr<void> _devAlive;
  // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, queried on first use (0 = not
  // yet).
  mutable std::atomic<size_t> _maxThreadsPerBlock{0};
  // High-water mark of the dynamic shared-memory size (bytes) we've already
  // opted this CUfunction into via cuFuncSetAttribute. Lets execute() skip
  // redundant driver calls once a large-enough budget has been granted.
  std::atomic<size_t> _maxDynamicSharedBytes{0};
};

class LibraryCUDA : public Library {
 public:
  cu::ptr<CUmodule> program;

  LibraryCUDA(const DeviceCUDA& dev, bool retainBinary = false);
  /// @brief Unloads the module. If the device has already been destroyed the
  /// module went with its context, so the handle is dropped without a driver
  /// call (which would fail and leave an error for an unrelated caller).
  ~LibraryCUDA() override;

  void loadFromText(const std::string& text, const CompilerOptions& options);
  void loadFromData(const void* data, size_t len,
                    const CompilerOptions& options);
  void loadFromBinary(void* binary);
  virtual ghost::Function lookupFunction(
      const std::string& name) const override;
  virtual void setGlobals(
      const std::vector<std::pair<std::string, Attribute>>& globals) override;
  virtual std::vector<uint8_t> getBinary() const override;

 private:
  std::vector<uint8_t> _binaryData;
  void loadFromCache(const void* data, size_t length,
                     const CompilerOptions& options);
  void saveToCache(void* binary, size_t binarySize, const void* data,
                   size_t length, const CompilerOptions& options) const;

  /// @brief The owning device. Throws if it has been destroyed.
  const DeviceCUDA& dev() const;

  // Only dereferenced through dev(), which checks _devAlive first.
  const DeviceCUDA& _dev;
  std::weak_ptr<void> _devAlive;
  // Whether the device owned its context (false for a shared context, which
  // can outlive the Ghost device).
  bool _devOwnsContext;
};
}  // namespace implementation
}  // namespace ghost

#endif
