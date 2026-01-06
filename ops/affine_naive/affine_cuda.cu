/*
affine_cuda.cu
==============
这个文件包含两部分：
1) CUDA kernel：在 GPU 上运行的 __global__ 函数（每个线程处理一个元素）
2) C++ “launcher” 函数：负责分配输出、计算 grid/block，并 launch kernel

注意：
- 这里的实现是“最小可运行版本”，目标是跑通链路，不追求极致性能
- kernel launch 是异步的；若要严谨计时，需要在 Python 侧或 C++ 侧 synchronize
*/

#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

// 1) CUDA kernel：y[idx] = a * x[idx] + b
template <typename scalar_t>
__global__ void affine_cuda_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    scalar_t a,
    scalar_t b,
    int64_t size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if constexpr (std::is_same_v<scalar_t, at::Half>) {
            // FP16 分支
            y[idx] = a * x[idx] + b;
        } else {
            // FP32 / FP64 分支
            y[idx] = a * x[idx] + b;
        }
    }
}

// 2) C++ 接口：被 affine.cpp 调用
torch::Tensor affine_cuda_forward(torch::Tensor x, float a, float b) {
    // 元素总数（支持任意 shape 的 contiguous tensor，这里按一维 flatten 处理）
    int64_t size = x.numel();

    // 分配输出张量（和 x 同 shape、同 dtype、同 device）
    auto y = torch::empty_like(x);

    // 简单的 1D launch 配置：
    // - threads：每个 block 的线程数
    // - blocks：总 block 数（向上取整覆盖全部元素）
    const int threads = 256;
    const int blocks = (int)((size + threads - 1) / threads);

    // 使用 AT_DISPATCH_FLOATING_TYPES_AND_HALF 宏进行分发
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "affine_cuda_forward", ([&] {
        affine_cuda_kernel<scalar_t><<<blocks, threads>>>(
            x.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),
            static_cast<scalar_t>(a),
            static_cast<scalar_t>(b),
            size
        );
    }));

    // 注意：这里没有做 cudaGetLastError / cudaDeviceSynchronize
    // - 正式工程里通常会加错误检查
    // - 计时通常在 Python 侧 synchronize 后再测

    // 直接返回 y，不等待 kernel 完成，通过 Python 侧的同步机制高效保证正确性
    // pytorch CUDA stream：pytorch 侧对 y 的使用也会被安排在同一个 stream 上
    // 自然依赖 kernel 完成

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}
