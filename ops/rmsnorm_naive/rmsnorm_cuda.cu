#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

template <typename scalar_t>
__global__ void rmsnorm_cuda_kernel0(
    const scalar_t* __restrict__ x,
    // __restrict__ 表示指针所指向的内存区域不会与其他指针重叠（别名/alias）
    float* __restrict__ mu,
    const float epsilon,
    const int64_t hidden_size,
    const int64_t M
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        float sum = 0; // 每个线程有各自的 sum
        for (int64_t j = 0; j < hidden_size; j++) {
            sum += x[idx*hidden_size + j] * x[idx*hidden_size + j];
        }
        sum /= hidden_size;
        sum += epsilon;
        sum = sqrtf(sum);
        mu[idx] = sum;
    }
}

template <typename scalar_t>
__global__ void rmsnorm_cuda_kernel1(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const float* __restrict__ mu,   
    const scalar_t* __restrict__ w, // [hidden_size]
    const int64_t hidden_size,
    const int64_t M
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * hidden_size) {
        y[idx] = x[idx] / mu[idx / hidden_size] * w[idx % hidden_size];
    }
}

torch::Tensor rmsnorm_cuda_forward(torch::Tensor x, torch::Tensor w, float epsilon) {

    int64_t M = x.size(0);
    int64_t hidden_size = x.size(1);
    
    // assert 在 release 下会失效，因此这里用 TORCH_CHECK
    TORCH_CHECK(x.is_cuda(), "rmsnorm_cuda_forward: x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "rmsnorm_cuda_forward: w must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "rmsnorm_cuda_forward: x must be contiguous");
    TORCH_CHECK(w.is_contiguous(), "rmsnorm_cuda_forward: w must be contiguous");

    TORCH_CHECK(x.size(1) == w.size(0), "rmsnorm_cuda_forward: x.size(1) must equal w.size(0)");
    TORCH_CHECK(x.dim() == 2, "rmsnorm_cuda_forward: x must be 2-D tensor");
    TORCH_CHECK(w.dim() == 1, "rmsnorm_cuda_forward: w must be 1-D tensor");
    TORCH_CHECK(x.dtype() == w.dtype(), "rmsnorm_cuda_forward: x and w must have the same dtype");
    TORCH_CHECK(x.device() == w.device(), "rmsnorm_cuda_forward: x and w must be on the same device");
    // 需要在同一张卡上

    // 分配输出张量
    auto mu = torch::empty({M}, x.options().dtype(torch::kFloat32)); // 新建指定尺寸的 tensor，option 与 x 相同
    auto y = torch::empty_like(x);

    const int threads = 256;
    const int64_t blocks0 = (int64_t)((M + threads - 1) / threads);
    const int64_t blocks1 = (int64_t)((M*hidden_size + threads - 1) / threads);

    // 显式使用 PyTorch current stream（而不是 CUDA legacy default stream）
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // 使用 AT_DISPATCH_FLOATING_TYPES_AND_HALF 宏进行分发，省去手写 switch
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(/*运行时 dtype*/x.scalar_type(), "rmsnorm_cuda_forward", ([&] {
        rmsnorm_cuda_kernel0<scalar_t><<<blocks0, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(),
            mu.data_ptr<float>(),
            epsilon,
            hidden_size,
            M
        );
        rmsnorm_cuda_kernel1<scalar_t><<<blocks1, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),
            mu.data_ptr<float>(),
            w.data_ptr<scalar_t>(),
            hidden_size,
            M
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