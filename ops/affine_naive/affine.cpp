/*
affine.cpp
==========
这个文件负责“Python <-> C++”的桥接（binding）：
- 用 pybind11 把 C++ 函数导出为 Python 模块里的 forward()
- 做最基本的输入检查（是否 CUDA、dtype 是否 float32、是否 contiguous）
- 真正的 CUDA kernel 在 affine_cuda.cu 里，这里只负责转发调用

调用链（从上到下）：
Python:  affine_ext.forward(x, a, b)
  -> C++: affine_forward(x, a, b)          [本文件]
  -> C++: affine_cuda_forward(x, a, b)     [affine_cuda.cu]
  -> CUDA kernel: affine_cuda_kernel<<<>>> [affine_cuda.cu]
*/

#include <torch/extension.h>

// 声明：这个函数的定义在 affine_cuda.cu 中（C++ 可见）
torch::Tensor affine_cuda_forward(torch::Tensor x, float a, float b);

// Python 调用的入口函数：在这里做输入校验，再转发到 CUDA 实现
torch::Tensor affine_forward(torch::Tensor x, float a, float b) {
    // 1) 必须是 CUDA tensor（否则我们的 kernel 无法运行）
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");

    // 2) 简化实现：要求内存连续（否则 data_ptr 连续性假设不成立）
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    // 4) 调用 CUDA 侧实现：分配输出并 launch kernel
    return affine_cuda_forward(x, a, b);
}

// 这个宏会生成 Python 扩展模块的入口：模块名由 TORCH_EXTENSION_NAME 决定
// setup.py 里 CUDAExtension(name="affine_ext", ...) 对应这里的模块名
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // 导出一个函数 forward 给 Python：Python 里就能调用 affine_ext.forward(...)
    m.def("forward", &affine_forward, "Affine forward (CUDA): y = a * x + b");
}
