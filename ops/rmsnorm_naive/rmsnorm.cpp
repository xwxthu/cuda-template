#include <torch/extension.h>

torch::Tensor rmsnorm_cuda_forward(torch::Tensor x, torch::Tensor w, float epsilon);

torch::Tensor rmsnorm_forward(torch::Tensor x, torch::Tensor w, float epsilon) {
    return rmsnorm_cuda_forward(x, w, epsilon);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // 导出一个函数 forward 给 Python：Python 里就能调用 affine_ext.forward(...)
    m.def("forward", &rmsnorm_forward, "RMSNorm forward (CUDA): y = (x / rms) * w");
}
}