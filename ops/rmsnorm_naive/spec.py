import torch

try:
    import rmsnorm_naive
except ImportError:
    rmsnorm_naive = None

class RmsnormNaiveSpec:
    name = "rmsnorm_naive"
    
    # 默认测试/Benchmark 形状 (M, H)
    shapes = [
        (128, 512),
        (1024, 768),
        (2048, 1024),
        (4096, 4096)
    ]
    
    # 支持的数据类型
    dtypes = [torch.float32, torch.float16, torch.float64]
    
    # 约束条件
    require_cuda = True
    require_contiguous = True
    
    # 验证容差
    atol = 5e-3
    rtol = 5e-3

    @staticmethod
    def call(x, w, eps):
        if rmsnorm_naive is None:
            raise ImportError("rmsnorm_naive module not found. Please compile it first.")
        return rmsnorm_naive.forward(x, w, eps)

    @staticmethod
    def reference(inputs):
        x, w, eps = inputs
        # 计算每行的 RMS: sqrt(mean(x^2) + eps)
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + eps)
        return (x / rms) * w # 广播

    @staticmethod
    def make_inputs(shape, device, dtype, seed=123):
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed(seed)
            
        # shape 必须是 (M, H)
        if len(shape) == 1:
            M, H = 1, shape[0]
        else:
            M, H = shape[0], shape[1]

        x = torch.randn((M, H), device=device, dtype=dtype)
        w = torch.randn((H,), device=device, dtype=dtype)
        eps = 1e-5
        return (x, w, eps)
