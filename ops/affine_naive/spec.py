import torch

try:
    import affine_naive
except ImportError:
    affine_naive = None

class AffineNaiveSpec:
    name = "affine_naive"
    
    # 默认测试/Benchmark 形状
    shapes = [
        (1048576,),           # 1M
        (16777216,),          # 16M
        (67108864,),          # 64M
        (4096, 4096),         # 2D
        (256, 256, 256),      # 3D
        (32, 64, 128, 128)    # 4D
    ]
    
    # 支持的数据类型
    dtypes = [torch.float32, torch.float16, torch.float64]
    
    # 约束条件
    require_cuda = True
    require_contiguous = True
    
    # 验证容差
    atol = 1e-5
    rtol = 1e-5

    @staticmethod
    def call(x, a, b):
        if affine_naive is None:
            raise ImportError("affine_naive module not found. Please compile it first.")
        return affine_naive.forward(x, a, b)

    @staticmethod
    def reference(inputs):
        x, a, b = inputs
        return a * x + b

    @staticmethod
    def make_inputs(shape, device, dtype, seed=123):
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed(seed)
            
        x = torch.randn(shape, device=device, dtype=dtype)
        a = 2.5
        b = -1.0
        return (x, a, b)
