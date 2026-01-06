"""setup.py
用 PyTorch 的 CUDA Extension 机制，把 C++/CUDA 代码编译成一个 Python 可 import 的扩展模块。

你最终会得到一个类似：
  affine_ext.cpython-310-x86_64-linux-gnu.so
的文件（文件名随 Python 版本/平台而变化）。

编译命令：
  python setup.py build_ext --inplace
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    # Python 包/扩展的名字
    name="cuda_template",
    ext_modules=[
        # 算子 1: affine_naive
        # 编译后生成: affine_naive.cpython-xxx.so
        # 使用方法: import affine_naive
        CUDAExtension(
            name="affine_naive",
            # 源文件列表：C++ 绑定 + CUDA 实现
            sources=[
                "ops/affine_naive/affine.cpp",
                "ops/affine_naive/affine_cuda.cu",
            ],
            # 如需额外编译参数，可在这里加 extra_compile_args
            # extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
        # 算子 2: (示例) 假设你添加了一个 vector_add 算子
        # 编译后生成: vector_add.cpython-xxx.so
        # 使用方法: import vector_add
        # CUDAExtension(
        #     name="vector_add",
        #     sources=[
        #         "ops/vector_add/add.cpp",
        #         "ops/vector_add/add.cu",
        #     ],
        # ),
    ],
    # 告诉 setuptools 用 PyTorch 提供的 build_ext（会自动处理 include/lib 路径、nvcc 等）
    cmdclass={"build_ext": BuildExtension},
)
