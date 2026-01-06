# Cuda Template

标准化的 PyTorch CUDA 扩展工程模板。

本项目采用“Spec 驱动”的设计模式：每个算子只需提供一个 `spec.py` 描述文件，即可自动接入通用的测试、Benchmark 和 Profiling 流程。

## 快速开始

### 1. 编译安装
推荐使用 pip 的 "editable" 模式安装，这样可以在修改代码后无需重复安装（C++ 修改仍需重新运行此命令编译）。

```bash
pip install --no-build-isolation -e .
```

### 2. 运行测试
自动发现所有算子，并遍历 `spec.py` 中定义的所有 `shapes` 和 `dtypes` 进行正确性（Correctness）测试。

**运行所有测试：**
```bash
./scripts/test.sh
```

**运行指定算子：**
使用 `--op` 参数指定算子名称。
```bash
./scripts/test.sh --op affine_naive
```

### 3. 性能测试 (Benchmark)
支持单算子/全算子测试，支持与 PyTorch Reference 对比，支持 CSV 导出。

**运行单个算子：**
```bash
# 运行 affine_naive，指定 Shape，并与 PyTorch 基准对比
./scripts/bench.sh --op affine_naive --compare --shapes "16777216;67108864"
```

**运行所有算子：**
```bash
# 结果保存到 artifacts/bench/all.csv
./scripts/bench.sh --all --csv artifacts/bench/all.csv
```

**参数说明：**
- `--op NAME`: 指定算子名称（spec.py 中的 name）。
- `--all`: 运行所有算子。
- `--compare`: 同时运行 spec 中定义的 reference 实现进行对比。
- `--shapes`: 覆盖默认测试形状（分号分隔）。
- `--dtype TYPE`: 指定数据类型（`float32`, `float16`, `bfloat16` 等，默认 `float32`）。
- `--check`: 在测速前先做一次正确性检查。

### 4. 性能分析 (Profiling)
集成了 NVIDIA Nsight Systems (nsys) 和 Nsight Compute (ncu)。

**Timeline 分析 (nsys)：**
查看 CPU/GPU 交互、Kernel 耗时、NVTX 标注。
```bash
./scripts/profile_nsys.sh --op affine_naive --shape "67108864" --dtype float16
# 输出：artifacts/profiles/affine_naive_nsys.qdrep
```

**Kernel 详细指标 (ncu)：**
查看指令级性能、吞吐量、寄存器使用等。
```bash
./scripts/profile_ncu.sh --op affine_naive --shape "1048576" --dtype bfloat16
# 输出：artifacts/profiles/affine_naive_ncu.ncu-rep
```

**参数说明：**
- `--op NAME`: 指定算子名称。
- `--shape SHAPE`: 指定输入形状（逗号分隔，如 `1024,1024`）。
- `--dtype TYPE`: 指定数据类型（`float32`, `float16`, `bfloat16` 等，默认 `float32`）。

**注意：** 在多人共享服务器上使用 `ncu` 时，可能会在 `/tmp` 留下锁文件。如果遇到权限错误，请检查 `/tmp/nvidia-ncu-lock`。

### 5. 清理环境
删除编译产物、临时文件和测试报告。
```bash
./scripts/clean.sh
```

## 如何添加新算子

1.  **创建目录**：在 `ops/` 下新建算子目录，例如 `ops/my_new_op/`。
2.  **实现代码**：编写 `.cpp` 和 `.cu` 文件。
3.  **编写 Spec**：创建 `ops/my_new_op/spec.py`，定义 `MyOpSpec` 类（参考 `affine_naive/spec.py`）。
    *   `name`: 算子名称。
    *   `call(x, ...)`: 调用算子的静态方法。
    *   `reference(inputs)`: PyTorch 参考实现。
    *   `make_inputs(...)`: 输入数据生成函数。
4.  **注册编译**：修改根目录的 `setup.py`，在 `ext_modules` 列表中添加新的 `CUDAExtension`。
5.  **重新编译**

