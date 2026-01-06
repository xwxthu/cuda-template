import argparse
import torch
import sys
import os
import importlib.util
import glob
import random
import time

# Add current directory to sys.path to allow importing utils
sys.path.append(os.path.dirname(__file__))
from utils import parse_shapes, calculate_stats, write_csv, get_gpu_name

def load_specs(op_name=None):
    specs = {}
    # Assuming run from repo root
    ops_dir = os.path.join(os.getcwd(), "ops")
    search_pattern = os.path.join(ops_dir, "*", "spec.py")
    
    for spec_file in glob.glob(search_pattern):
        module_name = "spec_" + os.path.basename(os.path.dirname(spec_file))
        spec = importlib.util.spec_from_file_location(module_name, spec_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Find the spec class/object
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if hasattr(attr, 'name') and hasattr(attr, 'call') and hasattr(attr, 'make_inputs'):
                if op_name and attr.name != op_name:
                    continue
                specs[attr.name] = attr
                break
    return specs

def benchmark_kernel(op_func, inputs, warmup, iters, inner_iters=1):
    # Warmup
    for _ in range(warmup):
        op_func(*inputs)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    times = []
    for _ in range(iters):
        start_event.record()
        for _ in range(inner_iters):
            op_func(*inputs)
        end_event.record()
        end_event.synchronize()
        times.append(start_event.elapsed_time(end_event) / inner_iters)
    
    return times

def main():
    parser = argparse.ArgumentParser(description="Universal Benchmark Runner for Ops")
    parser.add_argument("--op", type=str, help="Name of the operator to bench")
    parser.add_argument("--all", action="store_true", help="Bench all operators")
    parser.add_argument("--shapes", type=str, help="Override default shapes (semicolon separated)")
    parser.add_argument("--dtype", type=str, default=None, help="Data type (float32, etc.) or 'all'. Defaults to all from spec if unspecifed.")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=200, help="Benchmark iterations")
    parser.add_argument("--inner", type=int, default=1, help="Inner iterations per measurement")
    parser.add_argument("--compare", action="store_true", help="Compare with reference")
    parser.add_argument("--check", action="store_true", help="Perform correctness check")
    parser.add_argument("--csv", type=str, help="Output CSV path")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    
    args = parser.parse_args()

    if not args.op and not args.all:
        print("Error: Please specify --op NAME or --all")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("Error: CUDA is not available.")
        sys.exit(1)

    # Parse dtype
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float64": torch.float64,
        "fp64": torch.float64,
        "double": torch.float64,
        "int32": torch.int32,
        "int64": torch.int64,
        "long": torch.int64
    }

    specs = load_specs(args.op if not args.all else None)
    if not specs:
        print(f"No specs found. (op={args.op})")
        sys.exit(1)

    # Determine dtypes to benchmark
    target_dtypes = []
    if args.dtype is None or args.dtype == "all":
        # If user says "all" or nothing, we rely on spec.dtypes for each op, so we can't fix a single dtype here.
        # We will handle this inside the loop.
        pass
    else:
        dtype_str = args.dtype.lower()
        if dtype_str not in dtype_map:
            print(f"Error: Unsupported dtype '{args.dtype}'. Supported: {list(dtype_map.keys())} or 'all'")
            sys.exit(1)
        target_dtypes = [dtype_map[dtype_str]]

    gpu_name = get_gpu_name()
    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda
    
    print(f"Benchmarking on {gpu_name} (Torch {torch_ver}, CUDA {cuda_ver})")
    print("-" * 110)
    print(f"{'Op':<15} {'Shape':<25} {'Dtype':<10} {'Impl':<10} {'Mean(ms)':<10} {'P50':<10} {'P90':<10} {'P99':<10}")
    print("-" * 110)

    all_results = []

    for name, spec in specs.items():
        shapes = parse_shapes(args.shapes) if args.shapes else spec.shapes
        
        # Determine dtypes for this spec
        if not target_dtypes: # args.dtype == "all"
            current_dtypes = getattr(spec, 'dtypes', [torch.float32])
        else:
            current_dtypes = target_dtypes

        for dtype in current_dtypes:
            for shape in shapes:
                # Prepare inputs
                try:
                    inputs = spec.make_inputs(shape, "cuda", dtype, args.seed)
                except Exception as e:
                    print(f"Error creating inputs for {name} {shape}: {e}")
                    continue

                # Correctness Check
                if args.check:
                    try:
                        y_custom = spec.call(*inputs)
                        y_ref = spec.reference(inputs)
                        torch.testing.assert_close(y_custom, y_ref, atol=spec.atol, rtol=spec.rtol)
                    except Exception as e:
                        print(f"Correctness check failed for {name} {shape}: {e}")
                        continue

                # Bench Custom
                times = benchmark_kernel(spec.call, inputs, args.warmup, args.iters, args.inner)
                stats = calculate_stats(times)
                
                res = {
                    "op": name, "shape": str(shape), "dtype": str(dtype), "impl": "custom",
                    "mean_ms": stats["mean"], "p50_ms": stats["p50"], 
                    "p90_ms": stats["p90"], "p99_ms": stats["p99"],
                    "min_ms": stats["min"], "max_ms": stats["max"],
                    "iters": args.iters, "warmup": args.warmup, "gpu": gpu_name,
                    "torch_ver": torch_ver, "cuda_ver": cuda_ver
                }
                all_results.append(res)
                print(f"{name:<15} {str(shape):<25} {str(dtype).split('.')[-1]:<10} {'custom':<10} {stats['mean']:.4f}     {stats['p50']:.4f}     {stats['p90']:.4f}     {stats['p99']:.4f}")

                # Bench Reference
                if args.compare:
                    times_ref = benchmark_kernel(spec.reference, [inputs], args.warmup, args.iters, args.inner)
                    stats_ref = calculate_stats(times_ref)
                    res_ref = res.copy()
                    res_ref.update({
                        "impl": "ref",
                        "mean_ms": stats_ref["mean"], "p50_ms": stats_ref["p50"], 
                        "p90_ms": stats_ref["p90"], "p99_ms": stats_ref["p99"],
                        "min_ms": stats_ref["min"], "max_ms": stats_ref["max"]
                    })
                    all_results.append(res_ref)
                    print(f"{name:<15} {str(shape):<25} {str(dtype).split('.')[-1]:<10} {'ref':<10} {stats_ref['mean']:.4f}     {stats_ref['p50']:.4f}     {stats_ref['p90']:.4f}     {stats_ref['p99']:.4f}")

    if args.csv:
        write_csv(args.csv, all_results)
        print(f"\nResults written to {args.csv}")
    elif not args.csv and len(specs) == 1:
        # Default CSV path for single op
        op_name = list(specs.keys())[0]
        default_csv = f"artifacts/bench/{op_name}.csv"
        write_csv(default_csv, all_results)
        print(f"\nResults written to {default_csv}")

if __name__ == "__main__":
    main()
