import argparse
import torch
import subprocess
import sys
import os
import importlib.util
import glob

# Add current directory to sys.path
sys.path.append(os.path.dirname(__file__))
from utils import check_tool, ensure_dir

def load_spec(op_name):
    ops_dir = os.path.join(os.getcwd(), "ops")
    search_pattern = os.path.join(ops_dir, "*", "spec.py")
    
    for spec_file in glob.glob(search_pattern):
        module_name = "spec_" + os.path.basename(os.path.dirname(spec_file))
        spec = importlib.util.spec_from_file_location(module_name, spec_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if hasattr(attr, 'name') and attr.name == op_name:
                return attr
    return None

def run_worker(op_name, shape_str, dtype_str, mode, warmup, iters, seed):
    spec = load_spec(op_name)
    if not spec:
        print(f"Error: Spec for {op_name} not found.")
        sys.exit(1)

    if not torch.cuda.is_available():
        sys.exit(1)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Parse shape
    if shape_str:
        try:
            shape = tuple(map(int, shape_str.split(',')))
        except:
            print(f"Invalid shape: {shape_str}")
            sys.exit(1)
    else:
        shape = spec.shapes[0]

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
    # Normalize to lowercase
    dtype_str = dtype_str.lower()
    if dtype_str not in dtype_map:
        print(f"Error: Unsupported dtype '{dtype_str}'. Supported: {list(dtype_map.keys())}")
        sys.exit(1)
        
    dtype = dtype_map[dtype_str]

    # Prepare inputs
    inputs = spec.make_inputs(shape, "cuda", dtype, seed)
    
    # Ensure contiguous if required
    if getattr(spec, 'require_contiguous', False):
        inputs = tuple(t.contiguous() if isinstance(t, torch.Tensor) else t for t in inputs)

    print(f"==> Workload: op={op_name}, shape={shape}, dtype={dtype}, mode={mode}, warmup={warmup}, iters={iters}")

    # Warmup
    for _ in range(warmup):
        if mode == "custom":
            spec.call(*inputs)
        else:
            spec.reference(inputs)
    torch.cuda.synchronize()

    # Profile Loop
    for _ in range(iters):
        if mode == "custom":
            spec.call(*inputs)
        else:
            spec.reference(inputs)
    torch.cuda.synchronize()
    print("==> Finished.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", choices=["nsys", "ncu"])
    parser.add_argument("--op", type=str)
    parser.add_argument("--shape", type=str)
    parser.add_argument("--dtype", type=str, default="float32", help="Data type (float32, float16, bfloat16, etc.)")
    parser.add_argument("--mode", choices=["custom", "ref"], default="custom")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-prefix", type=str)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--internal-run", action="store_true", help=argparse.SUPPRESS)
    
    args = parser.parse_args()

    # Worker Mode
    if args.internal_run:
        run_worker(args.op, args.shape, args.dtype, args.mode, args.warmup, args.iters, args.seed)
        return

    # Launcher Mode
    if not args.tool or not args.op:
        print("Error: --tool and --op are required.")
        sys.exit(1)

    check_tool(args.tool)
    
    # Default output path
    if not args.output_prefix:
        args.output_prefix = f"artifacts/profiles/{args.op}"
    
    ensure_dir(os.path.dirname(args.output_prefix))

    # Construct command
    python_exe = sys.executable
    script_path = os.path.abspath(__file__)
    
    internal_cmd = [
        python_exe, script_path,
        "--internal-run",
        "--op", args.op,
        "--dtype", args.dtype,
        "--mode", args.mode,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--seed", str(args.seed)
    ]
    if args.shape:
        internal_cmd.extend(["--shape", args.shape])

    if args.tool == "nsys":
        out_file = f"{args.output_prefix}_nsys"
        cmd = ["nsys", "profile", "-t", "cuda,nvtx,osrt,cudnn,cublas", "-o", out_file, "-f", "true", "--stats=true"] + internal_cmd
    else:
        out_file = f"{args.output_prefix}_ncu"
        cmd = ["ncu", "--set", "full", "-o", out_file, "-f", "--target-processes", "all"] + internal_cmd

    print(f"Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        print(f"\nProfile saved to {out_file}.*")
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
