import torch
import math
import csv
import os

def get_gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "N/A"

def parse_shapes(shapes_str):
    shapes = []
    for s in shapes_str.split(';'):
        if not s.strip(): continue
        try:
            dims = tuple(map(int, s.split(',')))
            shapes.append(dims)
        except ValueError:
            print(f"Warning: Invalid shape string '{s}', skipping.")
    return shapes

def calculate_stats(times_ms):
    if not times_ms:
        return {}
    times_ms.sort()
    n = len(times_ms)
    mean = sum(times_ms) / n
    min_v = times_ms[0]
    max_v = times_ms[-1]
    
    def get_p(p):
        idx = int(math.ceil(p / 100.0 * n)) - 1
        return times_ms[max(0, min(idx, n-1))]

    return {
        "mean": mean,
        "p50": get_p(50),
        "p90": get_p(90),
        "p99": get_p(99),
        "min": min_v,
        "max": max_v
    }

def write_csv(filepath, results):
    if not results:
        return
    
    fieldnames = list(results[0].keys())
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
