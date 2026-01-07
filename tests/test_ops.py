import pytest
import torch
import os
import sys
import importlib.util
import glob

def test_correctness(spec):
    if spec.require_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    dtypes = getattr(spec, 'dtypes', [torch.float32])
    
    for dtype in dtypes:
        for shape in spec.shapes:
            try:
                inputs = spec.make_inputs(shape, "cuda" if spec.require_cuda else "cpu", dtype)
                y_custom = spec.call(*inputs)
                y_ref = spec.reference(inputs)
                torch.testing.assert_close(y_custom, y_ref, atol=spec.atol, rtol=spec.rtol)
            except Exception as e:
                pytest.fail(f"Failed for op={spec.name}, shape={shape}, dtype={dtype}: {e}")

def test_semantics(spec):
    if spec.require_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    shape = spec.shapes[0]
    inputs = spec.make_inputs(shape, "cuda" if spec.require_cuda else "cpu", torch.float32)
    y = spec.call(*inputs)
    
    # Check tensor properties
    x = inputs[0] # Assuming first input is the main tensor
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.device == x.device
    assert y.data_ptr() != x.data_ptr()

def test_contiguous_constraint(spec):
    if not getattr(spec, 'require_contiguous', False):
        pytest.skip("Contiguous constraint not required")
    if spec.require_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    shape = spec.shapes[0]
    # Create non-contiguous input (transpose)
    # Assuming make_inputs returns (x, ...) and x is a tensor
    inputs = spec.make_inputs(shape, "cuda", torch.float32)
    x = inputs[0]
    
    # Make a non-contiguous version if possible (needs >1 dim)
    if x.ndim > 1:
        # Create a non-contiguous tensor that keeps the same shape
        # e.g. for (M, H), we transpose a (H, M) tensor
        x_nc = x.detach().clone().transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not x_nc.is_contiguous()
        assert x_nc.shape == x.shape
        new_inputs = (x_nc,) + inputs[1:]
        
        with pytest.raises(RuntimeError, match="contiguous"):
            spec.call(*new_inputs)

def test_unsupported_dtypes(spec):
    if spec.require_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    unsupported = [d for d in [torch.float16, torch.float64, torch.int32] if d not in spec.dtypes]
    
    for dtype in unsupported:
        try:
            inputs = spec.make_inputs(spec.shapes[0], "cuda", dtype)
        except:
            continue # Skip if input creation fails
            
        with pytest.raises(RuntimeError):
            spec.call(*inputs)

def test_cpu_input(spec):
    if not getattr(spec, 'require_cuda', False):
        pytest.skip("CUDA not required")
        
    inputs = spec.make_inputs(spec.shapes[0], "cpu", torch.float32)
    with pytest.raises(RuntimeError, match="CUDA"):
        spec.call(*inputs)
