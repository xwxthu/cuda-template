import pytest
import os
import sys
import glob
import importlib.util

def load_specs():
    specs = []
    ops_dir = os.path.join(os.getcwd(), "ops")
    search_pattern = os.path.join(ops_dir, "*", "spec.py")
    
    for spec_file in glob.glob(search_pattern):
        module_name = "spec_" + os.path.basename(os.path.dirname(spec_file))
        spec = importlib.util.spec_from_file_location(module_name, spec_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if hasattr(attr, 'name') and hasattr(attr, 'call'):
                specs.append(attr)
                break
    return specs

def pytest_addoption(parser):
    parser.addoption("--op", action="store", default=None, help="Run tests only for specific operator")

def pytest_generate_tests(metafunc):
    if "spec" in metafunc.fixturenames:
        op_name = metafunc.config.getoption("op")
        specs = load_specs()
        if op_name:
            specs = [s for s in specs if s.name == op_name]
            if not specs:
                pytest.exit(f"No spec found for op: {op_name}")
        metafunc.parametrize("spec", specs, ids=lambda s: s.name)
