import os
import shutil
import sys

def check_tool(tool_name):
    path = shutil.which(tool_name)
    if not path:
        print(f"Error: Tool '{tool_name}' not found in PATH.")
        sys.exit(1)
    return path

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
