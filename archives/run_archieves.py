import os
import subprocess
import sys
from pathlib import Path

os.chdir(os.path.dirname(os.path.abspath(__file__))) 
project_root = Path(__file__).resolve().parent.parent

"""
This scripts run all the solution files in the archieves folder
"""

example_folders=["./Cantilever_example"]

env = os.environ.copy()
old = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = str(project_root) + (os.pathsep + old if old else "") 

succeed = 0
failed = 0
for folder in example_folders:
    root = Path(folder)
    files = (root.rglob("sol_*.py"))

    for f in files:
        print(f"==> Running {f}")
        r = subprocess.run([sys.executable, str(f)], env=env)
        if r.returncode != 0:
            failed += 1
        else:
            succeed += 1

print("test finished:", "succeed : ", succeed, "failed:", failed)
sys.exit(1 if failed else 0)
