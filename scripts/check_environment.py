import sys
import importlib.util

print("Python:", sys.version)
print("Executable:", sys.executable)
for package in ("numpy", "pandas", "sklearn", "fastapi", "pytest"):
    module = "sklearn" if package == "sklearn" else package
    print(f"{package}:",
          "installed" if importlib.util.find_spec(module) else "NOT INSTALLED")
