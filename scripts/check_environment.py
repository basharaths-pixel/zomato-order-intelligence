import sys, importlib.util
print("Python:",sys.version)
print("Executable:",sys.executable)
for module in ("numpy","pandas","sklearn","fastapi","httpx","torch","sentence_transformers"):
    print(module, "installed" if importlib.util.find_spec(module) else "NOT INSTALLED")
