"""Deployment readiness audit: file sizes, paths, imports."""
import os, sys, re
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))

# 1. File sizes
large = []
for dirpath, _, files in os.walk(root):
    if any(x in dirpath for x in ['.git', '__pycache__', '.pytest_cache']):
        continue
    for f in files:
        full = os.path.join(dirpath, f)
        size = os.path.getsize(full)
        rel = os.path.relpath(full, root)
        if size > 50 * 1024:
            large.append((rel, round(size/1024, 1)))

large.sort(key=lambda x: -x[1])
print('Files > 50 KB:')
for name, kb in large:
    flag = '  ** LARGE **' if kb > 20000 else ''
    print(f'  {kb:8.1f} KB  {name}{flag}')

# 2. Absolute path check
print('\nChecking Python files for hardcoded absolute paths...')
found_abs = False
for dirpath, _, files in os.walk(root):
    if any(x in dirpath for x in ['.git', '__pycache__', '.pytest_cache']):
        continue
    for f in files:
        if f.endswith('.py'):
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, root)
            try:
                code = open(full, encoding='utf-8').read()
                # Look for hardcoded Windows paths in string literals
                hits = re.findall(r'["\']([A-Z]:\\\\[^"\'\\n]{5,})["\']', code)
                if hits:
                    print(f'  WARNING {rel}: {hits}')
                    found_abs = True
            except Exception as e:
                print(f'  ERROR reading {rel}: {e}')
if not found_abs:
    print('  None found - all paths are relative or use Path(__file__)')

# 3. Import check
print('\nPython version:', sys.version)
print('\nChecking critical imports...')
for mod in ['streamlit', 'pandas', 'numpy', 'sklearn', 'joblib', 'plotly',
            'shap', 'fastapi', 'uvicorn', 'pydantic', 'requests']:
    try:
        m = __import__(mod)
        ver = getattr(m, '__version__', 'unknown')
        print(f'  OK  {mod}=={ver}')
    except ImportError as e:
        print(f'  FAIL {mod}: {e}')

# 4. Verify relative paths in preprocessing module
print('\nVerifying REPO_ROOT resolution in ml.preprocessing...')
from ml.preprocessing import REPO_ROOT, DEFAULT_DATA_PATH
print(f'  REPO_ROOT = {REPO_ROOT}')
print(f'  DEFAULT_DATA_PATH exists: {DEFAULT_DATA_PATH.exists()}')
print(f'  champion_pipeline.joblib exists: {(REPO_ROOT / "ml" / "model" / "champion_pipeline.joblib").exists()}')
print(f'  metadata.json exists: {(REPO_ROOT / "ml" / "model" / "metadata.json").exists()}')
print(f'  shap_background.csv exists: {(REPO_ROOT / "ml" / "model" / "shap_background.csv").exists()}')
print(f'  model.pkl exists: {(REPO_ROOT / "model.pkl").exists()}')
print('\nAudit COMPLETE.')
