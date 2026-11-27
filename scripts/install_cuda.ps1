# Reproducible CUDA PyTorch installation for INDIC-MT on Windows (stores cache on E:\)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $RepoRoot ".cache"
New-Item -ItemType Directory -Force -Path "$CacheRoot\uv", "$CacheRoot\tmp" | Out-Null

$env:UV_CACHE_DIR = "$CacheRoot\uv"
$env:TMP = "$CacheRoot\tmp"
$env:TEMP = "$CacheRoot\tmp"

uv venv "$RepoRoot\.venv-cuda" --python 3.12 --system-site-packages
uv pip install --python "$RepoRoot\.venv-cuda\Scripts\python.exe" "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
uv pip install --python "$RepoRoot\.venv-cuda\Scripts\python.exe" sacrebleu "datasets<4.1" "numpy<2" "pandas<2.3" "pyarrow<20"
uv pip install --python "$RepoRoot\.venv-cuda\Scripts\python.exe" -e "$RepoRoot" --no-deps

& "$RepoRoot\.venv-cuda\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available(); print('CUDA ready:', torch.__version__, torch.cuda.get_device_name(0))"
