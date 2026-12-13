set -eu
export PATH="/opt/conda/bin:$PATH"
mkdir -p artifacts
exec >artifacts/summary.txt 2>&1
if [ -n "${CUDA_BENCH_HOME:-}" ]; then
    C="$CUDA_BENCH_HOME"
elif [ -x /usr/local/cuda-12.1/bin/ptxas ]; then
    C=/usr/local/cuda-12.1
else
    C=/usr/local/cuda
fi
ARCH=${CUDA_ARCH:-$(cat arch.txt 2>/dev/null || echo sm_86)}
for f in *.ptx; do
    "$C/bin/ptxas" -arch="$ARCH" -v "$f" -o "${f%.ptx}.cubin"
done
CXX=/usr/bin/g++
[ -x "$CXX" ] || CXX=g++
"$CXX" -O2 -shared -fPIC -o libmimir_runner.so mimir_runner.cpp -I"$C/include" -L/lib/x86_64-linux-gnu -L/usr/lib/x86_64-linux-gnu -L/usr/local/cuda/lib64/stubs -l:libcuda.so.1
if python3 -c "import torch" 2>/dev/null; then
    PY=python3
elif [ -x /opt/conda/bin/python ]; then
    PY=/opt/conda/bin/python
else
    PY=/usr/bin/python3
fi
"$PY" -u bench.py
