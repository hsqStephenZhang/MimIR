set -eu
mkdir -p artifacts
exec >artifacts/summary.txt 2>&1
C=${CUDA_BENCH_HOME:-/usr/local/cuda-12.1}
for f in *.ptx; do
    "$C/bin/ptxas" -arch=sm_86 -v "$f" -o "${f%.ptx}.cubin"
done
/usr/bin/g++ -O2 -shared -fPIC -o libmimir_runner.so mimir_runner.cpp -I"$C/include" -L/lib/x86_64-linux-gnu -l:libcuda.so.1
/usr/bin/python3 -u bench.py
