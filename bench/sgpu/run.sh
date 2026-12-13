set -eu
mkdir -p artifacts
exec >artifacts/summary.txt 2>&1
C=${CUDA_BENCH_HOME:-/usr/local/cuda-12.1}
while read -r file; do
  f=${file%.ptx}
  "$C/bin/ptxas" -arch=sm_86 -v "$f.ptx" -o "$f.cubin" 2>artifacts/"$f".log
  "$C/bin/cuobjdump" -sass "$f.cubin" >artifacts/"$f".sass
done <kernels.txt
env -i PATH=/usr/bin:/bin HOME="$HOME" g++ -O2 -std=c++17 bench.cpp -I"$C/include" -L"$C/lib64" -L"$C/lib64/stubs" -Wl,-rpath,"$C/lib64" -lcublas -lcudart -lcuda -o bench
./bench
