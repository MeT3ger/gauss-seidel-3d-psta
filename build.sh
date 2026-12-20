#!/usr/bin/env bash
# Apple Silicon: brew install libomp && bash build.sh
# export OMP_PROC_BIND=false OMP_DYNAMIC=false
# ./bench sequential 1
# ./bench optimized 10 --check
# ./bench pluto 10 --check
# Tile: 16 x 8 x 8 x 32. Optimized uses row-packed weights and H=T+I+J.
# Pluto generation: rename sequential to pluto in input.c, then run
# printf '16\n8\n8\n32\n' > tile.sizes
# polycc input.c --tile --parallel --noprevector -o pluto.c
# Omit --check to skip the additional sequential solve.
set -euo pipefail
cd "$(dirname "$0")"
omp=$(brew --prefix libomp)
clang -O3 -std=c11 -ffp-contract=off -fno-fast-math \
    -Xpreprocessor -fopenmp -I"$omp/include" -Wno-unknown-pragmas \
    main.c sequential.c optimized.c pluto.c \
    -L"$omp/lib" -Wl,-rpath,"$omp/lib" -lomp -lm -o bench
