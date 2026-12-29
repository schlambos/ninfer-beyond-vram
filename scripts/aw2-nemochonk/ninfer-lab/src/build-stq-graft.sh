#!/bin/bash
source ~/ninfer-lab/config/env.sh
cd ~/ninfer-lab/src/ninfer-stq-graft
cmake -S . -B ~/ninfer-lab/build/ninfer-stq-graft-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release   -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13   -DCUDAToolkit_ROOT=/usr/local/cuda-13.4 -DCMAKE_CUDA_ARCHITECTURES=89 -DNINFER_CUDA_PTX=OFF   -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF   -DNINFER_MEDIA_SOURCES_DIR=/home/matt/ninfer-lab/src/ninfer-all/third_party/media-sources
echo CONFIGURE_EXIT=$?
cmake --build ~/ninfer-lab/build/ninfer-stq-graft-sm89 --parallel 24 --target ninfer-serve ninfer ninfer-perplexity
echo BUILD_EXIT=$?
