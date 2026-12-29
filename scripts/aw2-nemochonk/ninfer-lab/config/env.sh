# NInfer lab environment for alienware2 (Ada sm_89). Source before configure/build/run.
export CUDA_HOME=/usr/local/cuda-13.4
export CUDA_PATH=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export CUDAHOSTCXX=/usr/bin/g++-13
# Runtime libs come from the toolkit install under CUDA_HOME (ld.so.conf registered).
export CUDACXX=/usr/local/cuda-13.4/bin/nvcc
