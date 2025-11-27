
# 运行
1. python docs/how_to/tutorials/tvm_ops/main.py
2. ncu --set full --section "SpeedOfLight_RooflineChart" -o my_profile python docs/how_to/tutorials/tvm_ops/main.py

# 编译步骤
https://llm.mlc.ai/docs/install/tvm.html

1. 构建虚拟环境
# make sure to start with a fresh environment
conda env remove -n tvm-build-venv
# create the conda environment with build dependency
conda create -n tvm-build-venv -c conda-forge \
    "llvmdev>=15" \
    "cmake>=3.24" \
    git \
    python=3.13
# enter the build environment
conda activate tvm-build-venv
###############################
# 如在已有环境上安装，可以单独补装 sudo apt update && sudo apt install llvm-15-dev libmlir-15-dev

2. 递归拉取代码：git clone --recursive https://github.com/cjmcv/tvm.git

3. cd tvm && rm -rf build && mkdir build && cd build && cp ../cmake/config.cmake .

4. 给config.cmake添加编译选项：
# controls default compilation flags
echo "set(CMAKE_BUILD_TYPE RelWithDebInfo)" >> config.cmake
# LLVM is a must dependency
echo "set(USE_LLVM \"llvm-config --ignore-libllvm --link-static\")" >> config.cmake
echo "set(HIDE_PRIVATE_SYMBOLS ON)" >> config.cmake
# GPU SDKs, turn on if needed
echo "set(USE_CUDA   ON)" >> config.cmake
echo "set(USE_ROCM   OFF)" >> config.cmake
echo "set(USE_METAL  OFF)" >> config.cmake
echo "set(USE_VULKAN OFF)" >> config.cmake
echo "set(USE_OPENCL OFF)" >> config.cmake
# Below are options for CUDA, turn on if needed
# CUDA_ARCH is the cuda compute capability of your GPU.
# Examples: 89 for 4090, 90a for H100/H200, 100a for B200.
# Reference: https://developer.nvidia.com/cuda-gpus
echo "set(CMAKE_CUDA_ARCHITECTURES 89)" >> config.cmake
echo "set(USE_CUBLAS ON)" >> config.cmake
echo "set(USE_CUTLASS OFF)" >> config.cmake
echo "set(USE_THRUST ON)" >> config.cmake
echo "set(USE_NVTX ON)" >> config.cmake

6. 编译：cmake .. && make -j $(nproc) && cd ..

8. cd 3rdparty/tvm-ffi
   pip3 install .

9. cd tvm/python
    pip3 install -e .

10. 验证：python -c "import tvm; print(tvm.__file__)"

问题：
1）出现 OSError: /home/cjmcv/anaconda3/envs/venv/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by /home/cjmcv/project/tvm/build/libtvm.so)
     -- 升级conda环境下的gcc: conda install -c conda-forge libstdcxx-ng=12
2)  找不到nvcc， link.stub
    -- 确认在ls /usr/local/cuda-12.8/bin/nvcc，并删掉残留 rm -f /usr/bin/nvcc /usr/bin/crt*
    -- 添加路径后即可找到 
       export PATH=/usr/local/cuda-12.8/bin:$PATH
       export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
3) 找不到cicc 需要给toolkit里的nvvm/bin下找到，并添加路径。
4） CMake Error at cmake/utils/FindLLVM.cmake:89 (message):
  Fatal error executing: llvm-config;--ignore-libllvm;--link-static
  --libfiles
Call Stack (most recent call first):
  cmake/modules/LLVM.cmake:31 (find_llvm)
  CMakeLists.txt:466 (include)\
  --- sudo apt-get install llvm-15-dev libllvm15
      sudo ln -s /usr/bin/llvm-config-15 /usr/local/bin/llvm-config