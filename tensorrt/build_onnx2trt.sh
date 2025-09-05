# 服务器上编译的
export CMAKE=/home/jl/cmake-3.10.2/cmake-3.10.2-Linux-x86_64/bin

CUDA_DIR="/usr/local/cuda-12.0/targets/x86_64-linux/"
TENSORRT_DIR="/media/Work/jl/Package/TensorRT-10.7.0.23/"
PROGRAM_NAME=onnx2trt.cpp


# build
if [ -d "$(pwd)/build" ]; then
  rm -rf build
fi
mkdir build
#make clean
cd build
cmake -DCUDA_DIR=${CUDA_DIR} -DTENSORRT_DIR=${TENSORRT_DIR} -DPROGRAM_NAME=${PROGRAM_NAME} ../cmakelists/onnx2trt/
make -j4
make install
cd ..

echo "make successful!"
