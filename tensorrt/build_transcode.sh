# 服务器上编译的
export CMAKE=/home/jl/cmake-3.10.2/cmake-3.10.2-Linux-x86_64/bin

PROGRAM_NAME=main_transcode.cpp
OPENCV_LITE_DIR="/media/Work/jl/Package/opencv_tools/opencv_ubuntu_4.5.0/opencv/build/opencv_4.5.0_install/"
CUDA_DIR="/usr/local/cuda-12.0/targets/x86_64-linux/"

# build
if [ -d "$(pwd)/build" ]; then
  rm -rf build
fi
mkdir build
#make clean
cd build
cmake -DCUDA_DIR=${CUDA_DIR} -DOPENCV_LITE_DIR=${OPENCV_LITE_DIR} -DPROGRAM_NAME=${PROGRAM_NAME} ../cmakelists/transcode/
make -j4
make install
cd ..

echo "make successful!"
