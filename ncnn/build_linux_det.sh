# 服务器上编译的
export CMAKE=/home/jl/cmake-3.10.2/cmake-3.10.2-Linux-x86_64/bin

NCNN_LITE_DIR="/media/Work/jl/Package/ncnn_tools/ncnn-20240102-ubuntu-2004/"
OPENCV_LITE_DIR="/media/Work/jl/Package/opencv_tools/opencv_ubuntu_4.5.0/opencv/build/opencv_4.5.0_install/"
PROGRAM_NAME=pico_det.cpp


# build
if [ -d "$(pwd)/build" ]; then
  rm -rf build
fi
mkdir build
#make clean
cd build
cmake -DNCNN_LITE_DIR=${NCNN_LITE_DIR} -DOPENCV_LITE_DIR=${OPENCV_LITE_DIR} -DPROGRAM_NAME=${PROGRAM_NAME} ../cmakelists/linux_det/
make -j4
make install
cd ..

echo "make successful!"
