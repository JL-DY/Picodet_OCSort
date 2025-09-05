# 服务器上编译的
export CMAKE=/home/jl/cmake-3.10.2/cmake-3.10.2-Linux-x86_64/bin

NCNN_LITE_DIR="/media/Work/jl/Package/ncnn_tools/ncnn-20240102-ubuntu-2004/"
OPENCV_LITE_DIR="/media/Work/jl/Package/opencv_tools/opencv_ubuntu_4.5.0/opencv/build/opencv_4.5.0_install/"
PROGRAM_NAME=main.cpp


# build
if [ -d "$(pwd)/build" ]; then
  rm -rf build
fi
mkdir build
#make clean
cd build
cmake -DNCNN_LITE_DIR=${NCNN_LITE_DIR} -DOPENCV_LITE_DIR=${OPENCV_LITE_DIR} -DPROGRAM_NAME=${PROGRAM_NAME} ../cmakelists/linux_det_trk/
make -j4
make install
cd ..

echo "make successful!"

:<<EOF
测试people_test.mp4的测试命令,执行了bytetrack
./picodet_demo ../../model_zoo/picodet_l_416_finetune_nopost.param ../../model_zoo/picodet_l_416_finetune_nopost.bin 416 ../../../test_data/people_test.mp4 2 0 1 1
EOF