#ifndef FFMPEG_CUDA_DECODE
#define FFMPEG_CUDA_DECODE
#include <npp.h>
#include <cuda.h>
#include <opencv2/opencv.hpp>
#include <sys/time.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/avassert.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}

namespace transcode{
    class decode{
        public:
            decode();
            /**
            * @brief 获取硬件解码格式的,暂未用到
            */
            enum AVPixelFormat get_hw_format(AVCodecContext *ctx, const enum AVPixelFormat *pix_fmts);
            /**
            * @brief 解码器的初始化
            * @param device_type 硬件解码器类型
            * @param input_stream 输入流
            * @return 初始化成功返回0,否则返回负数
            */
            int decode_init(const char* device_type, const char *input_stream);
            /**
            * @brief nv12数据格式转为float rgb24
            * @param d_nv12 原始数据
            * @param width 图像宽
            * @param height 图像高
            * @param rSrcStep 源图像每行像素的字节数
            * @param drgb24f 目标数据
            * @return 转换成功返回0,否则返回负数
            */
            int nv12_to_rgb24_npp(CUdeviceptr d_nv12, int width, int height, int rSrcStep, void *drgb24f);
            /**
            * @brief 开始解码,并转换图像数据类型从NV12->float RGB24
            * @param drgb 存放float RGB24数据的位置
            * @return 成功解码和转换返回0,否则返回负数
            */
            int start_decode(void *drgb24f);
            ~decode();
        public:
            int video_stream, ret;
            AVFormatContext *input_ctx = nullptr;
            uint8_t *drgb24;
            //Npp32f *drgb24f;
            uint8_t *hrgb24; //a variable for tmp testing
            AVPacket packet;
        protected:
            AVCodecContext *decoder_ctx = nullptr;
            const AVCodec *decoder = nullptr;
            AVStream *video = nullptr;
            AVBufferRef *hw_device_ctx = nullptr;
            AVPixelFormat hw_pix_fmt;
            AVFrame *frame = nullptr;
            enum AVHWDeviceType hw_type;
    };
}

#endif //FFMPEG_CUDA_DECODE