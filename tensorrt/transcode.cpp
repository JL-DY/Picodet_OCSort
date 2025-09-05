#include <stdio.h>
#include <iostream>
#include <sys/time.h>  
#include <npp.h>
#include <cuda.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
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

static AVBufferRef *hw_device_ctx = NULL;
static enum AVPixelFormat hw_pix_fmt;
static int count = 0;
static uint8_t *drgb24;
static uint8_t *hrgb24;

void nv12_to_rgb24_npp(CUdeviceptr d_nv12_y, int width, int height, uint8_t * d_rgb24) 
{
    const Npp8u *const *pSrcY = (const Npp8u *const *)d_nv12_y;
    Npp8u *pDstRGB = (Npp8u*)d_rgb24;

    NppiSize size = {width, height};  // Image width and height

    // Use NPP's color conversion functions to convert NV12 to RGB
    NppStatus status = nppiNV12ToRGB_8u_P2C3R(pSrcY, 2048, d_rgb24, width * 3, size);
    if (status != NPP_SUCCESS) {
        printf("NPP conversion failed\n");
    }
}

static int hw_decoder_init(AVCodecContext *ctx, const enum AVHWDeviceType type)
{
	int err = 0;
	//创建硬件设备信息上下文
	if ((err = av_hwdevice_ctx_create(&hw_device_ctx, type, NULL, NULL, 0)) < 0) {
		fprintf(stderr, "Failed to create specified HW device.\n");
		return err;
	}
	//绑定编解码器上下文和硬件设备信息上下文,指定使用那台设备进行编解码
	ctx->hw_device_ctx = av_buffer_ref(hw_device_ctx);
 
	return err;
}

static enum AVPixelFormat get_hw_format(AVCodecContext *ctx,
	const enum AVPixelFormat *pix_fmts)
{
	const enum AVPixelFormat *p;
 
	for (p = pix_fmts; *p != -1; p++) {
		if (*p == hw_pix_fmt)
			return *p;
	}

	fprintf(stderr, "Failed to get HW surface format.\n");
	return AV_PIX_FMT_NONE;
}

static int decode_write(AVCodecContext *avctx, AVPacket *packet)
{
	AVFrame *frame = nullptr;

	int size;
	int ret = 0;

	//提供原始数据包数据作为解码器的输入
	ret = avcodec_send_packet(avctx, packet);
	if (ret < 0) {
		fprintf(stderr, "Error during decoding\n");
		return ret;
	}
 
	while (1) {
		if (!(frame = av_frame_alloc())) {
			fprintf(stderr, "Can not alloc frame\n");
			ret = AVERROR(ENOMEM);
			goto fail;
		}
		
		//sw_frame->format = AV_PIX_FMT_RGB24;
		//从编解码器中返回已处理的数据
		ret = avcodec_receive_frame(avctx, frame);
		if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
			av_frame_free(&frame);
			return 0;
		}
		else if (ret < 0) {
			fprintf(stderr, "Error while decoding\n");
			goto fail;
		}

		if (frame->format == hw_pix_fmt) {
			nv12_to_rgb24_npp((CUdeviceptr)(frame->data), frame->width, frame->height, drgb24);
		}
		else{
			fprintf(stderr, "hw decode format not cuda, don't work on gpu\n");
			ret = -1;
			goto fail;
		}
 
		count+=1;
		if (count==100){
			cudaError_t cudaStatus;
			std::cout << "保存图像" << std::endl;
			cudaStatus = cudaMemcpy(hrgb24, drgb24, size_t(1920*1080*3), cudaMemcpyDeviceToHost);
			if(cudaStatus!=cudaSuccess){
				std::cerr << "copy data to host from device fail: " << cudaGetErrorString(cudaStatus) << std::endl;
				return -1;
			}
			cv::Mat tmp(1080, 1920, CV_8UC3, hrgb24);
			cv::cvtColor(tmp, tmp, cv::COLOR_RGB2BGR);
			cv::imwrite("/media/Work/jl/Project/Trace_Project/deploy/jl1.bmp", tmp);
		}
 
	fail:
		av_frame_free(&frame);
		if (ret < 0)
			return ret;
	}
}

int main(int argc, char *argv[])
{
	AVFormatContext *input_ctx = NULL;
	int video_stream, ret;
	AVStream *video = NULL;
	AVCodecContext *decoder_ctx = NULL;
	const AVCodec *decoder = NULL;
	AVPacket packet;
	enum AVHWDeviceType type;
	cudaMalloc((void **)&drgb24, size_t(1920*1080*3));
	hrgb24 = (uint8_t *)malloc(size_t(1920*1080*3));
	int i;
 
	if (argc < 3) {
		fprintf(stderr, "Usage: %s <device type> <input file>\n", argv[0]);
		return -1;
	}
	//通过传入的名字来找到对应的硬件解码类型,例如cuda?
	type = av_hwdevice_find_type_by_name(argv[1]);
	if (type == AV_HWDEVICE_TYPE_NONE) {
		fprintf(stderr, "Device type %s is not supported.\n", argv[1]);
		fprintf(stderr, "Available device types:");
		while ((type  = av_hwdevice_iterate_types(type)) != AV_HWDEVICE_TYPE_NONE)
			fprintf(stderr, " %s", av_hwdevice_get_type_name(type));
		fprintf(stderr, "\n");
		return -1;
	}
 
	//打开输入文件
	if (avformat_open_input(&input_ctx, argv[2], NULL, NULL) != 0) {
		fprintf(stderr, "Cannot open input file '%s'\n", argv[2]);
		return -1;
	}
	
	//获取输入流的信息
	if (avformat_find_stream_info(input_ctx, NULL) < 0) {
		fprintf(stderr, "Cannot find input stream information.\n");
		return -1;
	}
 
	//确定输入流最适合的解码器,decoder未指定,成功返回非负整数(该整数应该代表了是哪条流)
	ret = av_find_best_stream(input_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
	if (ret < 0) {
		fprintf(stderr, "Cannot find a video stream in the input file\n");
		return -1;
	}
	video_stream = ret;
	std::cout<<"video_stream:"<<video_stream<<std::endl;

	//遍历所有编解码器支持的硬件配置
	for (i = 0;; i++) {
		const AVCodecHWConfig *config = avcodec_get_hw_config(decoder, i);
		if (!config) {
			fprintf(stderr, "Decoder %s does not support device type %s.\n",
				decoder->name, av_hwdevice_get_type_name(type));
			return -1;
		}
		if (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX &&
			config->device_type == type) {
			//把硬件支持的像素格式设置进去
			hw_pix_fmt = config->pix_fmt;
			break;
		}
	}

	//编解码器上下文
	if (!(decoder_ctx = avcodec_alloc_context3(decoder)))
		return AVERROR(ENOMEM);
 
	video = input_ctx->streams[video_stream];
	//初始化解码器将video流相关的编解码参数填充到编解码上下文decoder_ctx中
	if (avcodec_parameters_to_context(decoder_ctx, video->codecpar) < 0)
		return -1;

	//填入回调函数 通过这个函数 编解码器能够知道显卡支持的像素格式,在avcodec_open2之前设置
	//好奇为什么不能直接用hw_pix_fmt
	//decoder_ctx->get_format = get_hw_format;
	//decoder_ctx->pix_fmt = hw_pix_fmt;

	//创建硬件设备上下文，并将其和编解码上下文进行绑定
	if (hw_decoder_init(decoder_ctx, type) < 0)
		return -1;

   //绑定完成后 打开编解码器
	if ((ret = avcodec_open2(decoder_ctx, decoder, NULL)) < 0) {
		fprintf(stderr, "Failed to open codec for stream #%u\n", video_stream);
		return -1;
	}

	//解码并解储原始数据
	while (ret >= 0) {
		//读取视频原始数据包到packet,一帧一帧的读
		auto start = std::chrono::steady_clock::now();
		if ((ret = av_read_frame(input_ctx, &packet)) < 0)
			break;
 
		if (video_stream == packet.stream_index)
			ret = decode_write(decoder_ctx, &packet);
		av_packet_unref(&packet);
		auto end = std::chrono::steady_clock::now();
        auto tt = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "time =" << tt.count() << "ms" << std::endl;
	}
 
	/* flush the decoder */
	packet.data = NULL;
	packet.size = 0;
	ret = decode_write(decoder_ctx, &packet);
	av_packet_unref(&packet);
 
	cudaFree(drgb24);
	free(hrgb24);
	avcodec_free_context(&decoder_ctx);
	avformat_close_input(&input_ctx);
	av_buffer_unref(&hw_device_ctx);
 
	return 0;
}