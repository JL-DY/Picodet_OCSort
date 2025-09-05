#include "../include/transcode.h"
 
namespace transcode{
    decode::decode(){}
    enum AVPixelFormat decode::get_hw_format(AVCodecContext *ctx, const enum AVPixelFormat *pix_fmts)
    {
        const enum AVPixelFormat *p;
    
        for (p = pix_fmts; *p != -1; p++) {
            if (*p == hw_pix_fmt)
                return *p;
        }
        fprintf(stderr, "Failed to get HW surface format.\n");
        return AV_PIX_FMT_NONE;
    }

    int decode::decode_init(const char *device_type, const char *input_stream){
        //通过传入的名字来找到对应的硬件解码类型?,例如cuda
        hw_type = av_hwdevice_find_type_by_name(device_type);
        if (hw_type == AV_HWDEVICE_TYPE_NONE) {
            fprintf(stderr, "Device type %s is not supported.\n", device_type);
            fprintf(stderr, "Available device types:");
            while ((hw_type  = av_hwdevice_iterate_types(hw_type)) != AV_HWDEVICE_TYPE_NONE)
                fprintf(stderr, " %s", av_hwdevice_get_type_name(hw_type));
            fprintf(stderr, "\n");
            return -1;
        }
        //打开输入文件
        if (avformat_open_input(&input_ctx, input_stream, NULL, NULL) != 0) {
            fprintf(stderr, "Cannot open input file '%s'\n", input_stream);
            return -1;
	    }
        //获取输入流的信息
        if (avformat_find_stream_info(input_ctx, NULL) < 0) {
            fprintf(stderr, "Cannot find input stream information.\n");
            return -1;
        }
        //确定输入流最适合的解码器,decoder未指定,成功返回非负整数(该整数应该代表了是哪条流?)
        ret = av_find_best_stream(input_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
        if (ret < 0) {
            fprintf(stderr, "Cannot find a video stream in the input file\n");
            return -1;
        }
        video_stream = ret;
        //遍历所有编解码器支持的硬件配置
        for (int i = 0;; i++) {
            const AVCodecHWConfig *config = avcodec_get_hw_config(decoder, i);
            if (!config) {
                fprintf(stderr, "Decoder %s does not support device type %s.\n",
                    decoder->name, av_hwdevice_get_type_name(hw_type));
                return -1;
            }
            if (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX && config->device_type == hw_type) {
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

        /***
         * 填入回调函数 通过这个函数 编解码器能够知道显卡支持的像素格式,在avcodec_open2之前设置,好奇为什么不能直接用hw_pix_fmt
         * decoder_ctx->get_format = get_hw_format; //参考的代码是这个
         * 验证后发现decoder_ctx会在avcodec_send_packet处自动进行调整,不需要这个回调函数也能正常运行
         * decoder_ctx->pix_fmt = hw_pix_fmt; //不放心就用这行替代
        ***/

        //创建硬件设备信息上下文
        if (av_hwdevice_ctx_create(&hw_device_ctx, hw_type, NULL, NULL, 0) < 0) {
            fprintf(stderr, "Failed to create specified HW device.\n");
            return -1;
        }
        //绑定编解码器上下文和硬件设备信息上下文,指定使用哪台设备进行编解码
        decoder_ctx->hw_device_ctx = av_buffer_ref(hw_device_ctx);

        //绑定完成后 打开编解码器
        if ((ret = avcodec_open2(decoder_ctx, decoder, NULL)) < 0) {
            fprintf(stderr, "Failed to open codec for stream #%u\n", video_stream);
            return -1;
        }

        //分配rgb的显存和内存空间
        cudaMalloc((void **)&drgb24, size_t(decoder_ctx->height*decoder_ctx->width*3));  
        //cudaMalloc((void **)&drgb24f, size_t(decoder_ctx->height*decoder_ctx->width*3*4));
        hrgb24 = (uint8_t *)malloc(size_t(decoder_ctx->height*decoder_ctx->width*3));
        return 0;
    }


    int decode::nv12_to_rgb24_npp(CUdeviceptr d_nv12, int width, int height, int rSrcStep, void *drgb24f){
        //const Npp8u *const *pSrcY = (const Npp8u *const *)d_nv12;
        //Npp8u *pDstRGB = (Npp8u*)d_rgb24;
        
        NppiSize size = {width, height};
        NppStatus status = nppiNV12ToRGB_8u_P2C3R((const Npp8u *const *)d_nv12, rSrcStep, drgb24, width * 3, size);
        if (status != NPP_SUCCESS) {
            printf("NPP NV12toRGB24 failed:%d\n", status);
            return -1;
        }
        
        status = nppiConvert_8u32f_C3R(drgb24, width * 3, (Npp32f *)drgb24f, width * 12, size);
        if (status != NPP_SUCCESS) {
            printf("NPP RGB24toRGB24F failed:%d\n", status);
            return -1;
        }
        return 0;
    }

    int decode::start_decode(void *drgb24f){
        //提供原始数据包数据作为解码器的输入
        ret = avcodec_send_packet(decoder_ctx, &packet);
        if (ret < 0) {
            fprintf(stderr, "Error during decoding\n");
            return ret;
        }

        while (1) {
            if (!(frame = av_frame_alloc())) {
                fprintf(stderr, "Can not alloc frame\n");
                ret = AVERROR(ENOMEM);
                return ret;
            }

            //从编解码器中返回已处理的数据
            ret = avcodec_receive_frame(decoder_ctx, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
                av_frame_free(&frame);
                return 0;
            }
            else if (ret < 0) {
                fprintf(stderr, "Error while decoding\n");
                av_frame_free(&frame);
                return ret;
            }

            if (frame->format == hw_pix_fmt) {
                ret = nv12_to_rgb24_npp((CUdeviceptr)(frame->data), frame->width, frame->height, frame->linesize[0], drgb24f);
                if(ret<0){
                    av_frame_free(&frame);
                    return ret;
                }
            }
            else{
                fprintf(stderr, "hw decode format not cuda, don't work on gpu\n");
                ret = -1;
                av_frame_free(&frame);
                return ret;
            }
            av_frame_free(&frame);
            // static int tmp_count = 0;
            // tmp_count+=1;
            // if (tmp_count==100){
            //     cudaError_t cudaStatus;
            //     std::cout << "保存图像" << std::endl;
            //     cudaStatus = cudaMemcpy(hrgb24, drgb24, size_t(1920*1080*3), cudaMemcpyDeviceToHost);
            //     if(cudaStatus!=cudaSuccess){
            //         std::cerr << "copy data to host from device fail: " << cudaGetErrorString(cudaStatus) << std::endl;
            //         return -1;
            //     }
            //     cv::Mat tmp(1080, 1920, CV_8UC3, hrgb24);
            //     cv::cvtColor(tmp, tmp, cv::COLOR_RGB2BGR);
            //     cv::imwrite("/media/Work/jl/Project/Trace_Project/deploy/jl1.bmp", tmp);
            // }
        }
    }
    decode::~decode(){
        av_packet_unref(&packet);
        cudaFree(drgb24);
        //cudaFree(drgb24f);
        free(hrgb24);
        avcodec_free_context(&decoder_ctx);
        avformat_close_input(&input_ctx);
        av_buffer_unref(&hw_device_ctx);
    }
}