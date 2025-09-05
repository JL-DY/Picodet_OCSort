#include <fstream>
#include <cassert>
#include <string>
#include <map>
#include <sys/time.h> 
#include <functional>
#include <thread>
#include "picodet.h"
#include "OCSort.hpp"
#include "trt_unit.h"
#include "transcode.h"

std::unordered_map<int, cv::Scalar> color = ocsort::GenerateColorMap(200);
//std::mutex mtx;
//cv::Mat frame(1080, 1920, CV_8UC3, 1);

inline double GetCurrentUS() {
    struct timeval time;
    gettimeofday(&time, NULL);
    return 1e+6 * time.tv_sec + time.tv_usec;
}

bool fileExists(const std::string& filename) {
        if (filename.empty()) {
            return false;
        }
        std::ifstream file(filename);
        return file.good();
    }

std::vector<char> readBinaryFile(const std::string& filename) {
    if (filename.empty()) {
        std::cerr << "文件名为空" << std::endl;
        return {};
    }
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return {};
    }
    file.seekg(0, std::ios::end);
    std::streamsize size = file.tellg();
    if (size <= 0) {
        std::cerr << "文件大小无效: " << filename << std::endl;
        return {};
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        std::cerr << "读取文件失败: " << filename << std::endl;
        return {};
    }
    file.close();
    return buffer;
}

void DecodeAndInfer(std::string video, cudaStream_t &stream, trt::TRTInferenceEngine &inferEngine, std::vector<void *> &deviceBuffer,
                    std::map<int, void*> &hostMemoryMap, std::vector<hostMemoryMap_info> &hostMemoryMap_info_,
                    int width, int height, char *device_type, bool use_byte, int id){
    PicoDet detector = PicoDet(width, height, 0.45, 0.6);
    ocsort::OCSort tracker = ocsort::OCSort(0.6, 30, 3, 0.1, 3, "iou", 0.2, use_byte);
    transcode::decode ffmpeg_decode = transcode::decode();
    nvinfer1::IExecutionContext *context = inferEngine.engine_->createExecutionContext();
    if (context == nullptr) {
        throw std::runtime_error("创建解码器执行上下文失败");
    }
    cv::VideoWriter writer;
    cv::String save_name = cv::String("../../../test_data/output_vi_")  + std::to_string(id) + ".mp4";
    writer.open(save_name, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 25, cv::Size(1920, 1080));
    if (!writer.isOpened()) {
        std::cerr << "Error: Could not open output video file for writing!" << std::endl;
    }

    if(ffmpeg_decode.decode_init(device_type, video.c_str())!=0){
        fprintf(stderr, "decode_init failed");
    }
    //std::unique_lock<std::mutex> lock(mtx);
    int tensorCount = inferEngine.getTensorCount();
    while(ffmpeg_decode.ret >= 0){
        if((ffmpeg_decode.ret = av_read_frame(ffmpeg_decode.input_ctx, &ffmpeg_decode.packet)) < 0)
            break;
        if(ffmpeg_decode.video_stream == ffmpeg_decode.packet.stream_index)
            ffmpeg_decode.ret = ffmpeg_decode.start_decode(deviceBuffer[0]);
        av_packet_unref(&ffmpeg_decode.packet);

        cudaMemcpy(ffmpeg_decode.hrgb24, ffmpeg_decode.drgb24, size_t(1920*1080*3), cudaMemcpyDeviceToHost);
        cv::Mat frame(1080, 1920, CV_8UC3, ffmpeg_decode.hrgb24);
        cv::cvtColor(frame, frame, cv::COLOR_RGB2BGR);

        // 执行推理
        //std::thread th(&trt::TRTInferenceEngine::infer, &inferEngine, deviceBuffer.data(), tensorCount, stream);
        // inferEngine.infer(deviceBuffer.data(), tensorCount, stream);
        if (inferEngine.infer(context, deviceBuffer.data(), tensorCount, stream) != 0) {
            cudaStreamDestroy(stream);
        }
        //th.join();
        // 同步 CUDA 流，确保推理完成
        cudaError_t cudaStatus = cudaStreamSynchronize(stream);
        if (cudaStatus != cudaSuccess) {
            std::cerr << "CUDA 流同步失败: " << cudaGetErrorString(cudaStatus) << std::endl;
            cudaStreamDestroy(stream);
        }

        // 处理输出数据
        for (const auto& pair : hostMemoryMap) {
            int index = pair.first;
            void* hostBuffer = pair.second;
            int tensorSize = inferEngine.getTensorSize(index);

            cudaStatus = cudaMemcpy(hostBuffer, deviceBuffer[index], tensorSize, cudaMemcpyDeviceToHost);
            //cudaStatus = cudaMemcpyAsync(hostBuffer, deviceBuffer[index], tensorSize, cudaMemcpyDeviceToHost, stream);
            hostMemoryMap_info_.emplace_back(inferEngine, index, hostBuffer);
            if (cudaStatus != cudaSuccess) {
                std::cerr << "拷贝输出数据到主机失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                free(hostBuffer);
                cudaStreamDestroy(stream);
            }
        }

        std::vector<BoxInfo> results;
        detector.detect(frame, results, true, hostMemoryMap_info_);
        processFrame(frame, results, tracker, color, id);
        writer.write(frame);
        hostMemoryMap_info_.clear();
    }
    if (context) delete context;
}

int main(int argc, char* argv[]) {
    if (argc != 6) {
    std::cout << "please input:\n"
                << "model_engine\n"
                << "width and height\n"
                << "use_byte?\n"
                << "batch_size?\n"
                << "device_type"
                << std::endl;
    return -1;
    }
    const char *engine_model_path = argv[1];
    int height = atoi(argv[2]);
    int width = atoi(argv[2]);
    bool use_byte = atoi(argv[3]) ? true : false;
    int batch_size = atoi(argv[4]);
    char *device_type = argv[5];

    //测试视频流
    std::vector<std::string> videoStreams = {
        "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test2.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test3.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test4.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test5.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test6.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test7.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test8.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test9.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test10.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test11.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test12.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test13.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test14.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test15.mp4",
        // "/media/Work/jl/Project/Trace_Project/deploy/test_data/people_test16.mp4",
    };

    // 创建 CUDA 流
    cudaStream_t streams[videoStreams.size()];
    for(int i=0; i<videoStreams.size(); i++){
        cudaError_t cudaStatus = cudaStreamCreate(&streams[i]);
        if (cudaStatus != cudaSuccess) {
            std::cerr << "创建 CUDA 流 " << i <<" 失败: " << cudaGetErrorString(cudaStatus) << std::endl;
            return -1;
        }
    }

    // 加载模型
    if (!fileExists(engine_model_path)) {
        std::cerr << "模型文件不存在: " << engine_model_path << std::endl;
        return -1;
    }

    std::vector<char> engineData = readBinaryFile(engine_model_path);
    if (engineData.empty()) {
        std::cerr << "读取 engine 模型失败" << std::endl;
        return -1;
    }

    trt::TRTInferenceEngine inferEngine(engineData.data(), engineData.size(), batch_size);
    int tensorCount = inferEngine.getTensorCount();

    std::vector<std::vector<void *>> deviceBuffers(videoStreams.size());//GPU上分配输入输出张量的bufffer
    std::vector<std::map<int, void*>> hostMemoryMaps(videoStreams.size());
    std::vector<std::vector<hostMemoryMap_info>> hostMemoryMap_infos_(videoStreams.size());

    // 为每个张量分配显存或内存
    for(int j=0; j<videoStreams.size(); j++){
        std::vector<void *>tmp_buffer;
        std::map<int, void*> tmp_map;
        for (int i = 0; i < tensorCount; ++i) {
            int tensorSize = inferEngine.getTensorSize(i);
    
            void* deviceBuffer = nullptr;
            cudaError_t cudaStatus = cudaMalloc(&deviceBuffer, tensorSize);
            if (cudaStatus != cudaSuccess) {
                std::cerr << "分配设备内存失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                return -1;
            }  
            tmp_buffer.emplace_back(deviceBuffer);

            if (!inferEngine.isInputTensor(i)) {
                void* hostBuffer = malloc(tensorSize);
                if (hostBuffer == nullptr) {
                    std::cerr << "分配主机内存失败" << std::endl;
                    return -1;
                }
                tmp_map[i] = hostBuffer;
            }
        }
        deviceBuffers[j] = tmp_buffer;
        hostMemoryMaps[j] = tmp_map;
    }

    auto start = GetCurrentUS();
    double duration = 0;
    std::vector<std::thread>threads;
    for(int i=0; i<videoStreams.size(); i++){
        threads.emplace_back(DecodeAndInfer, videoStreams[i], std::ref(streams[i]), std::ref(inferEngine), std::ref(deviceBuffers[i]), std::ref(hostMemoryMaps[i]), std::ref(hostMemoryMap_infos_[i]), width, height, device_type, use_byte, i);
    }

    for(int i=0; i<videoStreams.size(); i++){
        threads[i].join();
        std::cout << "线程" << i << "结束" << std::endl;
    }
    duration = (GetCurrentUS() - start)/1000;
    std::cout << "持续时间:" << duration << "ms" << std::endl;

    // 释放显存和内存
    for(auto deviceBuffer : deviceBuffers){
        for (auto buffer : deviceBuffer) {
            if (buffer != nullptr) {
                cudaFree(buffer);
            }
        }
    }

    for(auto hostMemoryMap : hostMemoryMaps)
    for (auto map : hostMemoryMap) {
        if (map.second != nullptr) {
            free(map.second);
        }
    }
    // 销毁 CUDA 流
    for(auto stream : streams){
        cudaStreamDestroy(stream);
    }
    return 0;
}

