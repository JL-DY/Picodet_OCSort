#include <fstream>
#include <cassert>
#include <string>
#include <map>
#include <sys/time.h> 
#include <functional>
//#include <opencv2/videoio.hpp>
#include "picodet.h"
#include "OCSort.hpp"
#include "trt_unit.h"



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

//opencv的hwc-->tensorrt的chw
void hwc2chw(std::vector<float> &inputData, cv::Mat &resize_img, int bytesPerComponent){
    int w = resize_img.cols;
    int h = resize_img.rows;
    float* inputData_c1 = inputData.data();
    float *inputData_c2 = inputData_c1 + w*h;
    float *inputData_c3 = inputData_c2 + w*h;
    float *resize_img_c = (float*)(resize_img.data);
    for (int i = 0; i<w*h; i++)
    {   
        *inputData_c1 = *resize_img_c;
        *inputData_c2 = *(resize_img_c+1);
        *inputData_c3 = *(resize_img_c+2);
        resize_img_c +=3;
        inputData_c1 ++;
        inputData_c2 ++;
        inputData_c3 ++;
    }
}

//归一化参数,此处归一化是按照RGB的顺序进行的
const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
const float norm_vals[3] = {0.017125f, 0.017507f, 0.017429f};

void processFrame(const cv::Mat& frame, std::vector<BoxInfo>& output, ocsort::OCSort& tracker, std::unordered_map<int, cv::Scalar> &color) {
    static const char *class_names[] = {"person"}; //暂留,如果要标记出类别的话
    std::vector<std::vector<float>> data;

    for (int i = 0; i < output.size(); ++i) {
        std::vector<float> row;

        row.push_back(output[i].x1);
        row.push_back(output[i].y1);
        row.push_back(output[i].x2);
        row.push_back(output[i].y2);
        row.push_back(output[i].score);
        row.push_back(output[i].label);

        data.push_back(row);
    }

    if (!data.empty()) {
        std::vector<Eigen::RowVectorXf> res = tracker.update(ocsort::Vector2Matrix(data));

        for (auto j : res) {
            int ID = int(j[4]);
            int Class = int(j[5]);
            float conf = j[6];
        
            cv::putText(frame, cv::format("ID:%d", ID), cv::Point(j[0], j[1] -  5), 0, 0.5, color[ID%200], 2, cv::LINE_AA);
            cv::rectangle(frame, cv::Rect(j[0], j[1], j[2] - j[0] + 1, j[3] - j[1] + 1), color[ID%200], 2);
        }

        data.clear();
    }
}

int main(int argc, char* argv[]) {
    if (argc != 6) {
    std::cout << "please input:\n"
                << "model_engine\n"
                << "width and height\n"
                << "video_path\n"
                << "use_byte?\n"
                << "batch_size?\n"
                << std::endl;
    return -1;
    }
    const char *engine_model_path = argv[1];
    int height = atoi(argv[2]);
    int width = atoi(argv[2]);
    const char *video = argv[3];
    bool use_byte = atoi(argv[4]) ? true : false;
    int batch_size = atoi(argv[5]);

    int count=0;
    std::unordered_map<int, cv::Scalar> color = ocsort::GenerateColorMap(200);
    PicoDet detector = PicoDet(width, height, 0.45, 0.3);
    ocsort::OCSort tracker = ocsort::OCSort(0.6, 30, 3, 0.3, 3, "iou", 0.2, use_byte);
    cv::VideoCapture capture(video);
    if (!capture.isOpened()) {
        std::cerr << "Error: Could not open video file!" << std::endl;
        return -1;
    } 
    int frame_width = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = capture.get(cv::CAP_PROP_FPS);
    std::cout << frame_width << "," << frame_height << "," << fps << std::endl;
    cv::VideoWriter writer;
    cv::Mat frame;
    std::vector<cv::Mat> frames;
    writer.open("../../../test_data/output_vi.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 20, cv::Size(frame_width, frame_height));
    if (!writer.isOpened()) {
        std::cerr << "Error: Could not open output video file for writing!" << std::endl;
        return -1;
    }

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

    // 创建 CUDA 流
    cudaStream_t stream;
    cudaError_t cudaStatus = cudaStreamCreate(&stream);
    if (cudaStatus != cudaSuccess) {
        std::cerr << "创建 CUDA 流失败: " << cudaGetErrorString(cudaStatus) << std::endl;
        return -1;
    }

    int tensorCount = inferEngine.getTensorCount();

    std::vector<void*> deviceBuffers(tensorCount, nullptr); //GPU上分配输入输出张量的bufffer
    std::map<int, void*> hostMemoryMap; //输出张量显存对应主机上的缓存
    std::vector<hostMemoryMap_info> hostMemoryMap_info_;

    // 为每个张量分配显存
    for (int i = 0; i < tensorCount; ++i) {
        int tensorSize = inferEngine.getTensorSize(i);
        //std::cout << "张量索引: " << i << " 大小: " << tensorSize << " 字节" << std::endl;

        void* deviceBuffer = nullptr;
        cudaStatus = cudaMalloc(&deviceBuffer, tensorSize);
        if (cudaStatus != cudaSuccess) {
            std::cerr << "分配设备内存失败: " << cudaGetErrorString(cudaStatus) << std::endl;
            cudaStreamDestroy(stream);
            return -1;
        }
        deviceBuffers[i] = deviceBuffer;

        if (!inferEngine.isInputTensor(i)) {
            void* hostBuffer = malloc(tensorSize);
            if (hostBuffer == nullptr) {
                std::cerr << "分配主机内存失败" << std::endl;
                cudaStreamDestroy(stream);
                return -1;
            }
            hostMemoryMap[i] = hostBuffer;
        }
    }
    
    std::vector<float> inputData(inferEngine.ioTensorInfo_[0].elementCount); //多batch的输入
    auto start = GetCurrentUS();
    float duration = 0.0;
    while(true){
        capture>>frame;
        if (!capture.read(frame)) {
            std::cout << " blank frame grabbed\n";
            break;
        }
        if(frame.empty() || count>500)break;
        start = GetCurrentUS();
        cv::Mat resize_img;
        cv::resize(frame, resize_img, cv::Size(width, height), cv::INTER_CUBIC);
        cv::cvtColor(resize_img, resize_img, cv::COLOR_BGR2RGB);
        resize_img.convertTo(resize_img, CV_32FC3);
        cv::subtract(resize_img, cv::Scalar(mean_vals[0], mean_vals[1], mean_vals[2]), resize_img, cv::noArray(), CV_32FC3);
        cv::multiply(resize_img, cv::Scalar(norm_vals[0], norm_vals[1], norm_vals[2]), resize_img, 1.0, CV_32FC3);

        //处理输入数据
        std::vector<float> tmp_inputData(inferEngine.ioTensorInfo_[0].elementCount/batch_size);
        hwc2chw(tmp_inputData, resize_img, inferEngine.ioTensorInfo_[0].bytesPerComponent);
        int dst_ptr = (count%batch_size)*inferEngine.ioTensorInfo_[0].elementCount/batch_size;
        memcpy(inputData.data()+dst_ptr, tmp_inputData.data(), inferEngine.ioTensorInfo_[0].elementCount/batch_size);
       
        //推理
        if((count+1)%batch_size!=0){
            count += 1;
            frames.push_back(frame);
            continue;
        }
        else{
            count += 1;
            duration = (GetCurrentUS()-start) / 1000.0;
            std::cout<<"preprocess is:"<<duration<<std::endl;
            start = GetCurrentUS();
            if ((sizeof(float)*inputData.size()) != static_cast<size_t>(inferEngine.getTensorSize(0))) {
            std::cerr << "输入数据大小与张量大小不匹配: " << inferEngine.getTensorSize(0) << " vs " << inputData.size() << std::endl;
            cudaStreamDestroy(stream);
            return -1;
            }
            cudaStatus = cudaMemcpy(deviceBuffers[0], inputData.data(), inferEngine.getTensorSize(0), cudaMemcpyHostToDevice);
            if (cudaStatus != cudaSuccess) {
                std::cerr << "拷贝输入数据到设备失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                cudaStreamDestroy(stream);
                return -1;
            }

            // 执行推理
            if (inferEngine.infer(deviceBuffers.data(), tensorCount, stream) != 0) {
                cudaStreamDestroy(stream);
                return -1;
            }

            // 同步 CUDA 流，确保推理完成
            cudaStatus = cudaStreamSynchronize(stream);
            if (cudaStatus != cudaSuccess) {
                std::cerr << "CUDA 流同步失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                cudaStreamDestroy(stream);
                return -1;
            }
            // 处理输出数据
            for (const auto& pair : hostMemoryMap) {
                int index = pair.first;
                void* hostBuffer = pair.second;
                int tensorSize = inferEngine.getTensorSize(index);

                cudaStatus = cudaMemcpy(hostBuffer, deviceBuffers[index], tensorSize, cudaMemcpyDeviceToHost);
                hostMemoryMap_info_.emplace_back(inferEngine, index, hostBuffer);
                if (cudaStatus != cudaSuccess) {
                    std::cerr << "拷贝输出数据到主机失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                    free(hostBuffer);
                    cudaStreamDestroy(stream);
                    return -1;
                }
            }
            duration = (GetCurrentUS()-start) / 1000.0;
            std::cout<<"infer time is:"<<duration<<std::endl;
            start = GetCurrentUS();
            for(int i=0; i<batch_size; i++){
                cv::Mat tmp_frame = frames[i];
                start = GetCurrentUS();
                hostMemoryMap_info_[0].data +=  i*hostMemoryMap_info_[0].h*hostMemoryMap_info_[0].w;
                hostMemoryMap_info_[1].data +=  i*hostMemoryMap_info_[1].h*hostMemoryMap_info_[1].w;
                std::vector<BoxInfo> results;
                detector.detect(tmp_frame, results, true, hostMemoryMap_info_);
                processFrame(tmp_frame, results, tracker, color);

                writer.write(tmp_frame);
            }
            duration = (GetCurrentUS()-start) / 1000.0;
            std::cout<<"postprocess time is:"<<duration<<std::endl;
            hostMemoryMap_info_.clear();
        }
    }
    // 释放显存和内存
    for (auto buffer : deviceBuffers) {
        if (buffer != nullptr) {
            cudaFree(buffer);
        }
    }
    for (auto map : hostMemoryMap) {
        if (map.second != nullptr) {
            free(map.second);
        }
    }
    capture.release();
    // 销毁 CUDA 流
    cudaStreamDestroy(stream);
    return 0;
}
