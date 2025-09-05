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
#include "transcode.h"

std::vector<int> GenerateColorMap(int num_class) {
  auto colormap = std::vector<int>(3 * num_class, 0);
  for (int i = 0; i < num_class; ++i) {
    int j = 0;
    int lab = i;
    while (lab) {
      colormap[i * 3] |= (((lab >> 0) & 1) << (7 - j));
      colormap[i * 3 + 1] |= (((lab >> 1) & 1) << (7 - j));
      colormap[i * 3 + 2] |= (((lab >> 2) & 1) << (7 - j));
      ++j;
      lab >>= 3;
    }
  }
  return colormap;
}

void draw_bboxes(const cv::Mat &im, const std::vector<BoxInfo> &bboxes,
                 std::string save_path = "None") {
  static const char *class_names[] = {"person"};

  cv::Mat image = im.clone();
  int src_w = image.cols;
  int src_h = image.rows;
  int thickness = 2;
  auto colormap = GenerateColorMap(sizeof(class_names));

  for (size_t i = 0; i < bboxes.size(); i++) {
    const BoxInfo &bbox = bboxes[i];
    // std::cout << bbox.x1 << ". " << bbox.y1 << ". " << bbox.x2 << ". "
    //           << bbox.y2 << ". " << std::endl;
    int c1 = colormap[3 * bbox.label + 0];
    int c2 = colormap[3 * bbox.label + 1];
    int c3 = colormap[3 * bbox.label + 2];
    cv::Scalar color = cv::Scalar(c1, c2, c3);
    // cv::Scalar color = cv::Scalar(0, 0, 255);
    cv::rectangle(image, cv::Rect(cv::Point(bbox.x1, bbox.y1),
                                  cv::Point(bbox.x2, bbox.y2)),
                  color, 1);

    char text[256];
    sprintf(text, "%s %.1f%%", class_names[bbox.label], bbox.score * 100);

    int baseLine = 0;
    cv::Size label_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.4, 1, &baseLine);

    int x = bbox.x1;
    int y = bbox.y1 - label_size.height - baseLine;
    
    if (y < 0)
      y = 0;
    if (x + label_size.width > image.cols)
      x = image.cols - label_size.width;

    cv::rectangle(image, cv::Rect(cv::Point(x, y),
                                  cv::Size(label_size.width,
                                           label_size.height + baseLine)),
                  color, -1);

    cv::putText(image, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
  }

  cv::imwrite(save_path, image);
  //std::cout << "Result save in: " << save_path << std::endl;
}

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
static const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
static const float norm_vals[3] = {0.017125f, 0.017507f, 0.017429f};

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
    writer.open("../../../test_data/output_vi.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 25, cv::Size(1920, 1080));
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
    
    std::vector<float> inputData(inferEngine.ioTensorInfo_[0].elementCount); //多batch的输入,cpu上
    auto start = GetCurrentUS();
    float duration = 0.0;
    while(true){
        capture>>frame;
        if(frame.empty() || count>500)break;
        
        //前处理嵌入模型的输入数据处理方式
        start = GetCurrentUS();
        cv::Mat tmp_stream_map;
        frame.convertTo(tmp_stream_map, CV_32FC3);
        int dst_ptr = (count%batch_size)*inferEngine.ioTensorInfo_[0].elementCount/batch_size;
        cv::Mat resize_img(frame_width, frame_height, CV_32FC3, inputData.data()+dst_ptr);
        duration += (GetCurrentUS()-start) / 1000.0;
        cv::cvtColor(tmp_stream_map, resize_img, cv::COLOR_BGR2RGB);
        // start = GetCurrentUS();
        // resize_img.convertTo(resize_img, CV_32FC3);
        // memcpy(inputData.data()+dst_ptr, resize_img.data, inferEngine.getTensorSize(0)/batch_size);

        // cv::resize(frame, resize_img, cv::Size(width, height), cv::INTER_CUBIC);
        // cv::cvtColor(resize_img, resize_img, cv::COLOR_BGR2RGB);
        // resize_img.convertTo(resize_img, CV_32FC3);
        // cv::subtract(resize_img, cv::Scalar(mean_vals[0], mean_vals[1], mean_vals[2]), resize_img, cv::noArray(), CV_32FC3);
        // cv::multiply(resize_img, cv::Scalar(norm_vals[0], norm_vals[1], norm_vals[2]), resize_img, 1.0, CV_32FC3);

        //处理输入数据
        std::vector<float> tmp_inputData(inferEngine.ioTensorInfo_[0].elementCount/batch_size);
        hwc2chw(tmp_inputData, resize_img, inferEngine.ioTensorInfo_[0].bytesPerComponent);
        int dst_ptr = (count%batch_size)*inferEngine.ioTensorInfo_[0].elementCount/batch_size;
        memcpy(inputData.data()+dst_ptr, tmp_inputData.data(), inferEngine.getTensorSize(0)/batch_size);
        duration += (GetCurrentUS()-start) / 1000.0;

        //推理
        if((count+1)%batch_size!=0){
            count += 1;
            frames.push_back(frame.clone());
            continue;
        }
        else{
            std::cout<<"preprocess is:"<<duration<<std::endl;
            count += 1;
            frames.push_back(frame.clone());
            start = GetCurrentUS();
            if ((inferEngine.ioTensorInfo_[0].bytesPerComponent*inputData.size()) != static_cast<size_t>(inferEngine.getTensorSize(0))) {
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
            duration = (GetCurrentUS()-start) / 1000.0;
            std::cout<<"h2d time is:"<<duration<<std::endl;
            start = GetCurrentUS();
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
            duration = (GetCurrentUS()-start) / 1000.0;
            std::cout<<"infer time is:"<<duration<<std::endl;
            start = GetCurrentUS();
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
            std::cout<<"d2h time is:"<<duration<<std::endl;
            start = GetCurrentUS();
            duration = 0;
            for(int i=0; i<batch_size; i++){
                cv::Mat tmp_frame = frames[i];
                start = GetCurrentUS();
                std::vector<BoxInfo> results;
                detector.detect(tmp_frame, results, true, hostMemoryMap_info_);
                //std::cout << results.size() << std::endl;
                processFrame(tmp_frame, results, tracker, color);

                hostMemoryMap_info_[0].data +=  hostMemoryMap_info_[0].h*hostMemoryMap_info_[0].w;
                hostMemoryMap_info_[1].data +=  hostMemoryMap_info_[1].h*hostMemoryMap_info_[1].w;
                duration = duration+(GetCurrentUS()-start) / 1000.0;

                //std::string save_path = cv::String("./result") + "/" + std::to_string(count-batch_size+i)+".bmp";
                //draw_bboxes(tmp_frame, results, save_path);
                // cv::String tmp_savepath = "/media/Work/jl/Project/Trace_Project/deploy/tensorrt/install/picodet_demo/result/"+std::to_string(count-i-4)+".bmp";
                // cv::imwrite(tmp_savepath, tmp_frame);
                writer.write(tmp_frame);
            }
            std::cout<<"postprocess time is:"<<duration<<std::endl;
            hostMemoryMap_info_.clear();
            frames.clear();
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

