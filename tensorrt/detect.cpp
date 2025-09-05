#include <iostream>
#include <fstream>
#include <cassert>
#include <string>
#include <vector>
#include <map>
#include <sys/time.h> 
#include <functional>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include "picodet.h"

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

/**
 * @brief 自定义日志器类，用于记录 TensorRT 的日志信息
 */
class Logger : public nvinfer1::ILogger {
public:
    /**
     * @brief 实现日志记录函数
     * @param severity 日志级别
     * @param msg 日志信息
     */
    void log(Severity severity, const char* msg) noexcept override {
        // 只记录警告及以上级别的日志
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};

// 全局日志器实例
static Logger gLogger;


/**
 * @brief 获取张量数据类型对应的字节数
 * @param dtype 数据类型
 * @return int 字节数
 */
int getTensorBytesPerComponent(nvinfer1::DataType dtype) {
    switch (dtype) {
        case nvinfer1::DataType::kINT64:
            return 8;
        case nvinfer1::DataType::kFLOAT:
        case nvinfer1::DataType::kINT32:
            return 4;
        case nvinfer1::DataType::kHALF:
        case nvinfer1::DataType::kBF16:
            return 2;
        case nvinfer1::DataType::kINT8:
        case nvinfer1::DataType::kFP8:
        case nvinfer1::DataType::kUINT8:
        case nvinfer1::DataType::kBOOL:
            return 1;
        default:
            throw std::invalid_argument("未知的数据类型");
    }
}

/**
 * @brief 输入输出张量信息结构体
 */
struct IOTensorInfo {
    /**
     * @brief 构造函数，初始化张量信息
     * @param engine TensorRT 引擎指针
     * @param index 张量索引
     */
    IOTensorInfo(nvinfer1::ICudaEngine* engine, int index) {
        if (engine == nullptr) {
            throw std::invalid_argument("引擎指针为空");
        }
        if (index < 0 || index >= engine->getNbIOTensors()) {
            throw std::out_of_range("张量索引超出范围");
        }

        tensorIndex = index;
        tensorName = engine->getIOTensorName(tensorIndex);
        tensorDims = engine->getTensorShape(tensorName.c_str());
        ioMode = engine->getTensorIOMode(tensorName.c_str());//判断是输入节点还是输出节点
        format = engine->getTensorFormat(tensorName.c_str());
        dataType = engine->getTensorDataType(tensorName.c_str());
        bytesPerComponent = getTensorBytesPerComponent(dataType);
        elementCount = 1;
        for (int j = 0; j < tensorDims.nbDims; ++j) {
            elementCount *= tensorDims.d[j];
        }
    }

    /**
     * @brief 重载输出运算符，便于打印张量信息
     * @param os 输出流
     * @param obj IOTensorInfo 对象
     * @return std::ostream& 输出流
     */
    friend std::ostream& operator<<(std::ostream& os, const IOTensorInfo& obj) {
        os << (obj.ioMode == nvinfer1::TensorIOMode::kINPUT ? "Input" : "Output") << " " << obj.tensorIndex
           << ": Name: " << obj.tensorName
           << ", Format: " << static_cast<int32_t>(obj.format)
           << ", DataType: " << static_cast<int32_t>(obj.dataType)
           << ", BytesPerComponent: " << obj.bytesPerComponent
           << ", ElementCount: " << obj.elementCount
           << ", Dimensions: (";
        for (int j = 0; j < obj.tensorDims.nbDims; ++j) {
            os << obj.tensorDims.d[j];
            if (j < obj.tensorDims.nbDims - 1) {
                os << ", ";
            }
        }
        os << ")";
        return os;
    }

    int tensorIndex;                 ///< 张量索引
    std::string tensorName;          ///< 张量名称
    nvinfer1::TensorIOMode ioMode;   ///< 输入或输出模式
    nvinfer1::Dims tensorDims;       ///< 张量维度
    nvinfer1::TensorFormat format;   ///< 张量格式
    nvinfer1::DataType dataType;     ///< 数据类型
    int32_t bytesPerComponent;       ///< 每个组件的字节数
    int32_t elementCount;            ///< 元素总数
};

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


class TRTInferenceEngine {
public:
    /**
     * @brief 构造函数，初始化推理引擎
     * @param serializedOnnxModel 序列化的 ONNX 模型数据指针
     * @param modelSize 模型数据大小
     */
    TRTInferenceEngine(const void* serializedEngineModel, size_t modelSize) {
        if (serializedEngineModel == nullptr || modelSize == 0) {
            throw std::invalid_argument("模型数据指针为空或大小为零");
        }

        runtime_ = nvinfer1::createInferRuntime(gLogger);
        if (runtime_ == nullptr) {
            throw std::runtime_error("创建 TensorRT Runtime 失败");
        }

        engine_ = runtime_->deserializeCudaEngine(serializedEngineModel, modelSize);
        if (engine_ == nullptr) {
            throw std::runtime_error("反序列化引擎失败");
        }
        
        context_ = engine_->createExecutionContext();
        if (context_ == nullptr) {
            throw std::runtime_error("创建执行上下文失败");
        }
        
        //获取输入输出张量的个数,并将相应的信息保存在vector<结构体>中
        int numBindings = engine_->getNbIOTensors();
        for (int i = 0; i < numBindings; ++i) {
            ioTensorInfo_.emplace_back(engine_, i);
        }

        //输出每个输入输出的信息
        for (const auto& info : ioTensorInfo_) {
            std::cout << info << std::endl;
        }
    }

    /**
     * @brief 析构函数，释放资源
     */
    ~TRTInferenceEngine() {
        if (context_) delete context_;
        if (engine_) delete engine_;
        if (runtime_) delete runtime_;
    }

    /**
     * @brief 获取输入输出的张量总数
     * @return int 张量数量
     */
    int getTensorCount() const {
        return static_cast<int>(ioTensorInfo_.size());
    }

    /**
     * @brief 获取指定索引的张量大小（字节数）
     * @param index 张量索引
     * @return int 张量大小（字节）
     */
    int getTensorSize(int index) const {
        validateTensorIndex(index);
        return ioTensorInfo_[index].bytesPerComponent * ioTensorInfo_[index].elementCount;
    }

    /**
     * @brief 获取指定索引的张量元素数量
     * @param index 张量索引
     * @return int 元素数量
     */
    int getTensorElementCount(int index) const {
        validateTensorIndex(index);
        return ioTensorInfo_[index].elementCount;
    }

    /**
     * @brief 判断指定索引的张量是否为输入张量
     * @param index 张量索引
     * @return bool 是否为输入张量
     */
    bool isInputTensor(int index) const {
        validateTensorIndex(index);
        return ioTensorInfo_[index].ioMode == nvinfer1::TensorIOMode::kINPUT;
    }

    /**
     * @brief 执行推理
     * @param buffers 输入和输出的设备内存指针数组
     * @param bufferCount 缓冲区数量
     * @param stream CUDA 流
     * @return int 返回状态码
     */
    int infer(void** buffers, int bufferCount, cudaStream_t stream) {
        if (buffers == nullptr || bufferCount != getTensorCount()) {
            std::cerr << "缓冲区指针为空或数量不匹配" << std::endl;
            return -1;
        }
        if (stream == nullptr) {
            std::cerr << "CUDA 流为空" << std::endl;
            return -1;
        }

        //绑定输入输出节点(节点名称)和缓存区,属于输入的节点数据已经填充
        for (int i = 0; i < bufferCount; ++i) {
            context_->setTensorAddress(ioTensorInfo_[i].tensorName.c_str(), buffers[i]);
        }

        bool status = context_->enqueueV3(stream);
        if (!status) {
            std::cerr << "推理执行失败" << std::endl;
            return -1;
        }
        return 0;
    }
    std::vector<IOTensorInfo> ioTensorInfo_;                      ///< 输入输出张量信息
    nvinfer1::ICudaEngine* engine_ = nullptr;                     ///< TensorRT 引擎
private:
    /**
     * @brief 验证张量索引的合法性
     * @param index 张量索引
     */
    void validateTensorIndex(int index) const {
        if (index < 0 || index >= static_cast<int>(ioTensorInfo_.size())) {
            throw std::out_of_range("张量索引超出范围");
        }
    }

    nvinfer1::IRuntime* runtime_ = nullptr;                       ///< TensorRT 运行时
    //nvinfer1::ICudaEngine* engine_ = nullptr;                     ///< TensorRT 引擎
    nvinfer1::IExecutionContext* context_ = nullptr;              ///< 执行上下文
};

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

int main(int argc, char* argv[]) {
    if (argc != 4) {
    std::cout << "please input:\n"
                << "model_engine\n"
                << "width and height\n"
                << "image\n"
                << std::endl;
    return -1;
    }
    const char *engine_model_path = argv[1];
    int height = atoi(argv[2]);
    int width = atoi(argv[2]);
    const char *image_folder = argv[3];

    std::vector<cv::String> img_path;
    cv::glob(image_folder, img_path);
    PicoDet detector = PicoDet(width, height, 0.45, 0.3);

    if (!fileExists(engine_model_path)) {
        std::cerr << "模型文件不存在: " << engine_model_path << std::endl;
        return -1;
    }

    std::vector<char> engineData = readBinaryFile(engine_model_path);
    if (engineData.empty()) {
        std::cerr << "读取 engine 模型失败" << std::endl;
        return -1;
    }

    TRTInferenceEngine inferEngine(engineData.data(), engineData.size());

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

    // 为每个张量分配显存，并处理输入输出数据
    auto start = GetCurrentUS();
    float duration = 0.0;
    for(auto img:img_path){
        cv::Mat ori_image = cv::imread(img, cv::IMREAD_UNCHANGED);
        if(ori_image.empty()){
            fprintf(stderr, "读取图像 %s 失败\n", img.c_str());
            return -1;
        }
        start = GetCurrentUS();
        cv::Mat resize_img;
        cv::resize(ori_image, resize_img, cv::Size(width, height), cv::INTER_CUBIC);
        cv::cvtColor(resize_img, resize_img, cv::COLOR_BGR2RGB);
        resize_img.convertTo(resize_img, CV_32FC3);
        cv::subtract(resize_img, cv::Scalar(mean_vals[0], mean_vals[1], mean_vals[2]), resize_img, cv::noArray(), CV_32FC3);
        cv::multiply(resize_img, cv::Scalar(norm_vals[0], norm_vals[1], norm_vals[2]), resize_img, 1.0, CV_32FC3);
      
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

            if (inferEngine.isInputTensor(i)) {
                std::vector<float> inputData(inferEngine.ioTensorInfo_[i].elementCount);
                hwc2chw(inputData, resize_img, inferEngine.ioTensorInfo_[i].bytesPerComponent);
                if ((sizeof(float)*inputData.size()) != static_cast<size_t>(tensorSize)) {
                    std::cerr << "输入数据大小与张量大小不匹配: " << tensorSize << " vs " << inputData.size() << std::endl;
                    cudaStreamDestroy(stream);
                    return -1;
                }
                cudaStatus = cudaMemcpy(deviceBuffer, inputData.data(), tensorSize, cudaMemcpyHostToDevice);
                if (cudaStatus != cudaSuccess) {
                    std::cerr << "拷贝输入数据到设备失败: " << cudaGetErrorString(cudaStatus) << std::endl;
                    cudaStreamDestroy(stream);
                    return -1;
                }
            } else {
                void* hostBuffer = malloc(tensorSize);
                if (hostBuffer == nullptr) {
                    std::cerr << "分配主机内存失败" << std::endl;
                    cudaStreamDestroy(stream);
                    return -1;
                }
                hostMemoryMap[i] = hostBuffer;
            }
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
            hostMemoryMap_info_.emplace_back(inferEngine.engine_, index, hostBuffer);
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
        std::vector<BoxInfo> results;
        detector.detect(ori_image, results, true, hostMemoryMap_info_);
        hostMemoryMap_info_.clear();
        duration = (GetCurrentUS()-start) / 1000.0;
        std::cout<<"postpro time is:"<<duration<<std::endl;

        int start_index = img.find_last_of('/');
        std::string save_path = cv::String("./result") + "/" + img.substr(start_index + 1);
        draw_bboxes(ori_image, results, save_path);
        // 释放显存
        for (auto buffer : deviceBuffers) {
            if (buffer != nullptr) {
                cudaFree(buffer);
            }
        }
    }

    // 销毁 CUDA 流
    cudaStreamDestroy(stream);
    return 0;
}
