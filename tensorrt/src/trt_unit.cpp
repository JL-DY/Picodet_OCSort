#include "trt_unit.h"

namespace trt{

    void Logger::log(Severity severity, const char* msg)noexcept {
        // 只记录警告及以上级别的日志
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
    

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


    IOTensorInfo::IOTensorInfo(nvinfer1::ICudaEngine* engine, int index, int bs) {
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
        if(tensorDims.d[0] < 0){
            elementCount = bs;
            batch_size = bs;
            tensorDims.d[0] = bs;
        }
        else{
           elementCount = 1; 
           batch_size = tensorDims.d[0];
        }
        for (int j = 1; j < tensorDims.nbDims; ++j) {
            elementCount *= tensorDims.d[j];
        }
    }

    std::ostream& operator<<(std::ostream& os, const IOTensorInfo& obj) {
        os << (obj.ioMode == nvinfer1::TensorIOMode::kINPUT ? "Input" : "Output") << " " << obj.tensorIndex
        << ": Name: " << obj.tensorName
        << ", Format: " << static_cast<int32_t>(obj.format)
        << ", DataType: " << static_cast<int32_t>(obj.dataType)
        << ", BytesPerComponent: " << obj.bytesPerComponent
        << ", ElementCount: " << obj.elementCount
        << ", Dimensions: (" << obj.batch_size;
        for (int j = 1; j < obj.tensorDims.nbDims; ++j) {
            if (j < obj.tensorDims.nbDims) {
                os << ", ";
            }
            os << obj.tensorDims.d[j];
        }
        os << ")";
        return os;
    };

    // trt内日志器实例
    //static Logger gLogger;
    
    TRTInferenceEngine::TRTInferenceEngine(const void* serializedEngineModel, size_t modelSize, int bs) {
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
        
        // context_ = engine_->createExecutionContext();
        // if (context_ == nullptr) {
        //     throw std::runtime_error("创建执行上下文失败");
        // }
        
        //获取输入输出张量的个数,并将相应的信息保存在vector<结构体>中
        int numBindings = engine_->getNbIOTensors();
        for (int i = 0; i < numBindings; ++i) {
            ioTensorInfo_.emplace_back(engine_, i, bs);
        }

        //输出每个输入输出的信息
        for (const auto& info : ioTensorInfo_) {
            std::cout << info << std::endl;
        }
    }

    TRTInferenceEngine::~TRTInferenceEngine(){
        // if (context_) delete context_;
        if (engine_) delete engine_;
        if (runtime_) delete runtime_;
    }

     
    int TRTInferenceEngine::getTensorCount() const{
        return static_cast<int>(ioTensorInfo_.size());
    }

  
    int TRTInferenceEngine::getTensorSize(int index) const{
        validateTensorIndex(index);
        return ioTensorInfo_[index].bytesPerComponent * ioTensorInfo_[index].elementCount;
    }

    int TRTInferenceEngine::getTensorElementCount(int index) const{
        validateTensorIndex(index);
        return ioTensorInfo_[index].elementCount;
    }

    bool TRTInferenceEngine::isInputTensor(int index) const{
        validateTensorIndex(index);
        return ioTensorInfo_[index].ioMode == nvinfer1::TensorIOMode::kINPUT;
    }

    int TRTInferenceEngine::infer(nvinfer1::IExecutionContext *&context_, void** buffers, int bufferCount, cudaStream_t stream) {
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
            //动态维度时需指定输入尺寸
            // if(isInputTensor(i)){
            //     nvinfer1::Dims input_dim=ioTensorInfo_[i].tensorDims;
            //     context_->setInputShape(ioTensorInfo_[i].tensorName.c_str(), input_dim);
            // }
        }

        bool status = context_->enqueueV3(stream);
        if (!status) {
            std::cerr << "推理执行失败" << std::endl;
            return -1;
        }
        return 0;
    }

    void TRTInferenceEngine::validateTensorIndex(int index) const {
        if (index < 0 || index >= static_cast<int>(ioTensorInfo_.size())) {
            throw std::out_of_range("张量索引超出范围");
        }
    }
}
