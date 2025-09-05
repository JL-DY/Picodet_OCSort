#ifndef TRT_UNIT_CPP_HPP
#define TRT_UNIT_CPP_HPP
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <iostream>
#include <fstream>

namespace trt{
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
        
        void log(Severity severity, const char* msg) noexcept override;
    };

    /**
     * @brief 获取张量数据类型对应的字节数
     * @param dtype 数据类型
     * @return int 字节数
     */
    int getTensorBytesPerComponent(nvinfer1::DataType dtype);

    /**
     * @brief 输入输出张量信息结构体
     */
    struct IOTensorInfo {
        /**
         * @brief 构造函数，初始化张量信息
         * @param engine TensorRT 引擎指针
         * @param index 张量索引
         * @param bs batch_size
         */
        IOTensorInfo(nvinfer1::ICudaEngine* engine, int index, int bs);

        int tensorIndex;                 ///< 张量索引
        std::string tensorName;          ///< 张量名称
        nvinfer1::TensorIOMode ioMode;   ///< 输入或输出模式
        nvinfer1::Dims tensorDims;       ///< 张量维度
        nvinfer1::TensorFormat format;   ///< 张量格式
        nvinfer1::DataType dataType;     ///< 数据类型
        int32_t bytesPerComponent;       ///< 每个组件的字节数
        int32_t elementCount;            ///< 元素总数
        int32_t batch_size;
    };

    class TRTInferenceEngine {
    public:
        /**
         * @brief 构造函数，初始化推理引擎
         * @param serializedEngineModel 序列化的 Engine 模型数据指针
         * @param modelSize 模型数据大小
         * @param bs batch_size
         */
        TRTInferenceEngine(const void* serializedEngineModel, size_t modelSize, int bs);

        /**
         * @brief 析构函数，释放资源
         */
        ~TRTInferenceEngine();

        /**
         * @brief 获取输入输出的张量总数
         * @return int 张量数量
         */
        int getTensorCount() const;

        /**
         * @brief 获取指定索引的张量大小（字节数）
         * @param index 张量索引
         * @return int 张量大小（字节）
         */
        int getTensorSize(int index) const;

        /**
         * @brief 获取指定索引的张量元素数量
         * @param index 张量索引
         * @return int 元素数量
         */
        int getTensorElementCount(int index) const;

        /**
         * @brief 判断指定索引的张量是否为输入张量
         * @param index 张量索引
         * @return bool 是否为输入张量
         */
        bool isInputTensor(int index) const;

        /**
         * @brief 执行推理
         * @param buffers 输入和输出的设备内存指针数组
         * @param bufferCount 缓冲区数量
         * @param stream CUDA 流
         * @return int 返回状态码
         */
        int infer(nvinfer1::IExecutionContext *&context_, void** buffers, int bufferCount, cudaStream_t stream);


        /**
         * @brief 验证张量索引的合法性
         * @param index 张量索引
         */
        void validateTensorIndex(int index) const;
        Logger gLogger;
        std::vector<IOTensorInfo> ioTensorInfo_;                      ///< 输入输出张量信息
        nvinfer1::ICudaEngine* engine_ = nullptr;                     ///< TensorRT 引擎
        nvinfer1::IRuntime* runtime_ = nullptr;                       ///< TensorRT 运行时
        //nvinfer1::IExecutionContext* context_ = nullptr;              ///< 执行上下文
    };
}// namespace trt
#endif //TRT_UNIT_CPP_H