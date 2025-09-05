import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # This is needed to initialize CUDA driver
import torch
import cv2 as cv

# 创建logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)  # 创建 TensorRT 日志记录器
# 从文件加载已训练的 TensorRT 引擎
engine_path = "/media/Work/jl/Project/Trace_Project/deploy/tensorrt/model_zoo/trtexec_picodet_l_416_finetune_post.engine"  # 这里是你存储模型的路径
with open(engine_path, "rb") as f:
    engine_data = f.read()

# 创建 TensorRT runtime
runtime = trt.Runtime(TRT_LOGGER)
engine = runtime.deserialize_cuda_engine(engine_data)

# 2. 使用 TensorRT 将 ONNX 模型转换为 TensorRT 引擎
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)  # 创建 TensorRT 日志记录器
 
# 3. 加载 TensorRT 引擎并进行推理
def allocate_buffers(engine):
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()  # 创建 CUDA 流
 
    for binding in engine:
        size = trt.volume(engine.get_tensor_shape(binding)) # 计算绑定形状的体积
        dtype = trt.nptype(engine.get_tensor_dtype(binding))  # 获取绑定数据类型
        host_mem = cuda.pagelocked_empty(size, dtype)  # 分配页锁定内存
        dev_mem = cuda.mem_alloc(host_mem.nbytes)  # 分配设备内存
        bindings.append(int(dev_mem))
        if engine.get_tensor_mode(binding)==trt.tensorrt.TensorIOMode.INPUT:
            inputs.append((host_mem, dev_mem))  # 添加输入绑定
        elif engine.get_tensor_mode(binding)==trt.tensorrt.TensorIOMode.OUTPUT:
            outputs.append((host_mem, dev_mem))  # 添加输出绑定
    return inputs, outputs, bindings, stream
 
inputs, outputs, bindings, stream = allocate_buffers(engine)  # 分配缓冲区
context = engine.create_execution_context()  # 创建执行上下文
 
# 4. 推理函数
def infer(context, bindings, inputs, outputs, stream):
    [cuda.memcpy_htod_async(inp[1], inp[0], stream) for inp in inputs]  # 将输入数据从主机复制到设备
    context.execute_v2(bindings=bindings) 
    [cuda.memcpy_dtoh_async(out[0], out[1], stream) for out in outputs]  # 将输出数据从设备复制到主机
    stream.synchronize()  # 同步流
    return [out[0] for out in outputs]
 
# 5. 准备输入数据并进行推理
mean_vals = np.array([123.675, 116.28, 103.53])
norm_vals = np.array([0.017125, 0.017507, 0.017429])
img = cv.imread("/media/Work/jl/Project/Trace_Project/deploy/test_data/test_img/0.png", cv.IMREAD_UNCHANGED)
resize_img = cv.resize(img, (416,416), cv.INTER_CUBIC)
resize_img = cv.cvtColor(resize_img, cv.COLOR_BGR2RGB)
resize_img = (np.array(resize_img)-mean_vals) * norm_vals 
# input_data = np.random.random_sample((1, 3, 416, 416)).astype(np.float32)  # 创建随机输入数据
input_data = np.transpose(resize_img, [2,0,1]).astype(np.float32)
input_data = np.expand_dims(input_data, 0)
np.copyto(inputs[0][0], input_data.ravel())  # 将输入数据复制到输入缓冲区
 
trt_outputs = infer(context, bindings=bindings, inputs=inputs, outputs=outputs, stream=stream)  # 进行推理
print(trt_outputs)  # 打印推理结果