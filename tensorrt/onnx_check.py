import cv2
import onnxruntime
import numpy as np

import numpy as np

class BoxInfo:
    def __init__(self, x1, y1, x2, y2, score):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.score = score

def nms(input_boxes, NMS_THRESH):
    # 按照score从大到小排序
    input_boxes.sort(key=lambda box: box.score, reverse=True)

    # 计算每个框的面积
    vArea = [(box.x2 - box.x1 + 1) * (box.y2 - box.y1 + 1) for box in input_boxes]

    i = 0
    while i < len(input_boxes):
        j = i + 1
        while j < len(input_boxes):
            # 计算交集区域
            xx1 = max(input_boxes[i].x1, input_boxes[j].x1)
            yy1 = max(input_boxes[i].y1, input_boxes[j].y1)
            xx2 = min(input_boxes[i].x2, input_boxes[j].x2)
            yy2 = min(input_boxes[i].y2, input_boxes[j].y2)

            # 计算交集的宽度和高度
            w = max(0, xx2 - xx1 + 1)
            h = max(0, yy2 - yy1 + 1)

            # 计算交集区域的面积
            inter = w * h

            # 计算IOU（Intersection over Union）
            ovr = inter / (vArea[i] + vArea[j] - inter)

            # 如果IOU超过阈值，删除第二个框
            if ovr >= NMS_THRESH:
                del input_boxes[j]
                del vArea[j]
            else:
                j += 1

        i += 1

    return input_boxes

mean_vals = np.array([123.675, 116.28, 103.53])
norm_vals = np.array([0.017125, 0.017507, 0.017429])
onnx_path_demo = "/media/Data/jl/track_model/picodet_l_416_finetune_post.onnx"
# onnx_path_demo = 'YOLO.onnx'
image_path = 'test_data/test_img/0.png'

image_src = cv2.imread(image_path)
resized = cv2.resize(image_src, (416, 416), interpolation=cv2.INTER_LINEAR)
img_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
img_in = np.array(img_in)
img_in = (img_in - mean_vals)*norm_vals
img_in = np.transpose(img_in, (2, 0, 1)).astype(np.float32)
img_in = np.expand_dims(img_in, axis=0)

session = onnxruntime.InferenceSession(onnx_path_demo)
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: img_in})

print(outputs[0].shape, outputs[1].shape)
dis_pred = outputs[0][0]
cls_pred = outputs[1][0]
bbox = []
for index, box in enumerate(dis_pred):
    if cls_pred[0, index] > 0.5:
        a = BoxInfo(box[0], box[1], box[2], box[3], cls_pred[0, index])
        # a = np.concatenate((box, np.expand_dims(cls_pred[0, index],0)),0)
        bbox.append(a)
input_boxes = nms(bbox, 0.3)
for index, box in enumerate(input_boxes):
    box.x1 = int(box.x1 / 416 * 1920)
    box.x2 = int(box.x2 / 416 * 1920)
    box.y1 = int(box.y1 / 416 * 1080)
    box.y2 = int(box.y2 / 416 * 1080)
    cv2.rectangle(image_src, (box.x1, box.y1), (box.x2, box.y2), (0, 0, 255), 1)
cv2.imwrite("./out.bmp", image_src)
