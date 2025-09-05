#ifndef PICODET_H
#define PICODET_H

#include <net.h>
#include <opencv2/core/core.hpp>

typedef struct NonPostProcessHeadInfo {
  std::string cls_layer;
  std::string dis_layer;
  int stride;
} NonPostProcessHeadInfo;

typedef struct BoxInfo {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int label;
} BoxInfo;

class PicoDet {
public:
  PicoDet(const char *param, const char *bin, int input_width, int input_hight,
          bool useGPU, float score_threshold_, float nms_threshold_, int threads, bool fp16);

  ~PicoDet();

  static PicoDet *detector;
  ncnn::Net *Net;
  static bool hasGPU;

  int detect(cv::Mat image, std::vector<BoxInfo> &result_list,
             bool has_postprocess, int threads);

private:
  void preprocess(cv::Mat &image, ncnn::Mat &in);
  void decode_infer(ncnn::Mat &cls_pred, ncnn::Mat &dis_pred, int stride,
                    float threshold,
                    std::vector<std::vector<BoxInfo>> &results);
  BoxInfo disPred2Bbox(const float *&dfl_det, int label, float score, int x,
                       int y, int stride);
  static void nms(std::vector<BoxInfo> &result, float nms_threshold);
  void nms_boxes(ncnn::Mat &cls_pred, ncnn::Mat &dis_pred,
                 float score_threshold,
                 std::vector<std::vector<BoxInfo>> &result_list);

  int image_w;
  int image_h;
  int in_w = 416;
  int in_h = 416;
  int num_class = 1;
  int reg_max = 7;

  float score_threshold;
  float nms_threshold;

  std::vector<float> bbox_output_data_;
  std::vector<float> class_output_data_;

  // dis_pred|cls_pred
  std::vector<std::string> nms_heads_info{"save_infer_model/scale_0.tmp_0", "save_infer_model/scale_1.tmp_0"}; //如果有导出后处理的话，这里需要更改
  // If not export post-process, will use non_postprocess_heads_info
  std::vector<NonPostProcessHeadInfo> non_postprocess_heads_info{  //如果没有导出后处理的话，则是这里需要更改
      // cls_pred|dis_pred|stride
      {"save_infer_model/scale_0.tmp_0", "save_infer_model/scale_4.tmp_0", 8},
      {"save_infer_model/scale_1.tmp_0", "save_infer_model/scale_5.tmp_0", 16},
      {"save_infer_model/scale_2.tmp_0", "save_infer_model/scale_6.tmp_0", 32},
      {"save_infer_model/scale_3.tmp_0", "save_infer_model/scale_7.tmp_0", 64},
  };
};

#endif
