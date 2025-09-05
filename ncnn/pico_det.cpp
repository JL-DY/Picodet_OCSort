#include "picodet.h"
#include <sys/time.h> 
#include <benchmark.h>
#include <iostream>
#include <net.h>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

inline double GetCurrentUS() {
  struct timeval time;
  gettimeofday(&time, NULL);
  return 1e+6 * time.tv_sec + time.tv_usec;
}

struct object_rect {
  int x;
  int y;
  int width;
  int height;
};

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
    std::cout << bbox.x1 << ". " << bbox.y1 << ". " << bbox.x2 << ". "
              << bbox.y2 << ". " << std::endl;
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
  std::cout << "Result save in: " << save_path << std::endl;

}

void draw_bboxes(const cv::Mat &im, const std::vector<BoxInfo> &bboxes,
                 cv::VideoWriter &writer) {
  static const char *class_names[] = {"person"};

  cv::Mat image = im.clone();
  int src_w = image.cols;
  int src_h = image.rows;
  int thickness = 2;
  auto colormap = GenerateColorMap(sizeof(class_names));

  for (size_t i = 0; i < bboxes.size(); i++) {
    const BoxInfo &bbox = bboxes[i];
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
  writer.write(image);
}

int image_demo(PicoDet &detector, const char *imagepath,
               int has_postprocess = 0, int threads=4) {
  const char* postfix = imagepath + (std::string(imagepath).size()-4);
  std::cout << postfix << std::endl;
  if(std::string(postfix)==".mp4"){
    int count=0;

    cv::VideoCapture capture(imagepath);
 
    if (!capture.isOpened()) {
        std::cerr << "Error: Could not open video file!" << std::endl;
        return -1;
    } 

    int frame_width = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = capture.get(cv::CAP_PROP_FPS);
    std::cout << frame_width << "," << frame_height << "," << fps << std::endl;
    cv::VideoWriter writer;
    writer.open("../../../test_data/output_vi.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 20, cv::Size(frame_width, frame_height));
    if (!writer.isOpened()) {
        std::cerr << "Error: Could not open output video file for writing!" << std::endl;
        return -1;
    }
    cv::Mat frame;
    auto start = GetCurrentUS();
    float duration = 0.0;
    while (true) {
        std::vector<BoxInfo> output;
        capture>>frame;
        
        if (!capture.read(frame)) {
            std::cout << " blank frame grabbed\n";
            break;
        }
        if(frame.empty())break;

        start = GetCurrentUS();
        //获取检测器结果
        detector.detect(frame, output, has_postprocess, threads);
        duration = (GetCurrentUS()-start) / 1000.0;
        std::cout<<"duration time is:"<<duration<<std::endl;

        //保存视频或图片
        draw_bboxes(frame, output, writer);
    }
  }
  else{
    std::vector<cv::String> filenames;
    cv::glob(imagepath, filenames, false);
    bool is_postprocess = has_postprocess > 0 ? true : false;
    for (auto img_name : filenames) {
      cv::Mat image = cv::imread(img_name, cv::IMREAD_COLOR);
      if (image.empty()) {
        fprintf(stderr, "cv::imread %s failed\n", img_name.c_str());
        return -1;
      }
      std::vector<BoxInfo> results;
      detector.detect(image, results, is_postprocess, threads);
      std::cout << "detect done." << std::endl;

      // std::string save_path = img_name;
      int start_index = img_name.find_last_of('/');
      std::string save_path = cv::String("./result") + "/" + img_name.substr(start_index + 1);
      draw_bboxes(image, results, save_path);
    }
  }
  return 0;
}

int benchmark(PicoDet &detector, int width, int height,
              int has_postprocess = 0, int threads=4) {
  int loop_num = 100;
  int warm_up = 8;

  double time_min = DBL_MAX;
  double time_max = -DBL_MAX;
  double time_avg = 0;
  cv::Mat image(width, height, CV_8UC3, cv::Scalar(1, 1, 1));
  bool is_postprocess = has_postprocess > 0 ? true : false;
  for (int i = 0; i < warm_up + loop_num; i++) {
    double start = ncnn::get_current_time();
    std::vector<BoxInfo> results;
    detector.detect(image, results, is_postprocess, threads);
    double end = ncnn::get_current_time();

    double time = end - start;
    if (i >= warm_up) {
      time_min = (std::min)(time_min, time);
      time_max = (std::max)(time_max, time);
      time_avg += time;
    }
  }
  time_avg /= loop_num;
  fprintf(stderr, "%20s  min = %7.2f  max = %7.2f  avg = %7.2f\n", "picodet",
          time_min, time_max, time_avg);
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 10) {
    std::cout << "please input:\n"
              << "benchmark?\n"
              << "model_param\n"
              << "model_bin\n"
              << "width and height\n"
              << "img or video path\n"
              << "has_postprocess?\n"
              << "num_threads\n"
              << "use_gpu?\n"
              << "fp16\n"
              << std::endl;
    return -1;
  }
  int mode = atoi(argv[1]);
  char *param_model_path = argv[2];
  char *bin_model_path = argv[3];
  int height = atoi(argv[4]);
  int width = atoi(argv[4]);
  const char *images = argv[5];
  bool use_gpu = atoi(argv[8]) ? true : false;
  bool fp16 = atoi(argv[9]) ? true : false;

  PicoDet detector = PicoDet(param_model_path, bin_model_path, width, height, use_gpu, 0.5, 0.6, atoi(argv[7]), fp16);
  if (mode == 1) {
    benchmark(detector, width, height, atoi(argv[6]), atoi(argv[7]));
  } else {
    image_demo(detector, images, atoi(argv[6]), atoi(argv[7]));
  }
}
