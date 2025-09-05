#include "picodet.h"
#include "OCSort.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <sys/time.h> 
#include <string>
#include <fstream>
#include <thread>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/videoio.hpp>

std::mutex dataMutex;

inline double GetCurrentUS() {
  struct timeval time;
  gettimeofday(&time, NULL);
  return 1e+6 * time.tv_sec + time.tv_usec;
}


std::unordered_map<int, cv::Scalar> GenerateColorMap(int nums) {
   std::unordered_map<int, cv::Scalar> colormap;
  for (int i = 0; i < nums; i++) {
    int r = std::rand() % 256; 
    int g = std::rand() % 256;  
    int b = std::rand() % 256;
      colormap[i] = cv::Scalar(r,g,b);
    }
    return colormap;
  }


/***
将浮点数vector转为Eigen格式
返回 Eigen::Matrix<float, Eigen::Dynamic, 6>
***/
Eigen::Matrix<float, Eigen::Dynamic, 6> Vector2Matrix(std::vector<std::vector<float>> data) {
    Eigen::Matrix<float, Eigen::Dynamic, 6> matrix(data.size(), data[0].size());
    for (int i = 0; i < data.size(); ++i) {
        for (int j = 0; j < data[0].size(); ++j) {
            matrix(i, j) = data[i][j];
        }
    }
    return matrix;
}

template<typename AnyCls>
std::ostream& operator<<(std::ostream& os, const std::vector<AnyCls>& v) {
    os << "{";
    for (auto it = v.begin(); it != v.end(); ++it) {
        os << "(" << *it << ")";
        if (it != v.end() - 1) os << ", ";
    }
    os << "}";
    return os;
}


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
        std::vector<Eigen::RowVectorXf> res = tracker.update(Vector2Matrix(data));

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


int Detector_Tracker(PicoDet &detector, ocsort::OCSort &tracker, const char* vi_path) {
    
    int count=0;
    
    cv::VideoCapture capture(vi_path);
 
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
    std::unordered_map<int, cv::Scalar> color = GenerateColorMap(200);
    auto start = GetCurrentUS();
    float duration = 0.0;
    while (true) {
        capture>>frame;
        
        if (!capture.read(frame)) {
            std::cout << " blank frame grabbed\n";
            break;
        }
        if(frame.empty())break;
        std::vector<BoxInfo> output;
        start = GetCurrentUS();
        //获取检测器结果
        detector.detect(frame, output, 0, 2);

        //跟踪与匹配
        processFrame(frame, output, tracker, color);
        duration = (GetCurrentUS()-start) / 1000.0;
        std::cout<<"duration time is:"<<duration<<std::endl;
        //保存视频或图片
        // cv::String tmp = cv::String("../../../result/") + std::to_string(count) + cv::String(".bmp");
        // cv::imwrite(tmp, frame);
        writer.write(frame);
        count += 1;
        std::cout << count << std::endl;
       
    }
    capture.release();
    std::cout << "Video processing completed and saved as output_video.mp4!" << std::endl;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 9) {
    std::cout << "please input:\n"
                << "model_param\n"
                << "model_bin\n"
                << "width and height\n"
                << "video_path\n"
                << "num_threads\n"
                << "use_gpu?\n"
                << "fp16\n"
                << "use_byte?"
                << std::endl;
    return -1;
    }
    char *param_model_path = argv[1];
    char *bin_model_path = argv[2];
    int height = atoi(argv[3]);
    int width = atoi(argv[3]);
    const char *video = argv[4];
    bool use_gpu = atoi(argv[6]) ? true : false;
    bool fp16 = atoi(argv[7]) ? true : false;
    bool use_byte = atoi(argv[8]) ? true : false;

    PicoDet detector = PicoDet(param_model_path, bin_model_path, width, height, use_gpu, 0.49, 0.3, atoi(argv[5]), fp16);
    ocsort::OCSort tracker = ocsort::OCSort(0.6, 30, 3, 0.3, 3, "iou", 0.2, use_byte);

    Detector_Tracker(detector, tracker, video);

    return 0;
}
