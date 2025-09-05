#ifndef OC_SORT_CPP_OCSORT_HPP
#define OC_SORT_CPP_OCSORT_HPP
#include "KalmanBoxTracker.hpp"
#include "Association.hpp"
#include "lapjv.hpp"
#include <functional>
#include <unordered_map>
#include <opencv2/opencv.hpp>
#include "picodet.h"

namespace ocsort {
    /**
     * @brief 将id号和随机颜色配对,默认200组
     * @param nums 多少组颜色
     * @return unordered_map 配对字典
     */
    std::unordered_map<int, cv::Scalar> GenerateColorMap(int nums=200);

    class OCSort {
    public:
        OCSort(float det_thresh_, int max_age_ = 30, int min_hits_ = 3, float iou_threshold_ = 0.3,
               int delta_t_ = 3, std::string asso_func_ = "iou", float inertia_ = 0.2, bool use_byte_ = false);
        /**
         * @brief 跟踪算法OCSort的更新
         * @param dets 格式为(x1,y1,x2,y2,confidence,class)的二维检测框
         * @return 格式为(x1,y1,x2,y2,ID,class,confidence)的二维跟踪框,没有检测到目标时,会返回[0,7]
         */
        std::vector<Eigen::RowVectorXf> update(Eigen::MatrixXf dets, std::vector<std::vector<int>> &tmp_pre);

    public:
        float det_thresh; //检测框置信度
        int max_age;
        int min_hits;
        float iou_threshold;
        int delta_t;
        std::function<Eigen::MatrixXf(const Eigen::MatrixXf&, const Eigen::MatrixXf&)> asso_func;
        float inertia; //OCM的权重
        bool use_byte;
        std::vector<KalmanBoxTracker> trackers;
        int frame_count;
    };
    void processFrame(const cv::Mat &frame, std::vector<BoxInfo> &output, ocsort::OCSort &tracker, std::unordered_map<int, cv::Scalar> &color, int id);
}// namespace ocsort
#endif//OC_SORT_CPP_OCSORT_HPP