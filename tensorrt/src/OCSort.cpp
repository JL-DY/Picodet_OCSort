#include "../include/OCSort.hpp"
#include "iomanip"
#include <utility>

namespace ocsort {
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
    
    template<typename Matrix>
    std::ostream& operator<<(std::ostream& os, const std::vector<Matrix>& v) {
        os << "{";
        for (auto it = v.begin(); it != v.end(); ++it) {
            os << "(" << *it << ")\n";
            if (it != v.end() - 1) os << ",";
        }
        os << "}\n";
        return os;
    }

    void processFrame(const cv::Mat &frame, std::vector<BoxInfo> &output, ocsort::OCSort &tracker, std::unordered_map<int, cv::Scalar> &color, int id) {
        static const char *class_names[] = {"person"}; //暂留,如果要标记出类别的话
        std::vector<std::vector<float>> data;
        /*
        临时用来保存检测和测试图像的代码
        */
        static int frame_counts = 0;
        cv::Mat new_frame = frame.clone();
        /*
        代码截止，下面还有一点儿
        */
        for (int i = 0; i < output.size(); ++i) {
            std::vector<float> row;
    
            row.push_back(output[i].x1);
            row.push_back(output[i].y1);
            row.push_back(output[i].x2);
            row.push_back(output[i].y2);
            row.push_back(output[i].score);
            row.push_back(output[i].label);
    
            data.push_back(row);

            cv::putText(new_frame, cv::format("%.2f",output[i].score), cv::Point(output[i].x1, output[i].y1 -  5), 0, 0.5, color[i%200], 2, cv::LINE_AA);
            cv::rectangle(new_frame, cv::Rect(output[i].x1, output[i].y1, output[i].x2 - output[i].x1 + 1, output[i].y2 - output[i].y1 + 1), color[i%200], 3);
        }
        cv::String save_name = "/media/Work/jl/Project/Trace_Project/deploy/test_data/tmp/det_picture/" + std::to_string(frame_counts) + ".bmp"; 
        cv::imwrite(save_name, new_frame);
        std::vector<std::vector<int>> tmp_predict;
        if (!data.empty()) {
            std::vector<Eigen::RowVectorXf> res = tracker.update(ocsort::Vector2Matrix(data), tmp_predict);
    
            for (auto j : res) {
                int ID = int(j[4]);
                int Class = int(j[5]);
                float conf = j[6];

                cv::putText(frame, cv::format("ID:%d", ID), cv::Point(j[0], j[1] -  5), 0, 0.5, color[ID%200], 2, cv::LINE_AA);
                cv::rectangle(frame, cv::Rect(j[0], j[1], j[2] - j[0] + 1, j[3] - j[1] + 1), color[ID%200], 3);
            }
            for(auto j:tmp_predict){
                cv::putText(frame, cv::format("p:%d", j[4]+1), cv::Point(j[2]-15, j[1] -  5), 0, 0.5, cv::Scalar(0,0,0), 2, cv::LINE_AA);
                cv::rectangle(frame, cv::Rect(j[0], j[1], j[2] - j[0] + 1, j[3] - j[1] + 1), cv::Scalar(0,0,0), 3);
            }
            tmp_predict.clear();
            save_name = "/media/Work/jl/Project/Trace_Project/deploy/test_data/tmp/trk_picture/" + std::to_string(frame_counts) + ".bmp"; 
            frame_counts += 1;
            cv::imwrite(save_name, frame);
            data.clear();
        }
    }

    OCSort::OCSort(float det_thresh_, int max_age_, int min_hits_, float iou_threshold_, int delta_t_, std::string asso_func_, float inertia_, bool use_byte_) {
        max_age = max_age_;
        min_hits = min_hits_;
        iou_threshold = iou_threshold_;
        trackers.clear();
        frame_count = 0;
        det_thresh = det_thresh_;
        delta_t = delta_t_;
        std::unordered_map<std::string, std::function<Eigen::MatrixXf(const Eigen::MatrixXf&, const Eigen::MatrixXf&)>> ASSO_FUNCS{
            {"iou", iou_batch},
            { "giou", giou_batch }};
    
        std::function<Eigen::MatrixXf(const Eigen::MatrixXf&, const Eigen::MatrixXf&)> asso_func = ASSO_FUNCS[asso_func_];
        inertia = inertia_;
        use_byte = use_byte_;
        KalmanBoxTracker::count = 0;
    }
    std::ostream& precision(std::ostream& os) {
        os << std::fixed << std::setprecision(2);
        return os;
    }
   
    std::vector<Eigen::RowVectorXf> OCSort::update(Eigen::MatrixXf dets, std::vector<std::vector<int>> &tmp_pre) {
        frame_count += 1;
        /*下面这些都是临时变量*/
        //Eigen::Matrix<float, Eigen::Dynamic, 4> xyxys = dets.leftCols(4);
        Eigen::Matrix<float, 1, Eigen::Dynamic> confs = dets.col(4); //检测框的scores
        //Eigen::Matrix<float, 1, Eigen::Dynamic> clss = dets.col(5);
        Eigen::MatrixXf output_results = dets;
        auto inds_low = confs.array() > 0.1;
        auto inds_high = confs.array() < det_thresh;
        auto inds_second = inds_low && inds_high;
        Eigen::Matrix<float, Eigen::Dynamic, 6> dets_second;
        Eigen::Matrix<bool, 1, Eigen::Dynamic> remain_inds = (confs.array() > det_thresh);
        Eigen::Matrix<float, Eigen::Dynamic, 6> dets_first;
        for (int i = 0; i < output_results.rows(); i++) {
            if (true == inds_second(i)) {
                dets_second.conservativeResize(dets_second.rows() + 1, Eigen::NoChange);
                dets_second.row(dets_second.rows() - 1) = output_results.row(i);
            }
            if (true == remain_inds(i)) {
                dets_first.conservativeResize(dets_first.rows() + 1, Eigen::NoChange);
                dets_first.row(dets_first.rows() - 1) = output_results.row(i);
            }
        }
        Eigen::MatrixXf trks = Eigen::MatrixXf::Zero(trackers.size(), 5);
        std::vector<int> to_del;
        std::vector<Eigen::RowVectorXf> ret;
        for (int i = 0; i < trks.rows(); i++) {
            std::cout << "oc_x:" << trackers[i].kf->x << std::endl;
            Eigen::RowVectorXf pos = trackers[i].predict();
            trks.row(i) << pos(0), pos(1), pos(2), pos(3), 0;
            std::vector<int> tmp_tmp = {int(pos(0)), int(pos(1)), int(pos(2)), int(pos(3)), trackers[i].id};
            tmp_pre.emplace_back(tmp_tmp); //临时添加
        }
        Eigen::MatrixXf velocities = Eigen::MatrixXf::Zero(trackers.size(), 2);
        Eigen::MatrixXf last_boxes = Eigen::MatrixXf::Zero(trackers.size(), 5);
        Eigen::MatrixXf k_observations = Eigen::MatrixXf::Zero(trackers.size(), 5);
        for (int i = 0; i < trackers.size(); i++) {
            velocities.row(i) = trackers[i].velocity;
            last_boxes.row(i) = trackers[i].last_observation;
            k_observations.row(i) = k_previous_obs(trackers[i].observations, trackers[i].age, delta_t);
        }

        //step1 高分检测框和trks的预测值进行匹配
        std::vector<Eigen::Matrix<int, 1, 2>> matched;
        std::vector<int> unmatched_dets;
        std::vector<int> unmatched_trks;
        auto result = associate(dets_first, trks, iou_threshold, velocities, k_observations, inertia);
        matched = std::get<0>(result);
        unmatched_dets = std::get<1>(result);
        unmatched_trks = std::get<2>(result);
        for (auto m : matched) {
            Eigen::Matrix<float, 5, 1> tmp_bbox;
            tmp_bbox = dets_first.block<1, 5>(m(0), 0);
            trackers[m(1)].update(&(tmp_bbox), dets_first(m(0), 5));
        }

        //加入bytetrack过程 低分检测框和trks剩下的框进行匹配
        if (true == use_byte && dets_second.rows() > 0 && unmatched_trks.size() > 0) {
            Eigen::MatrixXf u_trks(unmatched_trks.size(), trks.cols());
            int index_for_u_trks = 0;
            for (auto i : unmatched_trks) {
                u_trks.row(index_for_u_trks++) = trks.row(i);
            }
            Eigen::MatrixXf iou_left = iou_batch(dets_second, u_trks);
            if (iou_left.maxCoeff() > iou_threshold) {
                std::vector<std::vector<float>> iou_matrix(iou_left.rows(), std::vector<float>(iou_left.cols()));
                for (int i = 0; i < iou_left.rows(); i++) {
                    for (int j = 0; j < iou_left.cols(); j++) {
                        iou_matrix[i][j] = -iou_left(i, j); 
                    }
                }
                std::vector<int> rowsol, colsol;
                float MIN_cost = execLapjv(iou_matrix, rowsol, colsol, true, 0.01, true);
                std::vector<std::vector<int>> matched_indices;
                for (int i = 0; i < rowsol.size(); i++) {
                    if (rowsol.at(i) >= 0) {
                        matched_indices.push_back({ colsol.at(rowsol.at(i)), rowsol.at(i) });
                    }
                }

                std::vector<int> to_remove_trk_indices; //需要从unmatched_trks中移除的trks索引
                for (auto m : matched_indices) {
                    int det_ind = m[0];
                    int trk_ind = unmatched_trks[m[1]];
                    if (iou_left(m[0], m[1]) < iou_threshold) continue;

                    Eigen::Matrix<float, 5, 1> tmp_box;
                    tmp_box = dets_second.block<1, 5>(det_ind, 0);
                    trackers[trk_ind].update(&tmp_box, dets_second(det_ind, 5));
                    to_remove_trk_indices.push_back(trk_ind);
                }
                std::vector<int> tmp_res1(unmatched_trks.size());
                sort(unmatched_trks.begin(), unmatched_trks.end());              
                sort(to_remove_trk_indices.begin(), to_remove_trk_indices.end());
                auto end1 = set_difference(unmatched_trks.begin(), unmatched_trks.end(),
                    to_remove_trk_indices.begin(), to_remove_trk_indices.end(),
                    tmp_res1.begin());
                tmp_res1.resize(end1 - tmp_res1.begin());
                unmatched_trks = tmp_res1;
            }
        }

        // step2 高分检测框中未匹配到的框和未匹配的跟踪框(使用该跟踪框最后检测到的检测框)进行复匹配(这一步有点脱裤子放屁的感觉?)
        if (unmatched_dets.size() > 0 && unmatched_trks.size() > 0) {
            Eigen::MatrixXf left_dets(unmatched_dets.size(), 6);
            int inx_for_dets = 0;
            for (auto i : unmatched_dets) {
                left_dets.row(inx_for_dets++) = dets_first.row(i);
            }
            Eigen::MatrixXf left_trks(unmatched_trks.size(), last_boxes.cols());
            int indx_for_trk = 0;
            for (auto i : unmatched_trks) {
                left_trks.row(indx_for_trk++) = last_boxes.row(i);
            }
            Eigen::MatrixXf iou_left = giou_batch(left_dets, left_trks);
            if (iou_left.maxCoeff() > iou_threshold) {
                std::vector<std::vector<float>> iou_matrix(iou_left.rows(), std::vector<float>(iou_left.cols()));
                for (int i = 0; i < iou_left.rows(); i++) {
                    for (int j = 0; j < iou_left.cols(); j++) {
                        iou_matrix[i][j] = -iou_left(i, j);
                    }
                }
                std::vector<int> rowsol, colsol;
                float MIN_cost = execLapjv(iou_matrix, rowsol, colsol, true, 0.01, true);
                std::vector<std::vector<int>> rematched_indices;
                for (int i = 0; i < rowsol.size(); i++) {
                    if (rowsol.at(i) >= 0) {
                        rematched_indices.push_back({ colsol.at(rowsol.at(i)), rowsol.at(i) });
                    }
                }
                std::vector<int> to_remove_det_indices;
                std::vector<int> to_remove_trk_indices;
                for (auto i : rematched_indices) {
                    int det_ind = unmatched_dets[i.at(0)];
                    int trk_ind = unmatched_trks[i.at(1)];
                    if (iou_left(i.at(0), i.at(1)) < iou_threshold) {
                        continue;
                    }
                    Eigen::Matrix<float, 5, 1> tmp_bbox;
                    tmp_bbox = dets_first.block<1, 5>(det_ind, 0);
                    trackers.at(trk_ind).update(&tmp_bbox, dets_first(det_ind, 5));
                    to_remove_det_indices.push_back(det_ind);
                    to_remove_trk_indices.push_back(trk_ind);
                }
                std::vector<int> tmp_res(unmatched_dets.size());
                sort(unmatched_dets.begin(), unmatched_dets.end());              
                sort(to_remove_det_indices.begin(), to_remove_det_indices.end());
                auto end = set_difference(unmatched_dets.begin(), unmatched_dets.end(),
                    to_remove_det_indices.begin(), to_remove_det_indices.end(),
                    tmp_res.begin());
                tmp_res.resize(end - tmp_res.begin());
                unmatched_dets = tmp_res;
                std::vector<int> tmp_res1(unmatched_trks.size());
                sort(unmatched_trks.begin(), unmatched_trks.end());              
                sort(to_remove_trk_indices.begin(), to_remove_trk_indices.end());
                auto end1 = set_difference(unmatched_trks.begin(), unmatched_trks.end(),
                    to_remove_trk_indices.begin(), to_remove_trk_indices.end(),
                    tmp_res1.begin());
                tmp_res1.resize(end1 - tmp_res1.begin());
                unmatched_trks = tmp_res1;
            }
        }

        //对还没有匹配到的trks,用之前的参数进行KF更新轨迹框
        for (auto m : unmatched_trks) {
            trackers.at(m).update(nullptr, 0);
        }
        //step3 为不匹配的检测框创建和初始化新的跟踪器
        for (int i : unmatched_dets) {
            Eigen::RowVectorXf tmp_bbox = dets_first.block(i, 0, 1, 5);
            int cls_ = int(dets(i, 5));
            KalmanBoxTracker trk = KalmanBoxTracker(tmp_bbox, cls_, delta_t);
            trackers.push_back(trk);
        }
        int tmp_i = trackers.size();
        for (int i = trackers.size() - 1; i >= 0; i--) {
            Eigen::Matrix<float, 1, 4> d;
            int last_observation_sum = trackers.at(i).last_observation.sum();
            if (last_observation_sum < 0) {
                d = trackers.at(i).get_state();
            }
            else {
                d = trackers.at(i).last_observation.block(0, 0, 1, 4);
            }
            if (trackers.at(i).time_since_update < 1 && ((trackers.at(i).hit_streak >= min_hits) | (frame_count <= min_hits))) {
                Eigen::RowVectorXf tracking_res(7);
                tracking_res << d(0), d(1), d(2), d(3), trackers.at(i).id + 1, trackers.at(i).cls, trackers.at(i).conf;
                ret.push_back(tracking_res);
            }
            if (trackers.at(i).time_since_update > max_age) {
                trackers.erase(trackers.begin() + i);
            }
        }
        return ret;
    }
}// namespace ocsort