#include "cmdline.h"
#include "utils.h"

#include "ba_twocam.h"

#include <cassert>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/mat.hpp>
#include <spdlog/spdlog.h>
#include <boost/filesystem.hpp>
#include <opencv2/core/eigen.hpp>

#include <string>
#include <vector>
using namespace std;

int main(int argc, char *argv[])
{
    spdlog::info("Welcome to use calib_twocam calib tool!");

    cmdline::parser parser;
    parser.add<string>("left", 'l', "Source Input directory containing images + config.yaml", true, "");
    parser.add<string>("right", 'r', "Target Input directory containing images + config.yaml", true, "");
    parser.add<string>("extension", 'e', "File extension of images", false, ".png");
    parser.add<string>("output", 'o', "Output directory containing calib results", true, "");

    parser.add<string>("board-type", 't', "board type", false, "charuco", cmdline::oneof<string>("charuco", "chess"));
    parser.add<int>("board-width", 'w', "Number of inner corners on the chessboard pattern in x direction", false, 3);
    parser.add<int>("board-height", 'h', "Number of inner corners on the chessboard pattern in y direction", false, 2);
    parser.add<double>("square-size", 's', "Size of one square in mm", false, 36.0);
    parser.add<double>("marker-size", 'm', "Size of one square in mm", false, 27.0);

    parser.add("verbose", '\0', "verbose when calib");

    parser.parse_check(argc, argv);
    bool verbose = parser.exist("verbose");

    std::string source_dir = parser.get<string>("left");
    std::string target_dir = parser.get<string>("right");
    std::string output_dir = parser.get<string>("output");
    std::string fileExtension = parser.get<std::string>("extension");
    std::string outputDir = parser.get<std::string>("output");


    //
    std::vector<std::string> source_file_names = calib_twocam::utils::load_file_names(source_dir, fileExtension);
    std::vector<std::string> target_file_names = calib_twocam::utils::load_file_names(target_dir, fileExtension);
    assert(source_file_names.size() == target_file_names.size());

    // parse config
    std::string source_config_file = source_dir + "/config.yaml";
    YAML::Node source_config = YAML::LoadFile(source_config_file);
    cv::Mat source_K, source_D;
    calib_twocam::utils::parse_K(source_config, "K", source_K);
    calib_twocam::utils::parse_D(source_config, "D", source_D);
    calib_twocam::utils::log_cvmat(source_K, "source_K");
    calib_twocam::utils::log_cvmat(source_D, "source_D");

    std::string target_config_file = target_dir + "/config.yaml";
    YAML::Node target_config = YAML::LoadFile(target_config_file);
    cv::Mat target_K, target_D;
    calib_twocam::utils::parse_K(target_config, "K", target_K);
    calib_twocam::utils::parse_D(target_config, "D", target_D);
    calib_twocam::utils::log_cvmat(target_K, "target_K");
    calib_twocam::utils::log_cvmat(target_D, "target_D");

    // detect corners
    std::vector<cv::Mat> all_src_corners, all_tgt_corners;
    std::vector<cv::Mat> all_src_ids, all_tgt_ids;
    std::vector<cv::Mat> all_src_rvecs, all_tgt_rvecs;
    std::vector<cv::Mat> all_src_tvecs, all_tgt_tvecs;

    std::string board_type = parser.get<std::string>("board-type");
    cv::Size boardSize;
    boardSize.width = parser.get<int>("board-width");
    boardSize.height = parser.get<int>("board-height");
    float squareSize = parser.get<double>("square-size");
    float markerSize = parser.get<double>("marker-size");

    cv::Mat objs = calib_twocam::utils::genObjs(boardSize, squareSize);

    for(int i = 0; i < source_file_names.size(); i++) {
        //
        cv::Mat source_image = cv::imread(source_file_names[i], -1);
        cv::Mat target_image = cv::imread(target_file_names[i], -1);

        //
        bool source_bsuc = false;
        double source_rerror = 0;
        cv::Mat source_imageCopy, source_corners, source_charucoIds, source_rvec, source_tvec;
        if("charuco" == board_type){
            source_bsuc = calib_twocam::utils::detectCharucoCornersAndPose(
                boardSize, squareSize, markerSize, 
                source_image, source_K, source_D, objs, 
                source_imageCopy, source_corners, source_charucoIds, 
                source_rvec, source_tvec, source_rerror);
        }
        else if("chess" == board_type){
            source_bsuc = calib_twocam::utils::detectChessCornersAndPose(
                boardSize, source_image, 
                source_K, source_D, objs, 
                source_imageCopy, source_corners, source_rvec, source_tvec, source_rerror);
        }

        bool target_bsuc = false;
        double target_rerror = 0;
        cv::Mat target_imageCopy, target_corners, target_charucoIds, target_rvec, target_tvec;
        if("charuco" == board_type){
            target_bsuc = calib_twocam::utils::detectCharucoCornersAndPose(
                boardSize, squareSize, markerSize, 
                target_image, target_K, target_D, objs, 
                target_imageCopy, target_corners, target_charucoIds, 
                target_rvec, target_tvec, target_rerror);
        }
        else if("chess" == board_type){
            target_bsuc = calib_twocam::utils::detectChessCornersAndPose(
                boardSize, target_image, 
                target_K, target_D, objs, 
                target_imageCopy, target_corners, target_rvec, target_tvec, target_rerror);
        }

        if(source_bsuc && target_bsuc) { 
            boost::filesystem::path source_filepath(source_file_names[i]);
            spdlog::info("{} source charuco corners rerror: {:.2f}", source_filepath.filename().string(), source_rerror);
            boost::filesystem::path target_filepath(target_file_names[i]);
            spdlog::info("{} target charuco corners rerror: {:.2f}", target_filepath.filename().string(), target_rerror);

            // 
            all_src_corners.push_back(source_corners);
            all_src_rvecs.push_back(source_rvec);
            all_src_tvecs.push_back(source_tvec);
            all_src_ids.push_back(source_charucoIds);
            all_tgt_corners.push_back(target_corners);
            all_tgt_rvecs.push_back(target_rvec);
            all_tgt_tvecs.push_back(target_tvec);
            all_tgt_ids.push_back(target_charucoIds);            

            //
            if (verbose){
                std::string src_out_file = outputDir + "/src_" + source_filepath.filename().string();
                cv::imwrite(src_out_file, source_imageCopy);
                std::string tgt_out_file = outputDir + "/tgt_" + target_filepath.filename().string();
                cv::imwrite(tgt_out_file, target_imageCopy);
            }
        }
    }
    spdlog::info("find pairs: {}", all_src_corners.size());

    // fast icp
    cv::Mat concatenated_src, concatenated_tgt;
    std::vector<cv::Mat> src_points_list, tgt_points_list;
    for(int i = 0; i < all_src_corners.size(); i++) {
        //
        cv::Mat src_cam_pts = calib_twocam::utils::cvTransformPoints(objs, all_src_rvecs[i], all_src_tvecs[i]);
        cv::Mat tgt_cam_pts = calib_twocam::utils::cvTransformPoints(objs, all_tgt_rvecs[i], all_tgt_tvecs[i]);
        src_points_list.push_back(src_cam_pts);
        tgt_points_list.push_back(tgt_cam_pts);
    }
    cv::vconcat(src_points_list, concatenated_src);
    cv::vconcat(tgt_points_list, concatenated_tgt);
    concatenated_src.convertTo(concatenated_src, CV_64F);
    concatenated_tgt.convertTo(concatenated_tgt, CV_64F);
    Eigen::MatrixXd src_eigen_mat, tgt_eigen_mat;
    cv::cv2eigen(concatenated_src, src_eigen_mat);
    cv::cv2eigen(concatenated_tgt, tgt_eigen_mat);

    Eigen::Matrix3d init_R;
    Eigen::Vector3d init_t;
    double init_error = calib_twocam::utils::fast_icp(src_eigen_mat, tgt_eigen_mat, init_R, init_t);
    cv::Mat init_R_cv;
    cv::eigen2cv(init_R, init_R_cv);
    cv::Mat init_t_cv;
    cv::eigen2cv(init_t, init_t_cv);
    calib_twocam::utils::log_cvmat(init_R_cv, "init_R");
    calib_twocam::utils::log_cvmat(init_t_cv, "init_t");
    spdlog::info("init error: {:.6f} m", init_error);

    // opt
    spdlog::info("start opt by ceres ...");
    double *param_src_pose_ = new double[6*all_src_rvecs.size()];
    double param_src_KFxy_[2];
    for(int i = 0; i < all_src_rvecs.size(); i++) {
        param_src_pose_[i*6 + 0] = all_src_rvecs[i].at<double>(0); 
        param_src_pose_[i*6 + 1] = all_src_rvecs[i].at<double>(1);
        param_src_pose_[i*6 + 2] = all_src_rvecs[i].at<double>(2);
        param_src_pose_[i*6 + 3] = all_src_tvecs[i].at<double>(0);
        param_src_pose_[i*6 + 4] = all_src_tvecs[i].at<double>(1);
        param_src_pose_[i*6 + 5] = all_src_tvecs[i].at<double>(2);
    }
    param_src_KFxy_[0] = source_K.at<float>(0,0);
    param_src_KFxy_[1] = source_K.at<float>(1,1);

    double *param_tgt_pose_ = new double[6*all_tgt_rvecs.size()];
    double param_tgt_KFxy_[2];
    for(int i = 0; i < all_tgt_rvecs.size(); i++) {
        param_tgt_pose_[i*6 + 0] = all_tgt_rvecs[i].at<double>(0);
        param_tgt_pose_[i*6 + 1] = all_tgt_rvecs[i].at<double>(1);
        param_tgt_pose_[i*6 + 2] = all_tgt_rvecs[i].at<double>(2);
        param_tgt_pose_[i*6 + 3] = all_tgt_tvecs[i].at<double>(0);
        param_tgt_pose_[i*6 + 4] = all_tgt_tvecs[i].at<double>(1);
        param_tgt_pose_[i*6 + 5] = all_tgt_tvecs[i].at<double>(2);
    }
    param_tgt_KFxy_[0] = target_K.at<float>(0,0);
    param_tgt_KFxy_[1] = target_K.at<float>(1,1);

    double param_src2tgt_[6];
    cv::Mat init_rvec;
    cv::Rodrigues(init_R_cv, init_rvec);
    param_src2tgt_[0] = init_rvec.at<double>(0);
    param_src2tgt_[1] = init_rvec.at<double>(1);
    param_src2tgt_[2] = init_rvec.at<double>(2);
    param_src2tgt_[3] = init_t[0];
    param_src2tgt_[4] = init_t[1];
    param_src2tgt_[5] = init_t[2];

    ceres::Problem problem;
    for(int i = 0; i < all_src_rvecs.size(); i++) {
        for(int j = 0; j<all_tgt_corners.size(); j++) {
            for(int k = 0; k < objs.rows; k++) {
                Eigen::Vector3d obj(objs.at<cv::Vec3f>(k)[0], objs.at<cv::Vec3f>(k)[1], objs.at<cv::Vec3f>(k)[2]);
                Eigen::Vector2d corner(all_tgt_corners[j].at<cv::Vec2f>(k)[0], all_tgt_corners[j].at<cv::Vec2f>(k)[1]);
                Eigen::Matrix3d K_tgt_Eigen;
                cv::cv2eigen(target_K, K_tgt_Eigen);

                ceres::CostFunction* cost_funciton = TwoCamReprojectionError::Create(obj, corner, K_tgt_Eigen, true);
                ceres::LossFunction *lossFunction = new ceres::CauchyLoss(1.0);
                problem.AddResidualBlock(cost_funciton, lossFunction, param_src_pose_+i*6, param_src2tgt_, param_tgt_KFxy_);
            }
        }
    }
    for(int i = 0; i < all_tgt_rvecs.size(); i++) {
        for(int j = 0; j<all_src_corners.size(); j++) {
            for(int k = 0; k < objs.rows; k++) { 
                Eigen::Vector3d obj(objs.at<cv::Vec3f>(k)[0], objs.at<cv::Vec3f>(k)[1], objs.at<cv::Vec3f>(k)[2]);
                Eigen::Vector2d corner(all_src_corners[j].at<cv::Vec2f>(k)[0], all_src_corners[j].at<cv::Vec2f>(k)[1]);
                Eigen::Matrix3d K_src_Eigen;
                cv::cv2eigen(source_K, K_src_Eigen);

                ceres::CostFunction* cost_funciton = TwoCamReprojectionError::Create(obj, corner, K_src_Eigen, false);
                ceres::LossFunction *lossFunction = new ceres::CauchyLoss(1.0);
                problem.AddResidualBlock(cost_funciton, lossFunction, param_tgt_pose_+i*6, param_src2tgt_, param_src_KFxy_);
            }
        }
    }
    problem.SetParameterBlockConstant(param_src_KFxy_);
    problem.SetParameterBlockConstant(param_tgt_KFxy_);


    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = 200;
    options.num_threads = 2;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    std::cout << summary.FullReport() << "\n";

    // final error
    source_K.at<float>(0,0) = param_src_KFxy_[0];
    source_K.at<float>(1,1) = param_src_KFxy_[1];
    calib_twocam::utils::log_cvmat(source_K, "source_K(CERES)");
    target_K.at<float>(0,0) = param_tgt_KFxy_[0];
    target_K.at<float>(1,1) = param_tgt_KFxy_[1];
    calib_twocam::utils::log_cvmat(target_K, "target_K(CERES)");

    cv::Mat final_rvec = (cv::Mat_<double>(1,3) << param_src2tgt_[0], param_src2tgt_[1], param_src2tgt_[2]);
    cv::Mat final_R_cv;
    cv::Rodrigues(final_rvec, final_R_cv);
    cv::Mat final_tvec = (cv::Mat_<double>(3,1) << param_src2tgt_[3], param_src2tgt_[4], param_src2tgt_[5]);
    calib_twocam::utils::log_cvmat(final_R_cv, "final_R(CERES)");
    calib_twocam::utils::log_cvmat(final_tvec, "final_t(CERES)");


    src_points_list.clear();
    tgt_points_list.clear();
    for(int i = 0; i < all_src_corners.size(); i++) {
        //
        cv::Mat src_rvec = (cv::Mat_<double>(1,3) << param_src_pose_[i*6+0], param_src_pose_[i*6+1], param_src_pose_[i*6+2]);
        cv::Mat src_tvec = (cv::Mat_<double>(1,3) << param_src_pose_[i*6+3], param_src_pose_[i*6+4], param_src_pose_[i*6+5]);
        cv::Mat src_cam_pts = calib_twocam::utils::cvTransformPoints(objs, src_rvec, src_tvec);
        cv::Mat tgt_rvec = (cv::Mat_<double>(1,3) << param_tgt_pose_[i*6+0], param_tgt_pose_[i*6+1], param_tgt_pose_[i*6+2]);
        cv::Mat tgt_tvec = (cv::Mat_<double>(1,3) << param_tgt_pose_[i*6+3], param_tgt_pose_[i*6+4], param_tgt_pose_[i*6+5]);
        cv::Mat tgt_cam_pts = calib_twocam::utils::cvTransformPoints(objs, tgt_rvec, tgt_tvec);
        src_points_list.push_back(src_cam_pts);
        tgt_points_list.push_back(tgt_cam_pts);
    }
    cv::vconcat(src_points_list, concatenated_src);
    cv::vconcat(tgt_points_list, concatenated_tgt);
    concatenated_src.convertTo(concatenated_src, CV_64F);
    concatenated_tgt.convertTo(concatenated_tgt, CV_64F);
    cv::cv2eigen(concatenated_src, src_eigen_mat);
    cv::cv2eigen(concatenated_tgt, tgt_eigen_mat);

    Eigen::Vector3d final_t;
    cv::cv2eigen(final_tvec, final_t);
    Eigen::Matrix3d final_R;
    cv::cv2eigen(final_R_cv, final_R);
    auto aligned = (src_eigen_mat * final_R.transpose()).rowwise() + final_t.transpose();
    auto error_mat = aligned - tgt_eigen_mat;
    double final_error = Eigen::VectorXd(error_mat.rowwise().norm()).mean();
    spdlog::info("final error: {:.6f} m", final_error);

    return 0;
}