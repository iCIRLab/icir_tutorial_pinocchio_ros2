#include "icir_tutorial_pinocchio/icir_tutorial_pinocchio_sim.hpp"

using namespace std;
using namespace Eigen;
using namespace pinocchio;

std::shared_ptr<rclcpp::Node> g_node;

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    g_node = rclcpp::Node::make_shared("icir_gen3_pinocchio_sim");

    jointState = g_node->create_subscription<sensor_msgs::msg::JointState>(
        "/mujoco_ros_interface/joint_states", 5, JointStateCallback);
    mujoco_command_sub = g_node->create_subscription<std_msgs::msg::String>(
        "/mujoco_ros_interface/sim_command_sim2con", 5, simCommandCallback);
    mujoco_time_sub = g_node->create_subscription<std_msgs::msg::Float32>(
        "/mujoco_ros_interface/sim_time", 1, simTimeCallback);

    click_sub_ = g_node->create_subscription<geometry_msgs::msg::Pose>(
        "/mujoco_ros/click_pos", 1, clickCallback);
    click_selpnt_sub_ = g_node->create_subscription<geometry_msgs::msg::Point>(
        "/mujoco_ros/click_selpnt", 1, clickSelpntCallback);

    mujoco_command_pub_ = g_node->create_publisher<std_msgs::msg::String>(
        "/mujoco_ros_interface/sim_command_con2sim", 5);
    robot_command_pub_ = g_node->create_publisher<mujoco_ros2_control_msgs::msg::JointSet>(
        "/mujoco_ros_interface/joint_set", 5);
    mujoco_run_pub_ = g_node->create_publisher<std_msgs::msg::Bool>(
        "/mujoco_ros_interface/sim_run", 5);
    pos_des_pub_ = g_node->create_publisher<std_msgs::msg::Float64MultiArray>("pos_des_topic", 10);
    pos_cur_pub_ = g_node->create_publisher<std_msgs::msg::Float64MultiArray>("pos_cur_topic", 10);

    robot_command_msg_.position.resize(GEN3_DOF + 4);
    robot_command_msg_.torque.resize(GEN3_DOF + 4);

    string urdf_name, urdf_path;
    g_node->declare_parameter<std::string>("urdf_path", "");
    g_node->declare_parameter<std::string>("urdf_name", "");
    g_node->get_parameter("urdf_path", urdf_path);
    g_node->get_parameter("urdf_name", urdf_name);

    vector<string> package_dirs;
    package_dirs.push_back(urdf_path);
    std::string urdfFileName = package_dirs[0] + "/" + urdf_name;
    robot_ = std::make_shared<RobotWrapper>(urdfFileName, package_dirs, false);
    model_ = robot_->model();
    Data data(model_);
    data_ = data;

    // Gripper init
    for (int i = 0; i < GRIPPER_DOF; i++) {
        gripper_q_[i] = 0.0;
        gripper_v_[i] = 0.0;
        gripper_q_des_[i] = GRIPPER_OPEN[i];
    }

    ctrl_mode_ = 0;
    chg_flag_ = false;
    state_.J.resize(6, GEN3_DOF);
    m_J_local_.setZero(6, GEN3_DOF);

    state_.q.setZero();
    state_.v.setZero();
    state_.q_des.setZero();
    state_.q_des_pre.setZero();
    state_.v_des.setZero();
    state_.ddq_des.setZero();
    state_.tau_des.setZero();

    m_p_.resize(12);
    m_v.resize(6);
    m_a.resize(6);
    m_v_ref = Motion(m_v.setZero());
    m_a_ref = Motion(m_a.setZero());
    m_frame_id    = model_.getFrameId("Actuator7");
    m_joint_id    = model_.getJointId("Actuator7");
    m_frame_id_ee = model_.getFrameId("EndEffector_Link");

    Home  << 0.0, -45.0, 0.0,  90.0, 0.0,  45.0, 0.0;
    Home2 << 45.0, 45.0, 0.0, -90.0, 0.0, -45.0, 0.0;
    Home3 << -45.0, 30.0, 0.0, 100.0, 0.0, 50.0, 0.0;

    posture_Kp << 40000., 40000., 40000., 40000., 40000., 40000., 40000.;
    posture_Kd << 2.0 * posture_Kp.cwiseSqrt();

    ee_Kp << 300., 300., 300., 300., 300., 300.;
    ee_Kd << 2.0 * ee_Kp.cwiseSqrt();

    ee_Kp_rot << 60000., 60000., 60000.;
    ee_Kd_rot << 2.0 * ee_Kp_rot.cwiseSqrt();

    // Matches the original iCIRLab reference exactly (ee_Kp<<5000..,50000..):
    // it boosts BOTH position and rotation gain together for ee tasks, never
    // just rotation against a weak position gain. Diagnosed live that raising
    // only the rotation side (300 pos vs up to 9000+ rot) breaks translation
    // tracking (position error stops converging) well before any Jacobian
    // singularity or torque saturation is hit - the shared pseudo-inverse
    // solve needs both terms scaled together, not just rotation alone.
    ee_Kp_pos_hold << 5000., 5000., 5000.;
    ee_Kd_pos_hold << 2.0 * ee_Kp_pos_hold.cwiseSqrt();
    ee_Kp_rot_hold << 50000., 50000., 50000.;
    ee_Kd_rot_hold << 2.0 * ee_Kp_rot_hold.cwiseSqrt();

    rclcpp::Rate loop_rate(SAMPLING_RATE);

    while (rclcpp::ok()) {
        rclcpp::spin_some(g_node);
        keyboard_event();

        static int handshake_cnt = 0;
        if (time_ == 0.0 && handshake_cnt++ % 100 == 0) {
            std_msgs::msg::String rst_msg;
            rst_msg.data = "RESET";
            mujoco_command_pub_->publish(rst_msg);
        }

        std_msgs::msg::Bool sim_run_msg_;
        sim_run_msg_.data = true;
        mujoco_run_pub_->publish(sim_run_msg_);

        robot_->computeAllTerms(data_, state_.q, state_.v);

        if (ctrl_mode_ == 0) {
            state_.q_des.setZero();
            state_.ddq_des.setZero();
        }

        // joint task: home (h)
        if (ctrl_mode_ == 1) {
            if (chg_flag_) {
                for (int i = 0; i < GEN3_DOF; i++)
                    q_target_(i) = Home(i) * M_PI / 180.;
                double max_delta = 0.0;
                for (int i = 0; i < GEN3_DOF; i++)
                    max_delta = std::max(max_delta, std::abs(q_target_(i) - state_.q(i)));
                cubic_.stime = time_;
                cubic_.ftime = time_ + std::max(2.0, max_delta / 0.5);
                cubic_.q0 = state_.q;
                cubic_.v0 = state_.v;
                state_.q_des_pre = state_.q;
                chg_flag_ = false;
            }
            for (int i = 0; i < GEN3_DOF; i++) {
                state_.q_des(i) = cubic(time_, cubic_.stime, cubic_.ftime, cubic_.q0(i), q_target_(i), 0.0, 0.0);
                state_.v_des(i) = (state_.q_des(i) - state_.q_des_pre(i)) * SAMPLING_RATE;
                state_.q_des_pre(i) = state_.q_des(i);
                state_.ddq_des(i) = -posture_Kp(i) * (state_.q(i) - state_.q_des(i)) - posture_Kd(i) * state_.v(i);
            }
        }

        // joint task: home2 (a)
        if (ctrl_mode_ == 2) {
            if (chg_flag_) {
                for (int i = 0; i < GEN3_DOF; i++)
                    q_target_(i) = Home2(i) * M_PI / 180.;
                double max_delta = 0.0;
                for (int i = 0; i < GEN3_DOF; i++)
                    max_delta = std::max(max_delta, std::abs(q_target_(i) - state_.q(i)));
                cubic_.stime = time_;
                cubic_.ftime = time_ + std::max(2.0, max_delta / 0.5);
                cubic_.q0 = state_.q;
                cubic_.v0 = state_.v;
                state_.q_des_pre = state_.q;
                chg_flag_ = false;
            }
            for (int i = 0; i < GEN3_DOF; i++) {
                state_.q_des(i) = cubic(time_, cubic_.stime, cubic_.ftime, cubic_.q0(i), q_target_(i), 0.0, 0.0);
                state_.v_des(i) = (state_.q_des(i) - state_.q_des_pre(i)) * SAMPLING_RATE;
                state_.q_des_pre(i) = state_.q_des(i);
                state_.ddq_des(i) = -posture_Kp(i) * (state_.q(i) - state_.q_des(i)) - posture_Kd(i) * state_.v(i);
            }
        }

        // ee task: jog -z (k)
        if (ctrl_mode_ == 3) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(2) -= 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // joint task: home3 (s)
        if (ctrl_mode_ == 4) {
            if (chg_flag_) {
                for (int i = 0; i < GEN3_DOF; i++)
                    q_target_(i) = Home3(i) * M_PI / 180.;
                double max_delta = 0.0;
                for (int i = 0; i < GEN3_DOF; i++)
                    max_delta = std::max(max_delta, std::abs(q_target_(i) - state_.q(i)));
                cubic_.stime = time_;
                cubic_.ftime = time_ + std::max(2.0, max_delta / 0.5);
                cubic_.q0 = state_.q;
                cubic_.v0 = state_.v;
                state_.q_des_pre = state_.q;
                chg_flag_ = false;
            }
            for (int i = 0; i < GEN3_DOF; i++) {
                state_.q_des(i) = cubic(time_, cubic_.stime, cubic_.ftime, cubic_.q0(i), q_target_(i), 0.0, 0.0);
                state_.v_des(i) = (state_.q_des(i) - state_.q_des_pre(i)) * SAMPLING_RATE;
                state_.q_des_pre(i) = state_.q_des(i);
                state_.ddq_des(i) = -posture_Kp(i) * (state_.q(i) - state_.q_des(i)) - posture_Kd(i) * state_.v(i);
            }
        }

        // ee task: jog +z (i)
        if (ctrl_mode_ == 5) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(2) += 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: jog +x (u)
        if (ctrl_mode_ == 6) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(0) += 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: jog -x (j)
        if (ctrl_mode_ == 7) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(0) -= 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: jog +y (o)
        if (ctrl_mode_ == 8) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(1) += 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: jog -y (l)
        if (ctrl_mode_ == 9) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                H_ee_ref_.translation()(1) -= 0.05;
                chg_flag_ = false;
            }
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // impedance control (v)
        if (ctrl_mode_ == 10) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                chg_flag_ = false;
            }
            m_M_ref = H_ee_ref_;

            SE3 oMi;
            Motion v_frame;
            robot_->framePosition(data_, m_frame_id, oMi);
            robot_->frameVelocity(data_, m_frame_id, v_frame);
            robot_->frameClassicAcceleration(data_, m_frame_id, m_drift);
            robot_->frameJacobianLocal(data_, m_frame_id, m_J_local_);

            SE3ToVector(oMi, m_p_);
            errorInSE3(oMi, m_M_ref, m_p_error);
            m_wMl.rotation(oMi.rotation());
            m_p_error_vec = m_p_error.toVector();
            m_v_error = m_wMl.actInv(m_v_ref) - v_frame;

            m_a_des = ee_Kp.cwiseProduct(m_p_error_vec)
                    + ee_Kd.cwiseProduct(m_v_error.toVector())
                    + m_wMl.actInv(m_a_ref).toVector();

            state_.ddq_des = m_J_local_.completeOrthogonalDecomposition().pseudoInverse()
                           * (m_a_des - m_drift.toVector());

            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot +x (U)
        if (ctrl_mode_ == 12) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(delta, Eigen::Vector3d::UnitX()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot -x (J)
        if (ctrl_mode_ == 13) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(-delta, Eigen::Vector3d::UnitX()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot +z (I)
        if (ctrl_mode_ == 14) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(delta, Eigen::Vector3d::UnitZ()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot -z (K)
        if (ctrl_mode_ == 15) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(-delta, Eigen::Vector3d::UnitZ()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot +y (O)
        if (ctrl_mode_ == 16) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(delta, Eigen::Vector3d::UnitY()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // ee task: rot -y (L)
        if (ctrl_mode_ == 17) {
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                state_.q_des = state_.q;
                SE3Cubic_.duration = 2.0;
                robot_->computeAllTerms(data_, state_.q, state_.v);
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                double delta = 5.0 * M_PI / 180.0;
                H_ee_ref_.rotation() = Eigen::AngleAxisd(-delta, Eigen::Vector3d::UnitY()).toRotationMatrix() * H_ee_ref_.rotation();
                chg_flag_ = false;
            }
            ee_task_control(true);
            pos_des_pub();
            pos_cur_pub();
        }

        // pick-and-place sequence
        if (ctrl_mode_ == 11) {
            SE3 oMi;
            Motion v_frame;
            robot_->framePosition(data_, m_frame_id_ee, oMi);
            robot_->frameVelocity(data_, m_frame_id_ee, v_frame);
            robot_->frameClassicAcceleration(data_, m_frame_id_ee, m_drift);
            robot_->frameJacobianLocal(data_, m_frame_id_ee, m_J_local_);

            double phase_dur = 0.0;
            SE3 phase_target;
            if      (pp_state_ == 1) { phase_dur = 4.0; phase_target = pp_pick_pose_;  phase_target.translation()(2) += 0.05; }
            else if (pp_state_ == 2) { phase_dur = 3.0; phase_target = pp_pick_pose_; }
            else if (pp_state_ == 3) { phase_dur = 2.5; phase_target = pp_pick_pose_; }
            else if (pp_state_ == 4) { phase_dur = 3.0; phase_target = pp_pick_pose_;  phase_target.translation()(2) += 0.15; }
            else if (pp_state_ == 6) { phase_dur = 4.0; phase_target = pp_place_pose_; phase_target.translation()(2) += 0.10; }
            else if (pp_state_ == 7) { phase_dur = 3.0; phase_target = pp_place_pose_; phase_target.translation()(2) += 0.02; }
            else if (pp_state_ == 8) { phase_dur = 2.5; phase_target = pp_place_pose_; phase_target.translation()(2) += 0.02; }
            else if (pp_state_ == 9) { phase_dur = 2.5; phase_target = pp_place_pose_; phase_target.translation()(2) += 0.15; }

            if (chg_flag_) {
                SE3Cubic_.stime    = time_;
                SE3Cubic_.duration = phase_dur;
                SE3Cubic_.m_init   = oMi;
                H_ee_ref_          = phase_target;
                state_.q_des       = state_.q;
                chg_flag_          = false;
                pp_phase_stime_    = time_;
            }

            if (pp_state_ == 3) {
                for (int i = 0; i < GRIPPER_DOF; i++)
                    gripper_q_des_[i] = cubic(time_, pp_phase_stime_, pp_phase_stime_ + 2.5,
                                              GRIPPER_OPEN[i], GRIPPER_CLOSE[i], 0.0, 0.0);
            } else if (pp_state_ == 8) {
                for (int i = 0; i < GRIPPER_DOF; i++)
                    gripper_q_des_[i] = cubic(time_, pp_phase_stime_, pp_phase_stime_ + 2.5,
                                              GRIPPER_CLOSE[i], GRIPPER_OPEN[i], 0.0, 0.0);
            }

            sampleEE_ = SE3Cubic(time_, SE3Cubic_.stime, SE3Cubic_.duration, SE3Cubic_.m_init, H_ee_ref_);
            vectorToSE3(sampleEE_, m_M_ref);

            SE3ToVector(oMi, m_p_);
            errorInSE3(oMi, m_M_ref, m_p_error);
            m_wMl.rotation(oMi.rotation());
            m_p_error_vec = m_p_error.toVector();
            m_v_error = m_wMl.actInv(m_v_ref) - v_frame;

            m_p_error_vec.tail<3>().setZero();
            m_v_error.angular().setZero();

            m_a_des = ee_Kp.cwiseProduct(m_p_error_vec)
                    + ee_Kd.cwiseProduct(m_v_error.toVector())
                    + m_wMl.actInv(m_a_ref).toVector();

            Eigen::JacobiSVD<Eigen::MatrixXd> svd_pp(m_J_local_, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd sig_pp = svd_pp.singularValues();
            Eigen::VectorXd sig_d_pp = sig_pp.array() / (sig_pp.array().square() + 1e-3);
            Eigen::MatrixXd J_pinv = svd_pp.matrixV() * sig_d_pp.asDiagonal() * svd_pp.matrixU().transpose();
            Eigen::MatrixXd N      = Eigen::MatrixXd::Identity(GEN3_DOF, GEN3_DOF) - J_pinv * m_J_local_;
            Vector7d ddq_posture;
            for (int i = 0; i < GEN3_DOF; i++)
                ddq_posture(i) = -posture_Kd(i) * state_.v(i);
            state_.ddq_des = J_pinv * (m_a_des - m_drift.toVector()) + N * ddq_posture;

            if (time_ > pp_phase_stime_ + phase_dur + 0.2) {
                pp_state_++;
                chg_flag_ = true;
                if (pp_state_ == 5) {
                    ctrl_mode_ = 1;
                } else if (pp_state_ > 9) {
                    pp_state_  = 0;
                    ctrl_mode_ = 1;
                    chg_flag_  = true;
                }
            }
        }

        state_.tau_des = data_.M * state_.ddq_des + data_.nle;
        robot_command();

        rclcpp::spin_some(g_node);
        loop_rate.sleep();
    }

    rclcpp::shutdown();
    return 0;
}

void ee_task_control(bool rot_boost, bool rot_hold)
{
    sampleEE_ = SE3Cubic(time_, SE3Cubic_.stime, SE3Cubic_.duration, SE3Cubic_.m_init, H_ee_ref_);
    vectorToSE3(sampleEE_, m_M_ref);

    SE3 oMi;
    Motion v_frame;
    robot_->framePosition(data_, m_frame_id, oMi);
    robot_->frameVelocity(data_, m_frame_id, v_frame);
    robot_->frameClassicAcceleration(data_, m_frame_id, m_drift);
    robot_->jacobianWorld(data_, m_joint_id, state_.J);
    robot_->frameJacobianLocal(data_, m_frame_id, m_J_local_);

    SE3ToVector(oMi, m_p_);
    errorInSE3(oMi, m_M_ref, m_p_error);
    m_wMl.rotation(oMi.rotation());

    m_p_error_vec = m_p_error.toVector();
    m_v_error = m_wMl.actInv(m_v_ref) - v_frame;

    Vector6d Kp = ee_Kp, Kd = ee_Kd;
    if (rot_boost) {
        Kp.tail<3>() = ee_Kp_rot;
        Kd.tail<3>() = ee_Kd_rot;
    } else if (rot_hold) {
        Kp.head<3>() = ee_Kp_pos_hold;
        Kd.head<3>() = ee_Kd_pos_hold;
        Kp.tail<3>() = ee_Kp_rot_hold;
        Kd.tail<3>() = ee_Kd_rot_hold;
    }

    m_a_des = Kp.cwiseProduct(m_p_error_vec)
            + Kd.cwiseProduct(m_v_error.toVector())
            + m_wMl.actInv(m_a_ref).toVector();

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(m_J_local_, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd sigma = svd.singularValues();
    Eigen::VectorXd sigma_d = sigma.array() / (sigma.array().square() + 1e-3);
    Eigen::MatrixXd J_pinv = svd.matrixV() * sigma_d.asDiagonal() * svd.matrixU().transpose();
    Eigen::MatrixXd N = Eigen::MatrixXd::Identity(GEN3_DOF, GEN3_DOF) - J_pinv * m_J_local_;
    Vector7d ddq_posture;
    for (int i = 0; i < GEN3_DOF; i++)
        ddq_posture(i) = -posture_Kd(i) * state_.v(i);
    state_.ddq_des = J_pinv * (m_a_des - m_drift.toVector()) + N * ddq_posture;
}

void keyboard_event()
{
    if (_kbhit()) {
        int key = getchar();
        switch (key) {
            case 'h':
                ctrl_mode_ = 1; chg_flag_ = true;
                cout << "\nMove to Home\n" << endl; break;
            case 'g':
                ctrl_mode_ = 0; chg_flag_ = true;
                cout << "\nGravity mode\n" << endl; break;
            case 'a':
                ctrl_mode_ = 2; chg_flag_ = true;
                cout << "\nMove to Home2\n" << endl; break;
            case 's':
                ctrl_mode_ = 4; chg_flag_ = true;
                cout << "\nMove to Home3\n" << endl; break;
            case 'k':
                ctrl_mode_ = 3; chg_flag_ = true;
                cout << "\nJog EE -0.05z\n" << endl; break;
            case 'i':
                ctrl_mode_ = 5; chg_flag_ = true;
                cout << "\nJog EE +0.05z\n" << endl; break;
            case 'u':
                ctrl_mode_ = 6; chg_flag_ = true;
                cout << "\nJog EE +0.05x\n" << endl; break;
            case 'j':
                ctrl_mode_ = 7; chg_flag_ = true;
                cout << "\nJog EE -0.05x\n" << endl; break;
            case 'o':
                ctrl_mode_ = 8; chg_flag_ = true;
                cout << "\nJog EE +0.05y\n" << endl; break;
            case 'l':
                ctrl_mode_ = 9; chg_flag_ = true;
                cout << "\nJog EE -0.05y\n" << endl; break;
            case 'v':
                ctrl_mode_ = 10; chg_flag_ = true;
                cout << "\nImpedance control\n" << endl; break;
            case 'U':
                ctrl_mode_ = 12; chg_flag_ = true;
                cout << "\nRot EE +5deg x\n" << endl; break;
            case 'J':
                ctrl_mode_ = 13; chg_flag_ = true;
                cout << "\nRot EE -5deg x\n" << endl; break;
            case 'I':
                ctrl_mode_ = 14; chg_flag_ = true;
                cout << "\nRot EE +5deg z\n" << endl; break;
            case 'K':
                ctrl_mode_ = 15; chg_flag_ = true;
                cout << "\nRot EE -5deg z\n" << endl; break;
            case 'O':
                ctrl_mode_ = 16; chg_flag_ = true;
                cout << "\nRot EE +5deg y\n" << endl; break;
            case 'L':
                ctrl_mode_ = 17; chg_flag_ = true;
                cout << "\nRot EE -5deg y\n" << endl; break;
            case 'r':
                pp_state_  = 0;
                ctrl_mode_ = 0;
                chg_flag_  = false;
                state_.ddq_des.setZero();
                for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_OPEN[i];
                cout << "\nPick-and-place reset\n" << endl; break;
            case 'f':
                for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_OPEN[i];
                cout << "\nGripper Open\n" << endl; break;
            case 'c':
                for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_CLOSE[i];
                cout << "\nGripper Close\n" << endl; break;
        }
    }
}

void clickCallback(const geometry_msgs::msg::Pose::SharedPtr msg)
{
    if (pp_state_ != 0) return;
    SE3 oMi;
    robot_->framePosition(data_, m_frame_id_ee, oMi);
    pp_pick_pose_.translation() << msg->position.x, msg->position.y, msg->position.z + 0.08;
    pp_pick_pose_.rotation() = oMi.rotation();
    pp_state_  = 1;
    ctrl_mode_ = 11;
    chg_flag_  = true;
    for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_OPEN[i];
}

void clickSelpntCallback(const geometry_msgs::msg::Point::SharedPtr msg)
{
    if (pp_state_ != 5) return;
    SE3 oMi;
    robot_->framePosition(data_, m_frame_id_ee, oMi);
    double place_z = std::max(msg->z + 0.105, 0.40);
    pp_place_pose_.translation() << msg->x, msg->y, place_z;
    pp_place_pose_.rotation() = oMi.rotation();
    pp_state_  = 6;
    ctrl_mode_ = 11;
    chg_flag_  = true;
}

void simCommandCallback(const std_msgs::msg::String::SharedPtr msg)
{
    std::string buf = msg->data;
    if (buf == "RESET") {
        ctrl_mode_ = 0;
        chg_flag_  = false;
        pp_state_  = 0;
        state_.tau_des.setZero();
        state_.ddq_des.setZero();
        for (int i = 0; i < GRIPPER_DOF; i++)
            gripper_q_des_[i] = GRIPPER_OPEN[i];
        std_msgs::msg::String rst_msg;
        rst_msg.data = "RESET";
        mujoco_command_pub_->publish(rst_msg);
    } else if (buf == "INIT") {
        std_msgs::msg::String rst_msg;
        rst_msg.data = "INIT";
        mujoco_command_pub_->publish(rst_msg);
        mujoco_time_ = 0.0;
    }
}

void simTimeCallback(const std_msgs::msg::Float32::SharedPtr msg)
{
    mujoco_time_ = msg->data;
    time_ = mujoco_time_;
}

void JointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
{
    for (int i = 0; i < GEN3_DOF; i++) {
        state_.q(i) = msg->position[i];
        state_.v(i) = msg->velocity[i];
    }
    gripper_q_[0] = msg->position[GEN3_DOF + 0];  // RIGHT_BOTTOM
    gripper_q_[1] = msg->position[GEN3_DOF + 2];  // LEFT_BOTTOM
    gripper_q_[2] = msg->position[GEN3_DOF + 1];  // RIGHT_TIP
    gripper_q_[3] = msg->position[GEN3_DOF + 3];  // LEFT_TIP
    gripper_v_[0] = msg->velocity[GEN3_DOF + 0];
    gripper_v_[1] = msg->velocity[GEN3_DOF + 2];
    gripper_v_[2] = msg->velocity[GEN3_DOF + 1];
    gripper_v_[3] = msg->velocity[GEN3_DOF + 3];
}

void robot_command()
{
    robot_command_msg_.mode = 1;
    robot_command_msg_.header.stamp = g_node->get_clock()->now();
    robot_command_msg_.time = time_;
    if (!state_.tau_des.allFinite()) {
        robot_command_msg_.torque.assign(GEN3_DOF + 4, 0.0);
        robot_command_msg_.position.assign(GEN3_DOF + 4, 0.0);
        robot_command_pub_->publish(robot_command_msg_);
        return;
    }
    const double tau_max = 200.0;
    for (int i = 0; i < GEN3_DOF; i++)
        robot_command_msg_.torque[i] = std::clamp(state_.tau_des(i), -tau_max, tau_max);

    double tau_right = GRIPPER_KP * (gripper_q_des_[0] - gripper_q_[0]) - GRIPPER_KD * gripper_v_[0];
    tau_right = std::clamp(tau_right, -MAX_GRIPPER_TORQUE, MAX_GRIPPER_TORQUE);
    double tau_left  = GRIPPER_KP * (gripper_q_des_[1] - gripper_q_[1]) - GRIPPER_KD * gripper_v_[1];
    tau_left  = std::clamp(tau_left,  -MAX_GRIPPER_TORQUE, MAX_GRIPPER_TORQUE);

    double t_right = 1.0 - gripper_q_des_[0] / GRIPPER_OPEN[0];
    double q_tip_right_des = t_right * (-0.20);
    double tau_right_tip = std::clamp(25.0 * (q_tip_right_des - gripper_q_[2]), -0.4, 0.4);

    double t_left = 1.0 - gripper_q_des_[1] / GRIPPER_OPEN[1];
    double q_tip_left_des = t_left * (-0.20);
    double tau_left_tip  = std::clamp(25.0 * (q_tip_left_des - gripper_q_[3]), -0.4, 0.4);

    robot_command_msg_.torque[GEN3_DOF + 0] = tau_right;      // RIGHT_BOTTOM
    robot_command_msg_.torque[GEN3_DOF + 1] = tau_right_tip;  // RIGHT_TIP
    robot_command_msg_.torque[GEN3_DOF + 2] = tau_left;       // LEFT_BOTTOM
    robot_command_msg_.torque[GEN3_DOF + 3] = tau_left_tip;   // LEFT_TIP
    robot_command_msg_.position[GEN3_DOF + 0] = 0.0;
    robot_command_msg_.position[GEN3_DOF + 1] = 0.0;
    robot_command_msg_.position[GEN3_DOF + 2] = 0.0;
    robot_command_msg_.position[GEN3_DOF + 3] = 0.0;
    robot_command_pub_->publish(robot_command_msg_);
}

void pos_des_pub()
{
    std_msgs::msg::Float64MultiArray msg;
    msg.data.resize(sampleEE_.size());
    for (int i = 0; i < (int)sampleEE_.size(); i++)
        msg.data[i] = sampleEE_[i];
    pos_des_pub_->publish(msg);
}

void pos_cur_pub()
{
    std_msgs::msg::Float64MultiArray msg;
    msg.data.resize(m_p_.size());
    for (int i = 0; i < (int)m_p_.size(); i++)
        msg.data[i] = m_p_[i];
    pos_cur_pub_->publish(msg);
}
