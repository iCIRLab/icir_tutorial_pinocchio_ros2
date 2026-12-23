#include "icir_tutorial_pinocchio/icir_tutorial_pinocchio_sim.hpp"

#include "force_estimator.hpp"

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

    // 외력 추정: MuJoCo가 아는 qacc/qfrc_actuator를 받아 Pinocchio의 M/nle로
    // 잔차를 만든다. 이 두 값은 mujoco_ros_interface의 joint_states에 없어서
    // force_signals_plugin이 따로 내보낸다.
    // QoS는 반드시 SensorDataQoS(BEST_EFFORT)여야 한다. 플러그인이 그 프로파일로
    // 발행하는데 여기서 depth만 주면 기본값 RELIABLE이 되어 서로 호환되지 않고,
    // "incompatible QoS. No messages will be sent" 경고와 함께 잔차가 영영 안 뜬다.
    // 1kHz 신호라 한 샘플 놓치는 것보다 재전송이 루프를 막는 쪽이 나쁘다.
    force_signals_sub_ = g_node->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/mujoco_ros/force_signals", rclcpp::SensorDataQoS(), ForceSignalsCallback);
    force_estimate_pub_ = g_node->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/icir/force_estimate", rclcpp::SensorDataQoS());

    // 그래프용. rqt_plot으로 목표/추정/실측을 겹쳐 본다.
    force_target_pub_    = g_node->create_publisher<std_msgs::msg::Float64>("/icir/force/target", 10);
    force_estimated_pub_ = g_node->create_publisher<std_msgs::msg::Float64>("/icir/force/estimated", 10);
    force_measured_pub_  = g_node->create_publisher<std_msgs::msg::Float64>("/icir/force/measured", 10);

    // 촉진 시퀀스가 뷰어에 캡처를 요청하고 결과를 받는 통로.
    capture_req_pub_ = g_node->create_publisher<std_msgs::msg::Empty>(
        "/icir/capture_spine", 10);
    spine_path_sub_ = g_node->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/icir/spine_path",
        rclcpp::QoS(1).transient_local(),
        [](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
            spine_path_.clear();
            for (size_t i = 0; i + 2 < msg->data.size(); i += 3)
                spine_path_.emplace_back(msg->data[i], msg->data[i + 1], msg->data[i + 2]);
            spine_path_fresh_ = true;
            // 빈 메시지는 뷰어가 "쓸 만한 관절이 없다"고 알리는 신호다. 시퀀스가
            // 60초를 기다리다 타임아웃하는 것보다 바로 아는 편이 낫다.
            if (spine_path_.size() < 2) {
                cout << "\n[spine] 캡처 실패 - 뷰어가 쓸 만한 척추 관절을 못 찾았습니다"
                     << endl;
            } else {
                cout << "\n[spine] 궤적 수신: " << spine_path_.size() << "점, 길이 "
                     << spine_path_length() * 1000.0 << "mm" << endl;
            }
        });

// Gripper removed: the two-finger gripper was replaced by a fixed massage probe
// (MASSAGE_PROBE in GEN3_URDF_V12.xml), so the robot now has 7 joints, not 11.
// Kept behind #if 0 rather than deleted - restoring the gripper means flipping
// these back on together with the MJCF gripper block, the keyframes and the
// gripper URDF injection in the launch files.
    robot_command_msg_.position.resize(GEN3_DOF);
    robot_command_msg_.torque.resize(GEN3_DOF);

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

#if 0  // Gripper init - see note at robot_command_msg_ resize above.
    for (int i = 0; i < GRIPPER_DOF; i++) {
        gripper_q_[i] = 0.0;
        gripper_v_[i] = 0.0;
        gripper_q_des_[i] = GRIPPER_OPEN[i];
    }
#endif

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
    // Workout viewing pose ('s'): found by hand in sim as the one that keeps the
    // mannequin's whole upper body in the wrist camera while leaving room around it.
    // Only the pitch joints (2/4/6) carry the pose - the odd joints read as a few
    // hundredths of a degree in /joint_states, which is gravity-comp residual rather
    // than intent, so they are written as exact zeros and the arm stays in one plane.
    Home3 << 0.0, -113.2, 0.0, 74.7, 0.0, 121.7, 0.0;

    // 자세별 상수는 Home3를 쓴 직후에 덮어쓴다. 런치가 posture를 안 주면
    // 'stand'라 지금까지와 완전히 같다.
    {
        std::string posture = "stand";
        g_node->declare_parameter<std::string>("posture", posture);
        g_node->get_parameter("posture", posture);
        set_posture(posture);
    }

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

        // M/nle이 방금 갱신됐으니 여기서 잔차를 낸다.
        publish_force_estimate();

        // 모드 블록보다 먼저 부른다. 모드는 chg_flag_일 때만(즉 키를 누른
        // 그 한 틱만) H_ee_ref_를 새로 잡으므로, 그 외의 틱에서는 여기서 민
        // 값이 그대로 목표로 쓰인다. 새 조그 명령이 목표를 다시 잡는 것은
        // 옳은 동작이다 - 사용자가 방금 지시한 곳이 새 기준이 된다.
        admittance_update();
        palpation_update();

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

        // 태스크 공간 자세 유지. 여기에는 어드미턴스 로직이 없다 - 어드미턴스는
        // admittance_update()에 있고 ctrl_mode_와 무관하게 매 틱 돈다. 이 모드가
        // 하는 일은 H_ee_ref_를 실제로 읽어 토크로 바꾸는 것뿐이다.
        //
        // 그런데도 필요한 이유: H_ee_ref_를 읽는 곳이 ee_task_control() 하나이고
        // 그건 태스크 공간 모드 블록 안에서만 불린다. 관절 공간 모드(중력 보상,
        // home 등)에서는 H_ee_ref_를 아무리 밀어도 아무 일도 일어나지 않는다.
        // 구조는 조그 모드와 같고, 목표 오프셋이 없다는 점만 다르다.
        if (ctrl_mode_ == 21) {
            // chg_flag_는 '현재 자세를 목표로 새로 잡아라'는 뜻이다. 촉진
            // 시퀀스처럼 목표를 스스로 계산해 넣는 쪽은 chg_flag_ 없이 모드만
            // 세우므로 이 블록을 건너뛴다 - 여기서 잡았다가 다음 틱에 덮어쓰는
            // 낭비가 없고, duration 0 경로도 밟지 않는다.
            if (chg_flag_) {
                SE3Cubic_.stime = time_;
                // duration 0 -> SE3Cubic이 즉시 m_goal(H_ee_ref_)을 반환한다.
                // 어드미턴스가 매 틱 H_ee_ref_를 미는데 큐빅이 고정된 두 점을
                // 시간으로 보간하면 둘이 싸운다.
                SE3Cubic_.duration = 0.0;
                state_.q_des = state_.q;
                H_ee_ = robot_->position(data_, m_joint_id);
                SE3Cubic_.m_init = H_ee_;
                H_ee_ref_ = H_ee_;
                // 방금 H_ee_ref_를 현재 자세로 스냅했다. 이 블록은 이번 틱의
                // admittance_update보다 뒤에 돌기 때문에 chg_flag_ 기반의
                // admittance_jog_skip_이 이미 지나가 있다 - 촉진 시퀀스가
                // PALP_READY에서 여기로 들어오는 경로가 그렇다.
                admittance_forget_tangential();
                chg_flag_ = false;
            }
            // 자세는 붙잡고 위치만 어드미턴스가 민다. 프로브가 기울면 비스듬히
            // 눌러 미끄러지므로 방향은 위치 제어가 계속 잡아야 한다.
            ee_task_control(false, true);
            pos_des_pub();
            pos_cur_pub();
        }

        // pick-and-place sequence - disabled along with the gripper; palpation
        // never grasps, so the whole grasp/transport state machine is dead code.
#if 0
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
#endif

        state_.tau_des = data_.M * state_.ddq_des + data_.nle;
        robot_command();

        rclcpp::spin_some(g_node);
        loop_rate.sleep();
    }

    rclcpp::shutdown();
    return 0;
}

/**
 * 자세별 상수를 고른다. 서 있는 마네킹과 엎드린 마네킹은 등 법선이 90도 다르고,
 * 카메라가 등을 담는 관절 자세도 다르다.
 *
 * 엎드린 자세의 LOOK 값은 손으로 찾지 않고 풀었다. 조건은 (1) 손목 카메라를
 * spine2 위 600mm에 두고 (2) 시선을 월드 -z로 내리고 (3) 이미지 가로축을
 * 월드 -y(누운 몸의 길이 방향)에 맞추는 것이다 - 가로 화각이 더 넓어서 척추를
 * 가로로 눕혀야 같은 거리에서 더 많이 담긴다.
 *
 * 조건 여섯 개를 least_squares로 맞추고, 7자유도라 남는 해들 중 Home에서 가장 덜
 * 움직이는 것을 골랐다(가중합으로 풀면 베이스가 반 바퀴 도는 해가 뽑힌다).
 * 결과는 카메라 오차 0.56mm, 자세 오차 0.007도, Home에서 최대 관절이동 79도.
 *
 * 600mm는 팔의 한계다. 베드 0.55m 위 등이 z=0.841이고, 0.65m 이상으로 올리면
 * 조건을 만족하는 해가 아예 안 나온다. NLF에는 멀수록 좋으므로 닿는 최대를 쓴다.
 * 450mm로 풀었을 때는 등이 화면을 꽉 채워 NLF가 관절을 하나도 못 짚었다.
 *
 * 마네킹 배치나 베드 높이가 바뀌면 다시 풀어야 한다. 검산은 이 자세에서 프로브
 * 볼이 등 위에 뜬 채(접촉 0) 프로브 축이 등 법선과 0.1도 안에 드는지로 한다.
 */
void set_posture(const std::string & posture)
{
    if (posture == "prone") {
        back_normal_world_ = kBackNormalProne;
        Home3 << -5.5, 29.8, 10.4, 26.4, -6.2, 124.0, 0.1;
        palp_skip_home_ = true;
        // 여유자유도를 LOOK 자세 쪽으로 붙잡아 둔다. 그 자세는 팔꿈치가 몸
        // 위로 서 있고 접촉이 0인 것을 확인해 둔 형상이다.
        for (int i = 0; i < GEN3_DOF; i++)
            palp_nullspace_ref_(i) = Home3(i) * M_PI / 180.;
        palp_nullspace_hold_ = true;
    } else {
        back_normal_world_ = kBackNormalStand;
        // Home3는 위에서 이미 서 있는 값으로 채워져 있다.
        palp_skip_home_ = false;
        palp_nullspace_hold_ = false;
    }
    admittance_press_dir_ = back_normal_world_;
    cout << "[자세] " << posture << " - 등 법선 "
         << back_normal_world_.transpose() << ", LOOK " << Home3.transpose() << endl;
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
    for (int i = 0; i < GEN3_DOF; i++) {
        // 널스페이스에 감쇠만 있으면 여유자유도가 아무 데로나 흘러간다. 손끝
        // 과제는 만족하면서 팔꿈치가 마네킹을 관통하는 형상이 그렇게 나온다 -
        // 팔 링크는 전부 class="viz"(contype=0)라 시뮬레이터가 막아주지도
        // 않는다. 그래서 엎드린 자세에서는 확인해 둔 형상(LOOK) 쪽으로 약하게
        // 끌어당긴다.
        //
        // 실측(2026-08-10, 쓸기 경로 10등분, 링크 선분 <-> 몸 충돌조각 중심):
        // 최악 여유가 편향 없이 3mm, 편향을 넣으면 18mm. 대가는 손끝 위치오차
        // 7mm인데 그건 어드미턴스가 힘으로 닫는 크기다.
        //
        // 이건 구속이 아니라 편향이다. 목표가 이 형상에서 멀면 여전히
        // 뚫는다. 확실히 막으려면 팔 링크에 캡슐 충돌을 줘야 하는데, 그러면 링크
        // 접촉이 토크 잔차에 실려 "어느 접촉이 프로브 것인가"를 먼저 갈라야 한다.
        // 팔이 모바일 매니퓰레이터로 교체될 예정이라 캡슐은 그때 한 번만 만든다.
        const double hold = palp_nullspace_hold_
            ? -kNullspaceKp * (state_.q(i) - palp_nullspace_ref_(i)) : 0.0;
        ddq_posture(i) = hold - posture_Kd(i) * state_.v(i);
    }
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
                // for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_OPEN[i];
                cout << "\nPick-and-place reset\n" << endl; break;
            case 'f':
                // for (int i = 0; i < GRIPPER_DOF; i++) gripper_q_des_[i] = GRIPPER_OPEN[i];
                cout << "\nGripper Open (no-op: probe is fixed)\n" << endl; break;
            // iCIRLab도 어드미턴스를 'c'에 걸어둔다. 원래 여기 있던 그리퍼
            // 닫기는 프로브로 바뀐 뒤 no-op이었다. 모드가 아니라 토글이라
            // 조그하는 중에도 켜져 있는다.
            case 'c':
                admittance_enabled_ = !admittance_enabled_;
                if (admittance_enabled_) {
                    admittance_start_time_ = time_;
                    admittance_calibrated_ = false;
                    admittance_bias_.setZero();
                    // 껐다 켜는 사이의 이동은 어드미턴스가 만든 것이 아니다.
                    // 아래 모드 전환의 chg_flag_로도 가려지지만 그건 우연이라,
                    // 켜는 자리에서 직접 버린다.
                    admittance_forget_tangential();
                    // 관절 공간 모드(중력/홈 등)에서는 ee_task_control이 안
                    // 돌아 H_ee_ref_를 밀어도 아무 일이 없다. 켜자마자 의미가
                    // 있도록 제자리 유지 모드로 들여보낸다. 이후 조그를 하면
                    // 모드는 바뀌지만 어드미턴스는 켜진 채로 남는다.
                    ctrl_mode_ = 21; chg_flag_ = true;
                    cout << "\n[어드미턴스] ON" << endl;
                } else {
                    // 힘 추종도 같이 내린다. 어드미턴스가 꺼진 채 목표 힘만
                    // 남아 있으면 다음에 켤 때 팔이 곧장 전진한다.
                    admittance_force_track_ = false;
                    cout << "\n[어드미턴스] OFF" << endl;
                }
                break;
            // 목표 접촉력 추종 on/off. 어드미턴스가 켜져 있어야 의미가 있다.
            // 켜면 목표 힘이 0에서 kAdmittanceTargetForce까지 램프로 올라가고,
            // 안 닿았으면 오차가 음수라 팔이 등을 찾아 스스로 전진한다.
            case 'x':
                if (!admittance_enabled_) {
                    cout << "\n[어드미턴스] 꺼져 있습니다 - c 먼저" << endl;
                    break;
                }
                admittance_force_track_ = !admittance_force_track_;
                if (admittance_force_track_) {
                    admittance_track_start_time_ = time_;
                    cout << "\n[힘추종] ON -> " << kAdmittanceTargetForce << "N" << endl;
                } else {
                    cout << "\n[힘추종] OFF" << endl;
                }
                break;
            // 촉진 시퀀스 전체를 한 번에 돌린다. 누르면 시작, 다시 누르면 중단.
            case 'p':
                if (palp_state_ != PALP_IDLE) {
                    palp_state_ = PALP_IDLE;
                    admittance_sweep_ = false;
                    admittance_force_track_ = false;
                    admittance_enabled_ = false;
                    cout << "\n[촉진] 중단" << endl;
                } else {
                    ctrl_mode_ = 4; chg_flag_ = true;      // home3 = 등이 보이는 자세
                    palp_state_ = PALP_LOOK;
                    palp_state_time_ = time_;
                    cout << "\n[촉진] 시작" << endl;
                }
                break;
            // 척추를 따라 쓸어내리기. 인식이 준 궤적을 따라가고, 궤적이 없으면
            // 월드 -z로 내려간다. 어드미턴스가 꺼져 있으면 목표를 밀 곳이 없다.
            case 'b':
                if (!admittance_enabled_) {
                    cout << "\n[어드미턴스] 꺼져 있습니다 - c 먼저" << endl;
                    break;
                }
                admittance_sweep_ = !admittance_sweep_;
                if (admittance_sweep_) {
                    admittance_sweep_travel_ = 0.0;
                    if (spine_path_.size() >= 2) {
                        const Eigen::Vector3d ball = H_ee_ref_.translation()
                            + H_ee_ref_.rotation() * kProbePivotOffset;
                        admittance_path_s_ = spine_path_closest_s(ball);
                        cout << "\n[spine] 궤적 " << admittance_path_s_ * 1000.0
                             << "mm 지점에서 시작 (전체 " << spine_path_length() * 1000.0
                             << "mm)" << endl;
                    }
                }
                cout << "\n[쓸기] " << (admittance_sweep_ ? "ON" : "OFF") << endl;
                break;
            // 바이어스 재보정. 0점은 찍은 그 자세에서만 유효하다 - 잔차에 남은
            // 오차의 대부분이 정지 마찰이라 자세가 바뀌면 어긋나고, 접촉이 없는데도
            // 목표가 밀려 팔이 닿기 전에 도망간다. iCIRLab도 자동 재보정을 빼고
            // 수동을 택했다(panda_husky_hqp.cpp:998).
            //
            // 사용법: 접촉 직전 자세까지 조그한 뒤 여기서 재보정한다.
            case 'z':
                if (admittance_enabled_) {
                    admittance_start_time_ = time_;
                    admittance_calibrated_ = false;
                    admittance_bias_.setZero();
                    cout << "\n[어드미턴스] 영점 재보정" << endl;
                } else {
                    cout << "\n[어드미턴스] 꺼져 있습니다 - c 먼저" << endl;
                }
                break;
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

/**
 * force_signals_plugin이 보낸 mjData 신호를 블록별로 받아둔다.
 *
 * 블록 위치는 layout.dim에서 읽는다. 오프셋을 발행 쪽과 수신 쪽에 각각
 * 적어두면 언젠가 한쪽만 고쳐져서 조용히 엉뚱한 값으로 잔차를 계산하게 된다.
 */
void ForceSignalsCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
    size_t offset = msg->layout.data_offset;
    for (const auto & dim : msg->layout.dim) {
        const size_t size = static_cast<size_t>(dim.size);
        if (offset + size > msg->data.size()) break;

        Eigen::VectorXd * target = nullptr;
        if (dim.label == "qacc")                 target = &mj_qacc_;
        else if (dim.label == "qfrc_actuator")   target = &mj_qfrc_actuator_;
        else if (dim.label == "qfrc_passive")    target = &mj_qfrc_passive_;
        else if (dim.label == "qfrc_constraint") target = &mj_qfrc_constraint_;
        else if (dim.label == "probe_ft_site")   target = &mj_probe_ft_;

        if (target) {
            target->resize(size);
            for (size_t i = 0; i < size; i++) (*target)(i) = msg->data[offset + i];
        }
        offset += size;
    }
    force_signals_ready_ = true;
}

/**
 * 토크 잔차로 외력을 추정하고, 정답과 나란히 발행한다.
 *
 * 정답: qfrc_passive를 빼고 나면 잔차는 MuJoCo의 qfrc_constraint와 같아야 한다
 * (M*qacc = qfrc_actuator + qfrc_passive - qfrc_bias + qfrc_constraint 에서
 * 바로 나온다). 시뮬레이터가 직접 준 값이라, 우리 Pinocchio 잔차가 여기서
 * 벗어나는 만큼이 곧 URDF-MJCF 모델 불일치의 크기다.
 *
 * 잔차를 그대로 손끝으로 옮긴다. 관절 마찰을 걸러내는 단계가 여기 있었으나
 * 실측에 전제가 깨져서 뺐다(force_estimator.hpp의 폐기 주석). 마찰과 모델
 * 불일치는 둘 다 그 자세에서 거의 상수라, 어드미턴스의 영점 재보정이 한꺼번에
 * 지운다. 접촉이 없을 때 tip_wrench가 0이 아닌 것은 정상이고, 중요한 것은
 * 절대값이 아니라 영점 대비 변화량이다.
 *
 * tau로 명령값(state_.tau_des)이 아니라 MuJoCo의 qfrc_actuator를 쓴다.
 * 명령은 다음 스텝에 적용될 값이라 이번 qacc를 만든 토크가 아니다.
 */
void publish_force_estimate()
{
    if (!force_signals_ready_) return;
    if (mj_qacc_.size() != GEN3_DOF || mj_qfrc_actuator_.size() != GEN3_DOF) return;
    if (mj_qfrc_passive_.size() != GEN3_DOF) return;

    // damping은 Pinocchio의 nle에 없으므로 빼준다. 접촉과 무관한 이미 아는
    // 항이라, 안 빼면 통째로 가짜 외력이 된다.
    const Eigen::VectorXd residual = icir_tutorial_pinocchio::jointExternalTorque(
        data_.M, data_.nle, mj_qacc_, mj_qfrc_actuator_, mj_qfrc_passive_);

    // 정답이 준비된 경우에만 오차를 낸다.
    Eigen::VectorXd reference = Eigen::VectorXd::Zero(GEN3_DOF);
    if (mj_qfrc_constraint_.size() == GEN3_DOF) {
        reference = mj_qfrc_constraint_;
    }

    // 자코비안은 ee_task_control이 쓰는 것과 같은 제어 프레임(m_frame_id)으로
    // 잡는다. LOCAL이므로 나오는 힘도 그 프레임에 실리고, 그래야 어드미턴스가
    // 만든 오프셋을 H_ee_ref_에 그대로 합성할 수 있다. 프로브 끝 프레임을
    // 쓰면 방향이 EndEffector 조인트의 x축 180도 회전만큼 어긋난다.
    // (힘 벡터 자체는 기준점과 무관하므로 크기는 어느 쪽이든 같다.)
    robot_->frameJacobianLocal(data_, m_frame_id, m_J_local_);
    const Eigen::VectorXd wrench = icir_tutorial_pinocchio::tipWrench(m_J_local_, residual);
    tip_wrench_ = wrench;
    tip_wrench_ready_ = true;

    std_msgs::msg::Float64MultiArray msg;
    auto add_block = [&msg](const std::string & label, const Eigen::VectorXd & values) {
        std_msgs::msg::MultiArrayDimension dim;
        dim.label  = label;
        dim.size   = static_cast<uint32_t>(values.size());
        dim.stride = dim.size;
        msg.layout.dim.push_back(dim);
        for (int i = 0; i < values.size(); i++) msg.data.push_back(values(i));
    };
    add_block("residual", residual);
    add_block("reference", reference);
    add_block("error", residual - reference);
    add_block("tip_wrench", wrench);

    // 어드미턴스가 단계마다 무엇을 보고 있는지. 반응이 없을 때 원본 힘이
    // 작은 건지, 바이어스가 먹은 건지, 데드밴드가 자른 건지 구분하려면
    // 중간값이 보여야 한다.
    Eigen::VectorXd admittance(14);
    admittance << (admittance_enabled_ ? 1.0 : 0.0),
                  (admittance_calibrated_ ? 1.0 : 0.0),
                  admittance_compensated_,
                  admittance_after_deadband_,
                  admittance_speed_,
                  admittance_normal_force_,   // 누름 방향 실측 힘
                  admittance_target_,         // 램프 적용된 목표 힘
                  admittance_dir_tilt_deg_,   // 누름 방향이 -x에서 기운 각도
                  admittance_sweep_travel_,   // 명령한 접선 이동 누적 [m]
                  (admittance_sweep_ ? 1.0 : 0.0);
    add_block("admittance", admittance);

    force_estimate_pub_->publish(msg);

    // 그래프용 스칼라. 목표와 추정은 어드미턴스가 쓰는 값 그대로이고, 실측은
    // 프로브 센서 크기에서 자중을 뺀 것이다 - 센서는 프로브와 손목 사이에
    // 걸려서 안 닿아도 자중만큼은 항상 읽힌다.
    // 셋 다 같은 크기로 자른다 - 이유는 kForcePlotClampN 주석 참고.
    auto for_plot = [](double value) {
        return std::max(-kForcePlotClampN, std::min(kForcePlotClampN, value));
    };
    std_msgs::msg::Float64 scalar;
    scalar.data = for_plot(admittance_target_);
    force_target_pub_->publish(scalar);
    scalar.data = for_plot(admittance_normal_force_);
    force_estimated_pub_->publish(scalar);
    if (mj_probe_ft_.size() >= 3) {
        scalar.data = for_plot(mj_probe_ft_.head<3>().norm() - kProbeWeightN);
        force_measured_pub_->publish(scalar);
    }
}

/// 궤적 전체 길이 [m].
double spine_path_length()
{
    double total = 0.0;
    for (size_t i = 1; i < spine_path_.size(); i++)
        total += (spine_path_[i] - spine_path_[i - 1]).norm();
    return total;
}

/// 진행 거리 s에 해당하는 궤적 위 점. 범위를 벗어나면 양 끝으로 잘린다.
Eigen::Vector3d spine_path_point(double s)
{
    if (spine_path_.empty()) return Eigen::Vector3d::Zero();
    if (s <= 0.0) return spine_path_.front();
    for (size_t i = 1; i < spine_path_.size(); i++) {
        const double seg = (spine_path_[i] - spine_path_[i - 1]).norm();
        if (s <= seg) return spine_path_[i - 1] + (spine_path_[i] - spine_path_[i - 1]) * (s / seg);
        s -= seg;
    }
    return spine_path_.back();
}

/**
 * 점 p에 가장 가까운 궤적 위 진행 거리.
 *
 * 스윕을 켠 자리에서 이어가기 위해 필요하다. 궤적 처음으로 되돌아가면 팔이
 * 목 뒤까지 훑고 내려오게 된다.
 */
double spine_path_closest_s(const Eigen::Vector3d & p)
{
    double best_s = 0.0, best_d = std::numeric_limits<double>::max(), acc = 0.0;
    for (size_t i = 1; i < spine_path_.size(); i++) {
        const Eigen::Vector3d a = spine_path_[i - 1], b = spine_path_[i];
        const Eigen::Vector3d ab = b - a;
        const double seg = ab.norm();
        if (seg < 1e-9) continue;
        double t = (p - a).dot(ab) / (seg * seg);
        t = std::min(1.0, std::max(0.0, t));
        const double d = (p - (a + ab * t)).norm();
        if (d < best_d) { best_d = d; best_s = acc + t * seg; }
        acc += seg;
    }
    return best_s;
}

/**
 * 접선 억제의 기준점을 버린다. 어드미턴스 밖에서 H_ee_ref_를 옮긴 쪽이 부른다.
 *
 * 접선 억제는 두 틱의 기준점 차이 중 명령하지 않은 접선 성분을 되빼는 구조다
 * (admittance_update 끝부분). 어드미턴스가 만들지 않은 이동 - 촉진 시퀀스가
 * 목표를 궤적 꼭대기로 점프시키는 것 같은 - 이 끼면 그것까지 지워버린다.
 * 기준점을 무효로 두면 다음 틱이 새 위치에서 다시 시작하므로 그 점프는 빠진다.
 */
void admittance_forget_tangential()
{
    admittance_ball_prev_valid_ = false;
}

/**
 * 어드미턴스: 추정 외력에 따라 목표 자세를 밀어낸다.
 *
 * iCIRLab icir_phri_panda_husky의 ctrl_mode_==21 이식
 * (panda_husky_hqp.cpp:953-991). 세 겹으로 마찰을 우회한다:
 *
 *   1. 바이어스 스냅샷 - 'c'/'z'를 누른 0.5초 뒤의 추정값을 통째로 0점으로
 *      삼는다. 자동 재보정은 없다(헤더의 상수 주석 참고). 자세를 크게 바꾸면
 *      사람이 'z'로 다시 찍어야 한다.
 *   2. 데드밴드 - 남은 잔여분 중 크기 1N 이하를 버린다.
 *   3. 작은 이득 + 속도 상한 - 목표를 미는 속도가 조그보다 느려서 사용자가
 *      언제든 손으로 이길 수 있다.
 *
 * ctrl_mode_와 무관하게 매 루프 돌아간다. 조그로 움직이는 중에도 켜져 있어야
 * 접근과 접촉이 한 컨트롤러로 이어진다(설계 문서 3.1).
 *
 * 조그 직후 2초간은 SE3Cubic이 보간 중이라 여기서 민 H_ee_ref_가 감쇠되어
 * 반영된다. 제자리 유지 모드(21)는 duration이 0이라 처음부터 온전히 반영된다.
 */
void admittance_update()
{
    if (!admittance_enabled_) return;
    if (!tip_wrench_ready_ || tip_wrench_.size() < 6) return;

    // 조그가 H_ee_ref_를 새로 잡으면 그 이동은 사용자가 지시한 것이므로
    // 접선 억제 대상이 아니다. chg_flag_인 이번 틱에는 모드 블록이 아직 안 돌아
    // H_ee_ref_가 옛 값이고 조그는 그 뒤에 적용되므로, 두 틱을 쉬어야 조그 이동이
    // 지워지지 않는다.
    if (chg_flag_) admittance_jog_skip_ = 2;

    const Eigen::Vector3d force = tip_wrench_.head<3>();

    if (!admittance_calibrated_) {
        if (time_ - admittance_start_time_ > kAdmittanceCalibrationDelay) {
            admittance_bias_ = force;
            admittance_calibrated_ = true;
            cout << "\n[admittance] 바이어스 보정: " << admittance_bias_.transpose() << endl;
        }
        // 보정 전에는 목표를 건드리지 않는다. 과도 응답에 반응하면 팔이 튄다.
        return;
    }

    const Eigen::Vector3d compensated = force - admittance_bias_;
    admittance_compensated_ = compensated;

    // 누름 방향을 정한다. 힘은 제어 프레임(LOCAL)에 실려 있고 방향 상태는
    // 월드에 두므로, 둘 사이를 여기서 오간다.
    pinocchio::SE3 oMi;
    robot_->framePosition(data_, m_frame_id, oMi);
    const Eigen::Matrix3d R = oMi.rotation();          // local -> world

    // 접촉이 잡히면 실측 반력 방향으로 끌어간다. 그 방향으로 밀면 접선 성분이
    // 스스로 줄어들고, 그 방향으로 투영한 값은 곧 |F|라 제어량이 총 접촉력이
    // 된다. 힘이 작을 땐 방향을 못 믿으므로 알려진 -x를 그대로 쓴다.
    const Eigen::Vector3d compensated_world = R * compensated;
    if (compensated_world.norm() > kAdmittanceDirMinForce) {
        const double alpha = (1.0 / SAMPLING_RATE) / kAdmittanceDirTau;
        admittance_press_dir_ +=
            alpha * (compensated_world.normalized() - admittance_press_dir_);
        admittance_press_dir_.normalize();
    } else {
        // 접촉이 없으면 알려진 법선으로 되돌아간다. 안 되돌리면 마지막 접촉
        // 방향이 남아 다음 접근을 엉뚱한 데로 끌고 간다.
        const double alpha = (1.0 / SAMPLING_RATE) / kAdmittanceDirTau;
        admittance_press_dir_ += alpha * (back_normal_world_ - admittance_press_dir_);
        admittance_press_dir_.normalize();
    }
    admittance_dir_tilt_deg_ =
        std::acos(std::min(1.0, std::max(-1.0, admittance_press_dir_.dot(back_normal_world_))))
        * 180.0 / M_PI;

    const Eigen::Vector3d normal = R.transpose() * admittance_press_dir_;

    // 이 방향 성분만 제어한다. 논문(Xu et al.)의 어드미턴스도 법선 1자유도다.
    // 방향이 반력에 정렬되면 이 값은 사실상 총 접촉력 크기가 된다.
    admittance_normal_force_ = compensated.dot(normal);

    // 목표 힘 램프. 꺼져 있으면 0이고 그러면 아래 식이 iCIRLab의 순응 제어와
    // 정확히 같아진다.
    if (admittance_force_track_) {
        const double ratio = (time_ - admittance_track_start_time_) / kAdmittanceForceRamp;
        admittance_target_ = kAdmittanceTargetForce * std::min(1.0, std::max(0.0, ratio));
    } else {
        admittance_target_ = 0.0;
    }

    // 힘 오차. 부호 확인: 접촉하면 반력이 법선 방향이라 normal_force > 0이다.
    //   목표보다 세게 누르는 중(normal_force > target) -> error > 0 -> 법선
    //   방향(=등에서 멀어지는 쪽)으로 물러난다.
    //   덜 눌렀으면 error < 0 -> 반대로 전진한다.
    // target = 0이면 error = normal_force가 되어 "밀면 물러난다"는 기존 동작
    // 그대로다. 즉 검증된 부호 규약을 안 건드리고 setpoint만 얹은 것이다.
    const double error = admittance_normal_force_ - admittance_target_;
    const double gated = icir_tutorial_pinocchio::noise_elimination(error, kAdmittanceDeadband);
    admittance_after_deadband_ = gated * normal;

    // 속도 = gain * 힘오차 (오프셋에 곱한 dt가 한 틱에 한 번 도는 것으로
    // 약분된다). 상한을 걸어 추정이 튀어도 조그보다 빨라지지 않게 한다.
    Eigen::Vector3d velocity = kAdmittanceGain * admittance_after_deadband_;
    if (velocity.norm() > kAdmittanceMaxSpeed) {
        velocity = velocity.normalized() * kAdmittanceMaxSpeed;
    }
    admittance_speed_ = velocity.norm();

    const double dt = 1.0 / SAMPLING_RATE;
    const Eigen::Vector3d offset = velocity * dt;

    // 적분 방식. 오프셋은 제어 프레임(LOCAL)에 실려 있으므로 우측 곱이다.
    pinocchio::SE3 force_offset = pinocchio::SE3::Identity();
    force_offset.translation() = offset;
    H_ee_ref_ = H_ee_ref_ * force_offset;

    // --- 접선 속도 제어 -----------------------------------------------------
    // 법선 방향은 힘 루프가 자유롭게 쓰고, 접선 방향은 명령한 속도만 허용한다.
    // 절대 위치를 비교하지 않으므로 누적 변위가 방향 잡음에 재분류되는 일이
    // 없다(헤더 주석 참고).
    const Eigen::Vector3d ball_now =
        H_ee_ref_.translation() + H_ee_ref_.rotation() * kProbePivotOffset;

    if (admittance_jog_skip_ > 0) {
        admittance_jog_skip_--;
    } else if (admittance_ball_prev_valid_) {
        // 이번 틱에 실제로 생긴 접선 이동
        Eigen::Vector3d step = ball_now - admittance_ball_prev_;
        step -= step.dot(admittance_press_dir_) * admittance_press_dir_;

        // 명령한 접선 이동. 월드 -z를 그대로 더하면 법선 성분이 섞여 힘 루프와
        // 싸우므로 접선 평면에 투영한다. 표면이 기울수록 실효 하강 속도가
        // 느려지는데, 정규화해서 억지로 맞추면 법선이 거의 -z인 자세에서
        // 방향이 폭주하므로 그냥 둔다.
        Eigen::Vector3d want = Eigen::Vector3d::Zero();
        if (admittance_sweep_) {
            if (spine_path_.size() >= 2) {
                // 궤적을 따라간다. 이번 틱에 진행할 만큼의 점 차이를 이동 명령으로
                // 삼으면, 위의 증분 구조에 그대로 들어간다.
                const double s_next = std::min(admittance_path_s_ + kSweepSpeed * dt,
                                               spine_path_length());
                want = spine_path_point(s_next) - spine_path_point(admittance_path_s_);
                admittance_path_s_ = s_next;
            } else {
                // 궤적이 없으면 예전처럼 월드 -z.
                want = Eigen::Vector3d(0.0, 0.0, -kSweepSpeed) * dt;
            }
            // 법선 성분이 섞이면 힘 루프와 싸우므로 접선 평면에 투영한다.
            want -= want.dot(admittance_press_dir_) * admittance_press_dir_;
            admittance_sweep_travel_ += want.norm();
        }

        H_ee_ref_.translation(H_ee_ref_.translation() - (step - want));
    }
    admittance_ball_prev_ =
        H_ee_ref_.translation() + H_ee_ref_.rotation() * kProbePivotOffset;
    admittance_ball_prev_valid_ = true;
}


/**
 * 촉진 시퀀스. 보기 자세 -> NLF 캡처 -> 접근 -> 접촉 -> 쓸기 -> 후퇴를 한 흐름으로.
 *
 * 단계마다 '무엇을 기다리는가'와 '언제 포기하는가'를 명시한다. 조용히 멈춰
 * 있으면 어디서 막혔는지 알 수 없다.
 *
 * 이동은 전부 기존 ee_task_control + SE3Cubic을 쓴다 - 조그로 이미 검증된
 * 경로이고, 시퀀스가 새로 하는 일은 목표를 어디로 둘지 정하는 것뿐이다.
 */
void palpation_update()
{
    if (palp_state_ == PALP_IDLE) return;

    const double elapsed = time_ - palp_state_time_;
    auto go = [&](PalpationState next, const char * why) {
        palp_state_ = next;
        palp_state_time_ = time_;
        cout << "\n[촉진] " << why << endl;
    };
    auto abort_seq = [&](const char * why) {
        cout << "\n[촉진] 중단: " << why << endl;
        palp_state_ = PALP_IDLE;
        admittance_sweep_ = false;
        admittance_force_track_ = false;
        admittance_enabled_ = false;
    };

    // 프로브가 등을 향하는 자세. 프로브 축은 제어 프레임의 -z이므로 기준 자세의
    // +z가 -x(등에서 나오는 방향)를 향하면 축이 +x, 즉 등 쪽을 향한다.
    //
    // 현재 자세에서 '최소 회전'만 준다. 축 둘레 회전(롤)은 아무 제약이 없는데
    // 자세를 절대값으로 못 박으면 그 자유도까지 임의값으로 끌려가, 손목이
    // 최대 180도를 통째로 돌고 손목 카메라가 뒤집힌다(실측 2026-08-03).
    // 반환 타입을 Matrix3d로 못 박는다. auto로 두면 Eigen이 Product 표현식을
    // 추론하는데, 그 표현식은 toRotationMatrix()가 만든 임시를 참조하므로 람다가
    // 반환하는 순간 댕글링이 되어 쓰레기 행렬이 나온다. 실제로 R_cur와 target은
    // 멀쩡한데 R만 비유한값이 되어 접근이 중단됐다(실측 2026-08-03).
    auto press_pose = [](const Eigen::Matrix3d & R_cur) -> Eigen::Matrix3d {
        return Eigen::Quaterniond::FromTwoVectors(R_cur.col(2), back_normal_world_)
                   .toRotationMatrix() * R_cur;
    };

    switch (palp_state_) {
    case PALP_LOOK:
        // home3 이동이 '끝나고' 카메라가 자리를 잡은 뒤에 캡처를 요청한다.
        // 고정 4초로 뒀더니 큐빅이 아직 도는 중에 찍혀서, 프레임 간 산포가
        // 236~345mm(정상 0.2~5mm)로 튀고 정답오차가 141~172mm까지 벌어졌다
        // (실측 2026-08-03). 움직이는 팔에서 찍은 궤적은 쓸 수 없다.
        if (elapsed > 0.2 && time_ > cubic_.ftime + 1.5) {
            // 구독자 수를 같이 찍는다. "안 온다"의 원인이 뷰어가 없는 것인지
            // 뷰어가 못 잡는 것인지를 이 한 줄이 갈라준다.
            const size_t listeners = capture_req_pub_->get_subscription_count();
            capture_req_pub_->publish(std_msgs::msg::Empty());
            spine_path_fresh_ = false;
            cout << "\n[촉진] NLF 척추 궤적 요청 (수신자 " << listeners << "명)" << endl;
            if (listeners == 0) {
                cout << "        뷰어가 안 떠 있거나 --mode nlf 가 아닙니다." << endl;
            }
            palp_state_ = PALP_CAPTURE;
            palp_state_time_ = time_;
        }
        break;

    case PALP_CAPTURE:
        if (spine_path_fresh_ && spine_path_.size() < 2) {
            abort_seq("뷰어가 쓸 만한 척추 관절을 못 찾음 - 카메라가 등을 보는지 확인");
        } else if (spine_path_fresh_ && spine_path_.size() >= 2) {
            // 데카르트로 바로 가지 않고 관절 공간으로 Home까지 먼저 간다.
            //
            // LOOK 자세(Home3)는 전신을 보려고 물러나 있어서 프로브 볼이
            // x=-0.366, 즉 마네킹 반대편에 있다. 거기서 접근점(x=+0.352)까지
            // 데카르트 직선으로 가면 경로가 로봇 베이스 바로 위(x=0)를 지나고,
            // 그 구간은 팔이 수직으로 서는 어깨 특이자세라 감쇠 유사역행렬이
            // 못 따라간다. 팔이 제자리에서 몸부림치며 접근을 못 하던 원인이다
            // (실측 2026-08-03).
            //
            // Home은 프로브 볼이 (+0.143, -0.025, +1.455)로 이미 마네킹 쪽이고,
            // 축이 정확히 +x라 회전이 0도이며, 접근점까지 0.226m라 베이스 위를
            // 지나지 않는다. 'h' 키와 완전히 같은 경로라 이미 검증돼 있다.
            //
            // 엎드린 자세에서는 그 이유가 사라진다. LOOK이 이미 등 바로 위이고
            // 제어 프레임 +z가 등 법선에서 0.1도밖에 안 벗어나 있다. Home을
            // 거치면 축이 +x로 누워 접근 단계가 자세를 90도 되돌려야 하고, 그
            // 크게 돌아나가는 경로가 링크를 몸통으로 끌고 들어간다.
            if (palp_skip_home_) {
                // 모드 21 진입 블록이 H_ee_ref_/SE3Cubic_을 현재 자세로
                // 초기화한다. APPROACH는 chg_flag_가 남아 있으면 한 틱 쉬므로
                // 초기화가 끝난 뒤에 목표를 쓴다.
                ctrl_mode_ = 21; chg_flag_ = true;
                go(PALP_APPROACH, "궤적 확보 - 등 위에서 바로 접근");
            } else {
                ctrl_mode_ = 1; chg_flag_ = true;
                go(PALP_READY, "궤적 확보 - Home으로 이동");
            }
        } else if (elapsed > kPalpCaptureTimeout) {
            abort_seq(capture_req_pub_->get_subscription_count() == 0
                ? "NLF 궤적이 오지 않음 - 뷰어가 요청을 안 듣고 있습니다"
                : "NLF 궤적이 오지 않음 - 뷰어는 들었으니 그쪽 로그를 보십시오");
        }
        break;

    case PALP_READY:
        // 관절 공간 큐빅이 끝나기를 기다린다. cubic_.ftime은 모드 1의 진입
        // 블록이 세우므로 최소 한 틱은 지나야 유효하다.
        if (elapsed > 0.2 && time_ > cubic_.ftime + 0.5) {
            // chg_flag_를 반드시 같이 세운다. 모드 21의 진입 블록이 H_ee_ref_와
            // SE3Cubic_을 현재 자세로 초기화하는데, 시퀀스는 관절 공간 모드만
            // 거쳐 왔으므로 그 둘이 아직 미초기화 상태다(pinocchio SE3 기본
            // 생성자는 0으로 채우지 않는다). 초기화 없이 ee_task_control이 돌면
            // 쓰레기 행렬에 행렬로그를 취해 노드가 죽는다 - 실측으로 APPROACH가
            // 아예 실행되지 못했다(2026-08-03).
            //
            // 진입 블록이 duration을 0으로 두는 것은 이제 안전하다. SE3Cubic이
            // duration <= 0을 조기 반환으로 처리한다.
            ctrl_mode_ = 21; chg_flag_ = true;
            go(PALP_APPROACH, "Home 도달 - 데카르트 접근");
        }
        break;

    case PALP_APPROACH: {
        // 모드 21의 진입 블록이 아직 안 돌았으면 한 틱 기다린다. 그 블록이
        // H_ee_ref_/SE3Cubic_을 초기화한 뒤에 목표를 덮어써야 한다.
        if (chg_flag_) break;
        // 궤적 맨 위에서 등 바깥으로 kPalpStandoff만큼 떨어진 점. 아직 안 닿는다.
        const Eigen::Vector3d target =
            spine_path_.front() + back_normal_world_ * kPalpStandoff;
        const Eigen::Matrix3d R_cur = robot_->position(data_, m_joint_id).rotation();
        const Eigen::Matrix3d R = press_pose(R_cur);
        const double turn_deg =
            Eigen::AngleAxisd(R * R_cur.transpose()).angle() * 180.0 / M_PI;
        // 검사를 대입보다 먼저 한다. 반대로 하면 NaN이 들어간 H_ee_ref_가 남은
        // 채로 중단되고, 모드 21은 그대로라 팔이 0토크로 늘어진 채 멈춘다.
        if (!R.allFinite() || !target.allFinite()) {
            // 목표에 NaN이 들어가면 토크가 발산해 팔이 꺾인다. 조용히 진행하는
            // 것보다 여기서 멈추고 어느 값이 깨졌는지 찍는 편이 낫다.
            cout << "\n[촉진] 목표가 비유한값입니다."
                 << "\n        R_cur.col(2) = " << R_cur.col(2).transpose()
                 << "\n        target       = " << target.transpose() << endl;
            // H_ee_ref_는 손대지 않았으므로 모드 21 진입 블록이 찍어둔 현재
            // 자세가 그대로 남는다. 즉 팔은 제자리를 잡고 서 있는다.
            abort_seq("접근 목표 계산 실패");
            break;
        }
        // H_ee_ref_는 제어 프레임 원점 기준이므로 볼 중심 오프셋을 빼준다.
        H_ee_ref_.rotation(R);
        H_ee_ref_.translation(target - R * kProbePivotOffset);
        SE3Cubic_.stime = time_;
        SE3Cubic_.duration = 3.0;
        SE3Cubic_.m_init = robot_->position(data_, m_joint_id);
        // 방금 목표를 통째로 옮겼다. 어드미턴스가 이 점프를 자기가 만든 접선
        // 드리프트로 오해하고 되빼면, 팔이 척추 꼭대기가 아니라 Home 높이 그대로
        // 접근한다. 'p' 전에 'c'로 어드미턴스를 켜둔 경우에 실제로 그렇게 된다.
        admittance_forget_tangential();
        cout << "\n[촉진] 접근 - 자세 " << turn_deg << "도 회전" << endl;
        palp_state_ = PALP_ENGAGE;
        palp_state_time_ = time_;
        break;
    }

    case PALP_ENGAGE: {
        // 2초마다 무엇을 기다리는지 찍는다. 이 단계는 큐빅 -> 영점 -> 힘 램프
        // -> 접촉 탐색으로 이어져 멈춰 있는 것처럼 보이는 구간이 길다. 어디서
        // 걸렸는지 밖에서 보이지 않으면 원인을 못 짚는다.
        const int tick = static_cast<int>(elapsed / 2.0);
        if (tick > palp_engage_tick_) {
            palp_engage_tick_ = tick;
            const Eigen::Vector3d ball =
                H_ee_ref_.translation() + H_ee_ref_.rotation() * kProbePivotOffset;
            cout << "[촉진] 접촉 대기 " << elapsed << "s  어드미턴스="
                 << (admittance_enabled_ ? "on" : "off")
                 << " 영점=" << (admittance_calibrated_ ? "완료" : "대기")
                 << "  목표 " << admittance_target_ << "N  법선힘 "
                 << admittance_normal_force_ << "N  목표까지 "
                 << (spine_path_.front() - ball).norm() * 1000.0 << "mm" << endl;
        }

        // 큐빅이 끝나기를 기다렸다가 어드미턴스를 켠다. 움직이는 중에 영점을
        // 찍으면 관성항이 0점에 섞인다.
        if (elapsed > 3.5 && !admittance_enabled_) {
            admittance_enabled_ = true;
            admittance_start_time_ = time_;
            admittance_calibrated_ = false;
            admittance_bias_.setZero();
            // 기준점은 어드미턴스가 마지막으로 켜져 있던 시점의 것이다. 그 사이
            // 조그로 팔이 어디로 갔든 첫 접선 스텝이 그 변위 전체가 되어
            // 1ms 만에 목표를 옆으로 끌어당긴다.
            admittance_forget_tangential();
            cout << "[촉진] 어드미턴스 on - 영점 " << kAdmittanceCalibrationDelay
                 << "s 후" << endl;
        }
        if (admittance_calibrated_ && !admittance_force_track_) {
            admittance_force_track_ = true;
            admittance_track_start_time_ = time_;
            cout << "[촉진] 힘 추종 on - " << kAdmittanceForceRamp << "s 램프" << endl;
        }
        if (admittance_force_track_ && admittance_target_ >= kAdmittanceTargetForce &&
            std::abs(admittance_normal_force_ - admittance_target_) < kPalpForceTolerance) {
            admittance_sweep_ = true;
            admittance_sweep_travel_ = 0.0;
            palp_sweep_pct_ = -1;
            palp_lost_contact_ = 0.0;
            palp_engage_tick_ = -1;
            admittance_path_s_ = spine_path_closest_s(
                H_ee_ref_.translation() + H_ee_ref_.rotation() * kProbePivotOffset);
            go(PALP_SWEEP, "목표 힘 도달 - 척추를 따라 쓸기 시작");
        } else if (elapsed > kPalpEngageTimeout) {
            abort_seq("목표 힘에 도달하지 못함");
        }
        break;
    }

    case PALP_SWEEP: {
        // 진행률과 접촉 상태를 같이 남긴다. "중간에 끊겼다"가 궤적이 끝난
        // 것인지, 접촉을 놓친 것인지, 힘이 빠진 것인지 로그로 갈려야 한다.
        const double total = spine_path_length();
        // size() >= 2 는 길이가 0보다 크다는 뜻이 아니다. 같은 점이 두 번
        // 들어온 궤적이면 total이 0이라 아래 나눗셈이 inf가 되고, int 변환은
        // 미정의 동작이다. 그런 궤적으로는 쓸기 자체가 성립하지 않는다.
        if (total < 1e-6) {
            admittance_sweep_ = false;
            admittance_force_track_ = false;
            abort_seq("척추 궤적 길이가 0 - 쓸어내릴 구간이 없습니다");
            break;
        }
        const int pct = static_cast<int>(admittance_path_s_ / total * 5.0) * 20;
        if (pct > palp_sweep_pct_) {
            palp_sweep_pct_ = pct;
            cout << "[촉진] 쓸기 " << pct << "%  (" << admittance_path_s_ * 1000.0
                 << "/" << total * 1000.0 << "mm)  법선힘 " << admittance_normal_force_
                 << "N" << endl;
        }
        // 접촉을 놓치면 힘 루프가 다시 찾아 들어가는데, 그 사이에도 궤적은
        // 시간으로 진행한다. 얼마나 오래 떠 있었는지 알아야 원인이 잡힌다.
        if (std::abs(admittance_normal_force_) < kAdmittanceDeadband) {
            palp_lost_contact_ += 1.0 / SAMPLING_RATE;
        } else {
            palp_lost_contact_ = 0.0;
        }
        if (palp_lost_contact_ > 2.0) {
            cout << "[촉진] 접촉을 2초 이상 놓침 (법선힘 " << admittance_normal_force_
                 << "N) - 계속 진행합니다" << endl;
            palp_lost_contact_ = 0.0;
        }
        if (admittance_path_s_ >= total - 1e-6) {
            admittance_sweep_ = false;
            admittance_force_track_ = false;   // 목표 0 = 순응, 힘이 알아서 빠진다
            go(PALP_RETRACT, "궤적 끝 - 후퇴");
        }
        break;
    }

    case PALP_RETRACT:
        // 순응 모드라 접촉력이 남아 있으면 어드미턴스가 스스로 물러난다. 그
        // 위에 법선 바깥으로 조금 더 빼준다.
        if (elapsed < 2.0) {
            H_ee_ref_.translation(
                H_ee_ref_.translation() + admittance_press_dir_ * 0.02 * (1.0 / SAMPLING_RATE));
        } else {
            admittance_enabled_ = false;
            palp_state_ = PALP_IDLE;
            cout << "\n[촉진] 완료" << endl;
        }
        break;

    default:
        break;
    }
}

void JointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
{
    for (int i = 0; i < GEN3_DOF; i++) {
        state_.q(i) = msg->position[i];
        state_.v(i) = msg->velocity[i];
    }
#if 0  // Gripper joint states - these indices are past the end of a 7-joint message.
    gripper_q_[0] = msg->position[GEN3_DOF + 0];  // RIGHT_BOTTOM
    gripper_q_[1] = msg->position[GEN3_DOF + 2];  // LEFT_BOTTOM
    gripper_q_[2] = msg->position[GEN3_DOF + 1];  // RIGHT_TIP
    gripper_q_[3] = msg->position[GEN3_DOF + 3];  // LEFT_TIP
    gripper_v_[0] = msg->velocity[GEN3_DOF + 0];
    gripper_v_[1] = msg->velocity[GEN3_DOF + 2];
    gripper_v_[2] = msg->velocity[GEN3_DOF + 1];
    gripper_v_[3] = msg->velocity[GEN3_DOF + 3];
#endif
}

void robot_command()
{
    robot_command_msg_.mode = 1;
    robot_command_msg_.header.stamp = g_node->get_clock()->now();
    robot_command_msg_.time = time_;
    if (!state_.tau_des.allFinite()) {
        robot_command_msg_.torque.assign(GEN3_DOF, 0.0);
        robot_command_msg_.position.assign(GEN3_DOF, 0.0);
        robot_command_pub_->publish(robot_command_msg_);
        return;
    }
    const double tau_max = 200.0;
    for (int i = 0; i < GEN3_DOF; i++)
        robot_command_msg_.torque[i] = std::clamp(state_.tau_des(i), -tau_max, tau_max);

#if 0  // Gripper torque control - no gripper joints to command.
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
#endif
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
