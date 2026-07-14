#ifndef ICIR_TUTORIAL_PINOCCHIO_SIM_HPP
#define ICIR_TUTORIAL_PINOCCHIO_SIM_HPP

// Pinocchio Header
#include <pinocchio/fwd.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/compute-all-terms.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/centroidal.hpp>

// Utility Header
#include "../utility/urdf_to_pin.hpp"
#include "../utility/math_functions.hpp"

// Mujoco MSG Header (ROS 2)
#include "mujoco_ros2_control_msgs/msg/joint_set.hpp"

// ROS 2 Headers
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/u_int8.hpp"
#include "std_msgs/msg/int64.hpp"
#include "std_msgs/msg/int32.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/transform.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/wrench.hpp"
#include "geometry_msgs/msg/pose.hpp"

// SYSTEM Header
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#include <iostream>
#include <Eigen/Core>

using namespace Eigen;
using namespace std;
using namespace pinocchio;

#define SAMPLING_RATE 1000
#define GEN3_DOF 7
#define GRIPPER_DOF 2
#define GRIPPER_KP 50.0
#define GRIPPER_KD 5.0
#define MAX_GRIPPER_TORQUE 1.0
const double GRIPPER_OPEN[2]  = { 0.8, -0.8};
const double GRIPPER_CLOSE[2] = { 0.0,  0.0};

/////////////////////////// ROS Setting ////////////////////////////////////////////////    



inline rclcpp::Publisher<std_msgs::msg::String>::SharedPtr mujoco_command_pub_;
inline rclcpp::Publisher<mujoco_ros2_control_msgs::msg::JointSet>::SharedPtr robot_command_pub_;
inline rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr mujoco_run_pub_;
inline rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pos_des_pub_;
inline rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pos_cur_pub_;

inline rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr jointState;
inline rclcpp::Subscription<std_msgs::msg::String>::SharedPtr mujoco_command_sub;
inline rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr mujoco_time_sub;
inline rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr click_sub_;
inline rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr click_selpnt_sub_;

inline mujoco_ros2_control_msgs::msg::JointSet robot_command_msg_;

/////////////////////////// pinocchio & mujoco Setting /////////////////////////////////
typedef pinocchio::Model Model;
typedef pinocchio::Data Data;
typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

#if GEN3_DOF == 6    
    typedef struct State {   
        Vector6d q;
        Vector6d v;
        Vector6d q_des;
        Vector6d q_des_pre;
        Vector6d v_des;
        Vector6d ddq_des;
        Vector6d tau_des;
        Data::Matrix6x J;
    } state;  
    typedef struct CubicVar {
        Vector6d q0;
        Vector6d v0;
        double stime;
        double ftime;
    } cubicvar;
    typedef struct SE3CubicVar {
        pinocchio::SE3 m_init;
        pinocchio::SE3 m_goal;    
        double stime;
        double duration;
    } se3cubicvar;    
    inline Vector6d q_target_;
    inline Vector6d posture_Kp, posture_Kd;
    inline Vector6d ee_Kp, ee_Kd;
    inline Eigen::Vector3d ee_Kp_rot, ee_Kd_rot;
    inline Eigen::Vector3d ee_Kp_pos_hold, ee_Kd_pos_hold;
    inline Eigen::Vector3d ee_Kp_rot_hold, ee_Kd_rot_hold;
#else
    typedef struct State {   
        Vector7d q;
        Vector7d v;
        Vector7d q_des;
        Vector7d q_des_pre;
        Vector7d v_des;
        Vector7d ddq_des;
        Vector7d tau_des;
        Data::Matrix6x J;
    } state;  
    typedef struct CubicVar {
        Vector7d q0;
        Vector7d v0;
        double stime;
        double ftime;
    } cubicvar;
    typedef struct SE3CubicVar {
        pinocchio::SE3 m_init;
        pinocchio::SE3 m_goal;    
        double stime;
        double duration;
    } se3cubicvar;    
    inline Vector7d q_target_;
    inline Vector7d posture_Kp, posture_Kd;
    inline Vector6d ee_Kp, ee_Kd;
    inline Eigen::Vector3d ee_Kp_rot, ee_Kd_rot;
    inline Eigen::Vector3d ee_Kp_pos_hold, ee_Kd_pos_hold;
    inline Eigen::Vector3d ee_Kp_rot_hold, ee_Kd_rot_hold;
#endif


inline std::shared_ptr<RobotWrapper> robot_;
inline Model model_;
inline Data data_;
inline SE3 H_ee_, H_ee_ref_;
inline Eigen::VectorXd m_p_;
inline pinocchio::Data::Matrix6x m_J_local_;

inline SE3 m_wMl;
inline Motion m_drift;            
inline Motion m_p_error, m_v_error, m_v_ref, m_a_ref;
inline Eigen::VectorXd m_v, m_a, m_p_error_vec;
inline Eigen::VectorXd m_v_ref_vec, m_a_des;
inline Model::JointIndex m_joint_id;
inline Model::FrameIndex m_frame_id;
inline Model::FrameIndex m_frame_id_ee;

// Control Variable
inline double mujoco_time_ = 0.0, time_ = 0.0;
inline state state_;
inline cubicvar cubic_;
inline se3cubicvar SE3Cubic_;
inline int ctrl_mode_ = 0;
inline bool chg_flag_ = false;
inline Eigen::VectorXd sampleEE_;
inline pinocchio::SE3 m_M_ref;

// Waypoint
inline Vector7d Home, Home2, Home3;

// Gripper state: [0]=RIGHT_BOTTOM, [1]=LEFT_BOTTOM, [2]=RIGHT_TIP, [3]=LEFT_TIP
inline double gripper_q_[4]     = {0.0, 0.0, 0.0, 0.0};
inline double gripper_v_[4]     = {0.0, 0.0, 0.0, 0.0};
inline double gripper_q_des_[GRIPPER_DOF] = {0.0, 0.0};

// Pick-and-place
inline int    pp_state_ = 0;
inline double pp_phase_stime_ = 0.0;
inline SE3    pp_pick_pose_;
inline SE3    pp_place_pose_;

void keyboard_event();
void ee_task_control(bool rot_boost = false, bool rot_hold = false);
void pos_des_pub();
void pos_cur_pub();
void clickCallback(const geometry_msgs::msg::Pose::SharedPtr msg);
void clickSelpntCallback(const geometry_msgs::msg::Point::SharedPtr msg);


inline bool _kbhit()
{
    termios term;
    tcgetattr(0, &term);

    termios term2 = term;
    term2.c_lflag &= ~ICANON;
    tcsetattr(0, TCSANOW, &term2);

    int byteswaiting;
    ioctl(0, FIONREAD, &byteswaiting);

    tcsetattr(0, TCSANOW, &term);

    return byteswaiting > 0;
}

inline double wrapRadiansFromMinusPiToPi(double rad_not_wrapped)
{
    bool properly_wrapped = false;    
    do 
    {
        if (rad_not_wrapped > M_PI)
        {            
            rad_not_wrapped -= 2.0*M_PI;
        }
        else if (rad_not_wrapped < -M_PI)
        {         
            rad_not_wrapped += 2.0*M_PI;
        }
        else
        {
            properly_wrapped = true;
        }
    } while(!properly_wrapped);
    return rad_not_wrapped;
}


void simCommandCallback(const std_msgs::msg::String::SharedPtr msg);
void simTimeCallback(const std_msgs::msg::Float32::SharedPtr msg);
void JointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
void robot_command();

#endif // ICIR_TUTORIAL_PINOCCHIO_SIM_HPP