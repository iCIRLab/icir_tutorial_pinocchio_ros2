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
#include "std_msgs/msg/float64.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/empty.hpp"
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
#include <fstream>
#include <sstream>
#include <limits>
#include <vector>
#include <string>
#include <Eigen/Core>
#include <Eigen/Geometry>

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

inline rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr force_estimate_pub_;

// 그래프용 스칼라 세 개. /icir/force_estimate는 Float64MultiArray라 rqt_plot에서
// data[9] 같은 인덱스로 짚어야 하는데, 블록 구성이 바뀔 때마다 인덱스가 밀려
// 조용히 엉뚱한 값을 그리게 된다. 이름이 붙은 토픽으로 따로 낸다.
//
//   target    목표 힘 (램프 적용)
//   estimated 우리가 토크 잔차로 추정한 법선 힘  <- 제어에 쓰는 값
//   measured  프로브 힘센서가 잰 실제 접촉력      <- 시뮬레이터만 아는 정답
//
// 셋을 같이 그리면 "20N을 목표로 했고, 그렇게 추정했고, 실제로 그렇게 눌렸나"가
// 한 화면에서 갈린다.
inline rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr force_target_pub_;
inline rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr force_estimated_pub_;
inline rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr force_measured_pub_;

// 프로브 힘센서 값(site 프레임 6D). 접촉력 = |힘| - 프로브 자중.
inline Eigen::VectorXd mj_probe_ft_;

// MJCF의 프로브 질량 x 중력. 아무것도 안 닿아도 센서가 읽는 크기라 접촉력의
// 기준선이다. force_monitor.py의 PROBE_WEIGHT_N과 같은 값이어야 한다.
inline constexpr double kProbeWeightN = 0.085 * 9.81;

// 그래프용 스칼라 세 개를 이 크기로 자른다. rqt_plot이 y축을 '지금까지 받은 모든
// 표본'의 최소/최대로 잡아서(SCALE_ALL), 한 틱만 수천 N이 튀어도 그 창은 세션이
// 끝날 때까지 그 축을 붙들고 20N 신호를 바닥에 눕혀 놓는다. 축을 고정하는 실행
// 인자는 없다. 자르지 않은 값은 /icir/force_estimate의 tip_wrench로 그대로 나간다.
inline constexpr double kForcePlotClampN = 50.0;

inline rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr jointState;
inline rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr force_signals_sub_;

// force_signals_plugin이 보낸 mjData 신호. Pinocchio의 M/nle과 짝지어 토크
// 잔차를 만든다. joint_states에는 없는 값들이다.
inline Eigen::VectorXd mj_qacc_;
inline Eigen::VectorXd mj_qfrc_actuator_;
inline Eigen::VectorXd mj_qfrc_passive_;
inline Eigen::VectorXd mj_qfrc_constraint_;
inline bool force_signals_ready_ = false;

// 매 루프 갱신되는 외력 추정값. ee_task_control이 쓰는 제어 프레임(m_frame_id,
// Actuator7)에 실려 있어서 H_ee_ref_에 그대로 합성할 수 있다.
inline Eigen::VectorXd tip_wrench_;
inline bool tip_wrench_ready_ = false;

// --- 어드미턴스 접촉 제어 ---------------------------------------------------
// iCIRLab icir_phri_panda_husky의 ctrl_mode_==21을 이식한 것이다.

// 목표를 미는 속도의 힘당 비율 [m/s per N]. 오프셋은 매 틱 gain*dt*F만큼
// 쌓이므로 dt가 약분되어 속도 = gain*F가 된다. 즉 이 값이 곧 "1N당 몇 m/s".
//
// iCIRLab의 Dinv_gain_ 선형 성분 0.01을 그대로 썼다가 조그가 아예 안 되는
// 상태를 만들었다. 0.01은 1N당 10mm/s인데, 조그는 50mm를 2초에 가니 25mm/s다.
// 무접촉에서도 모델 오프셋 3.4N이 34mm/s를 만들어 조그보다 빨랐고, 목표가
// 달아나 팔이 관절 한계에 박혔다. 헤더에 "dt가 곱해지므로 실효 이득 1e-5"
// 라고 적어뒀던 건 한 틱의 걸음 크기를 이득으로 착각한 것이다.
//
// 0.002 = 1N당 2mm/s. 목표 접촉력 5N에서 10mm/s로 접근한다.
inline constexpr double kAdmittanceGain = 0.002;

// 속도 상한 [m/s]. 이득만 낮추는 걸로는 부족하다 - 추정 힘은 박혔을 때
// 175N까지 나오고, 그건 이득이 얼마든 조그를 이긴다. 조그(25mm/s)보다 확실히
// 느리게 묶어서 사용자가 언제든 손으로 이길 수 있게 한다.
inline constexpr double kAdmittanceMaxSpeed = 0.02;

// 이 크기 이하의 힘은 마찰과 구분할 수 없어 버린다. iCIRLab과 같은 1.0N.
// 성분별이 아니라 벡터 크기로 판정한다 - 성분별로 자르면 힘이 축에 안 실렸을
// 때 실효 문턱이 최대 sqrt(3)배로 올라가고, 실제로 크기 1.23N짜리가 세 성분
// 모두 1.0 미만이라 통째로 잘린 적이 있다.
inline constexpr double kAdmittanceDeadband = 1.0;

// 모드 진입 후 이만큼 지나서 바이어스를 찍는다. 컨트롤러가 자리를 잡기 전에
// 찍으면 과도 응답이 0점에 섞인다. iCIRLab panda_husky_hqp.cpp:953과 동일.
inline constexpr double kAdmittanceCalibrationDelay = 0.5;

// --- 목표 접촉력 ------------------------------------------------------------
// iCIRLab의 ctrl_mode_==21에는 목표 힘이 없다. Fext - Fext_calibration_을 그대로
// 적분하므로 "힘을 0으로" 만드는 순응(핸드가이딩) 제어다. 촉진은 힘을 유지해야
// 하므로 여기서 setpoint를 얹는다 - 설계 문서가 예고한 "같은 법칙에 0 대신
// 목표 힘".
//
// 20N: Xu et al., Sensors 2026, 26(13), 4115. 추나 기법(안/유/마/고) 전부
// 20N 중심이다. 앞서 쓰던 5N은 근거 없이 잡은 값이었다.
inline constexpr double kAdmittanceTargetForce = 20.0;

// 목표 힘을 0에서 위 값까지 올리는 시간. 계단으로 넣으면 그 순간 오차가 통째로
// 20N이라 목표가 확 튄다. 설계 문서 3.1이 금지하는 불연속이 setpoint 쪽으로
// 되살아나는 것이라, 램프로 넣는다.
inline constexpr double kAdmittanceForceRamp = 3.0;

// 누르는 방향(로봇이 받는 반력의 방향), 월드 좌표. 마네킹이 +x에 서 있고 등이
// 로봇을 향하므로 로봇은 +x로 누르고 반력은 -x로 돌아온다. 설계 문서 3.2의
// "법선은 추정하지 않고 알려진 상수로 고정한다"를 그대로 따른다. 실물 사람으로
// 갈 때 이 한 줄만 추정값으로 바꾼다.
inline const Eigen::Vector3d kBackNormalStand(-1.0, 0.0, 0.0);

// 엎드린 마네킹은 등이 위를 본다. 반력은 아래에서 위로 올라오므로 +z다.
inline const Eigen::Vector3d kBackNormalProne(0.0, 0.0, 1.0);

// 실제로 쓰이는 값. 런치의 posture 인자가 set_posture()로 정한다. 접근 방향,
// 자세 회전, 접촉이 없을 때의 복귀 방향이 전부 여기서 파생된다.
inline Eigen::Vector3d back_normal_world_ = kBackNormalStand;

// 누름 방향 정렬의 시상수 [s]. 접촉 중에는 고정된 -x 대신 실측 반력 방향으로
// 누른다.
//
// 왜: -x로 고정해 누르면 표면이 기울어진 만큼 접선력이 남는다. 실측(2026-08-03)
// 법선 20.95N일 때 총 접촉력 32.10N, 프로브 프레임 전단이 17.96N이었다. 목표보다
// 총 힘이 50~60% 크고 옆으로 미끄러진다.
//
// 반력 방향으로 밀면 접선 성분이 스스로 줄어드는 고정점이 되고, 그 방향 투영값이
// 곧 |F|라 제어량이 총 접촉력이 된다. 설계 문서 3.2가 금지한 것은 인식에서 법선을
// 추정하는 것이지 접촉력에서 얻는 것이 아니다.
//
// 필터가 필요한 이유: 방향은 힘이 작을수록 잡음이 크다. 0.1초면 접근 속도
// (최대 20mm/s)에서 2mm 이동하는 동안 정렬되므로 따라붙기에 충분하다.
inline constexpr double kAdmittanceDirTau = 0.1;

// 이 크기 아래에서는 방향을 못 믿고 알려진 -x를 쓴다. 데드밴드와 같은 값이라
// "제어에 쓰는 힘"과 "방향을 믿는 힘"의 문턱이 하나로 유지된다.
inline constexpr double kAdmittanceDirMinForce = kAdmittanceDeadband;

// 프로브 볼 중심의 제어 프레임(Actuator7) 기준 위치. Pinocchio FK와 MuJoCo FK를
// 대조해 쟀다(볼 중심 -0.112, 반지름 0.022, 끝 site -0.134 = 볼 표면 위의 점).
// 접선 제어가 "구의 중심이 표면을 따라 얼마나 움직였나"를 보는 기준점이다.
inline const Eigen::Vector3d kProbePivotOffset(0.0, 0.0, -0.112);

// 폐기된 기능: 프로브 자세 정렬 (2026-08-03)
//
// press_dir에 프로브 축을 맞춰 돌리는 기능이 있었다. 전단이 28.3N에서 0.3N으로
// 떨어져 목적은 달성했는데, 그 28N 마찰이 프로브를 척추 위에 붙들고 있던 것이라
// 없애자 프로브가 흘러내렸다. 접선을 붙잡는 것은 아래 접선 속도 제어의 몫이다.
// 되살릴 거라면 접선 제어가 검증된 뒤에 그 위에 얹어야 한다.

// --- 접선 속도 제어 / 쓸어내리기 --------------------------------------------
// 하이브리드 힘/위치 제어의 나머지 절반. 법선은 힘 루프가 쓰고, 접선(등 표면
// 위 위치)은 명령한 속도만 허용한다.
//
// 왜 필요한가: 접선을 붙잡는 것이 아무것도 없었다. 기하가 잡아주지도 않는다 - 충돌
// 형상이 볼록 분해라 척추 골짜기가 메워져 오히려 2.1mm 부풀어 있고(이 파일
// 상단 주석), 볼 지름 44mm는 진짜 골짜기가 있어도 능선에 걸터앉는다.
//
// 위치가 아니라 '속도' 수준으로 건다. 이번 틱에 생긴 접선 이동 중 명령한 것
// 외에는 되돌린다. 기준점은 프로브 볼 중심(kProbePivotOffset).
//
// 절대 앵커를 두고 (볼중심 - 앵커)의 접선 성분을 지우는 방식을 먼저 만들었다가
// 뺐다. 접촉 전 자리에 앵커가 박히면 그 뒤 법선으로 전진한 누적 거리가
// press_dir이 조금만 흔들려도 통째로 접선으로 재분류된다 - 누적 50mm에 방향
// 잡음 0.5도면 500mm/s로 되돌리려 들어 팔이 튄다. 증분으로 보면 그 항이 아예
// 없다.
//
// 명령하는 접선 속도가 곧 촉진 궤적이다. 인식이 준 척추 궤적을 따라간다 -
// NLF는 좌우/상하(=접선)가 안정적이고 앞뒤(=법선)가 출렁이는데 힘 루프가
// 그 앞뒤를 흡수하므로 축이 정확히 맞아떨어진다(NLF 설계 문서 3.4).
inline constexpr double kSweepSpeed = 0.01;   // 쓸어내리는 속도 [m/s]

// 척추 궤적. wrist_cam_viewer가 NLF로 한 번 찍어 /icir/spine_path로 보낸
// 월드 점들이다. 마네킹이 정지해 있으므로 매 프레임 다시 추정해도
// 정보가 늘지 않고 인식 잡음만 제어 루프로 들어온다 - 한 번 얼려두는 편이 낫다.
//
// 관절은 뼈 좌표라 피부보다 안쪽이지만 상관없다. 법선(깊이) 축은 힘 루프가
// 맡고 궤적에서 쓰는 것은 접선 성분뿐이다(NLF 설계 문서 3.4의 "depth 불필요").
//
// 궤적이 아직 없으면 스윕은 월드 -z 상수로 동작한다 - 궤적 없이도 제어를
// 시험할 수 있어야 한다.
inline std::vector<Eigen::Vector3d> spine_path_;
inline double admittance_path_s_ = 0.0;       // 궤적 위 진행 거리 [m]

// --- 촉진 시퀀스 -------------------------------------------------------------
// 지금까지 키를 하나씩 눌러 하던 것(보기 자세 -> 캡처 -> 접근 -> 접촉 -> 쓸기)을
// 한 흐름으로 묶는다. 픽앤플레이스 상태기계와 같은 구조이고, 설계 문서 4.3의
// IDLE -> ACTIVE -> RETRACT를 캡처와 접근까지 포함하도록 넓힌 것이다.
//
// 단계를 나눈 이유는 실패 지점을 알기 위해서다. 한 덩어리로 만들면 "안 된다"
// 밖에 안 나온다.
enum PalpationState {
    PALP_IDLE = 0,
    PALP_LOOK,      // 등이 보이는 자세로 이동 (멀리서 전신을 본다)
    PALP_CAPTURE,   // NLF 궤적 요청하고 대기
    PALP_READY,     // 관절 공간으로 Home까지 - 마네킹 앞에 선다
    PALP_APPROACH,  // 궤적 위쪽 바깥으로 이동 (아직 안 닿음)
    PALP_ENGAGE,    // 어드미턴스로 접촉해서 목표 힘까지
    PALP_SWEEP,     // 궤적을 따라 쓸어내림
    PALP_RETRACT    // 법선 바깥으로 물러남
};
inline PalpationState palp_state_ = PALP_IDLE;
inline double palp_state_time_ = 0.0;
inline int palp_sweep_pct_ = -1;
inline int palp_engage_tick_ = -1;
inline double palp_lost_contact_ = 0.0;

// 접근할 때 궤적 점에서 등 바깥으로 띄울 거리.
//
// 척추 관절은 뼈 좌표라 피부보다 한참 안쪽이다 - 실측(2026-08-03 NLF 캡처)
// 척추가 x=0.60, 등 표면이 x=0.47로 130mm 차이였다. 접근은 위치 제어라
// 이 값이 그 두께보다 작으면 팔이 몸 안을 향해 곧장 들어간다(0.10이면 접근점이
// 표면보다 30mm 안쪽이었다).
//
// 0.25면 표면에서 120mm 바깥이고, 힘 루프가 최대 20mm/s로 6초면 닿는다.
inline constexpr double kPalpStandoff = 0.25;

// 캡처 응답과 접촉 도달을 기다리는 한계. 넘으면 중단하고 이유를 찍는다 -
// 조용히 멈춰 있으면 무엇을 기다리는지 알 수 없다.
//
// 캡처가 60초인 이유: NLF는 초당 1~2프레임이라 열 장을 모으는 데 10초 안팎이
// 걸린다. 처음에 8초로 뒀다가, 캡처가 멀쩡히 끝나는데도 시뮬이 먼저 포기하고
// 그 직후에 궤적이 도착하는 상태를 만들었다.
//
// 접촉이 40초인 이유: 큐빅 3.5초 + 영점 0.5초 + 목표 힘 램프 3초에, 접근
// 거리 120mm를 최대 20mm/s로 좁히는 6초가 더 붙는다.
inline constexpr double kPalpCaptureTimeout = 60.0;
inline constexpr double kPalpEngageTimeout = 40.0;

// 접촉 판정: 목표 힘에 이만큼 들어오면 붙은 것으로 본다. 데드밴드와 같은 값이라
// 어드미턴스가 멈추는 지점과 시퀀스가 다음으로 넘어가는 지점이 일치한다.
inline constexpr double kPalpForceTolerance = kAdmittanceDeadband;

inline rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr capture_req_pub_;
inline rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr spine_path_sub_;
inline bool spine_path_fresh_ = false;

inline Eigen::Vector3d admittance_ball_prev_ = Eigen::Vector3d::Zero();
inline bool admittance_ball_prev_valid_ = false;
// 조그 직후 몇 틱은 접선 억제를 쉰다. chg_flag_인 틱에는 모드 블록이 아직 안
// 돌아 H_ee_ref_가 옛 값이고, 조그는 그 뒤에 적용된다. 그래서 그 다음 틱이
// 조그 이동을 '의도치 않은 접선 이동'으로 보고 지워버렸다 - x를 켠 채로
// y/z 조그가 통째로 먹히던 원인이다.
inline int admittance_jog_skip_ = 0;
inline bool admittance_sweep_ = false;
inline double admittance_sweep_travel_ = 0.0;  // 명령한 접선 이동 누적 [m]


// 영점은 사람이 'c'/'z'로 찍을 때만 갱신된다. 자동 재보정은 넣었다가 뺐다.
//
// 넣은 명분은 "자세가 바뀌면 영점이 낡아 목표가 밀린다"였는데, 그건
// kAdmittanceMaxSpeed가 이미 막는다(조그보다 느리므로 사용자가 언제나 이긴다).
// 반면 자동 재보정은 "지금 닿아 있는가"를 알 수 없어서 두 가지로 망가졌다:
// 504N으로 박힌 채 재보정이 돌아 바이어스가 514N으로 찍혔고(접촉이 통째로
// 사라짐), 그걸 막으려 크기 가드를 걸었더니 접촉 근처에서는 조그할 때마다
// 거부만 반복해 영점을 영영 못 잡았다.
//
// "닿기 직전에 한 번 사람이 찍는다"가 이 문제를 푸는 유일한 방법이다 -
// 접촉 여부를 아는 건 화면을 보는 사람뿐이다.

// 어드미턴스는 ctrl_mode_와 나란한 '모드'가 아니라 그 위에 얹히는 토글이다.
// ctrl_mode_ == 21은 '태스크 공간 자세 유지'일 뿐 어드미턴스 로직이 아니다 -
// H_ee_ref_를 실제로 토크로 바꿔주는 컨트롤러가 하나는 돌아야 하므로 켤 때
// 거기로 들여보내는 것뿐이다.
// ctrl_mode_는 배타적이라 모드로 만들면 조그하는 순간 꺼져버리는데, 그러면
// 접근 중에는 순응이 없다가 멈춘 뒤에야 생기는 불연속이 된다. 설계 문서
// §3.1의 "접근부터 어드미턴스 단일 제어"가 금지하는 것이 정확히 그것이고,
// iCIRLab도 admittance를 켜둔 채 계속 돌린다.
inline bool admittance_enabled_ = false;
inline double admittance_start_time_ = 0.0;
inline bool admittance_calibrated_ = false;
inline Eigen::Vector3d admittance_bias_ = Eigen::Vector3d::Zero();

// 계측용. 어드미턴스는 원본 힘 -> 바이어스 차감 -> 데드밴드 -> 이득 순으로
// 통과시키는데, 어느 단계에서 0이 되는지 밖에서 보이지 않으면 "반응이 없다"의
// 원인을 추측할 수밖에 없다. 각 단계를 그대로 발행한다.
inline Eigen::Vector3d admittance_compensated_ = Eigen::Vector3d::Zero();
inline Eigen::Vector3d admittance_after_deadband_ = Eigen::Vector3d::Zero();
inline double admittance_speed_ = 0.0;  // 목표를 미는 속도 [m/s]

// 목표 힘 추종. 꺼져 있으면(기본) 목표 힘 0 = 지금까지 검증한 순응 동작 그대로다.
// 켜면 램프를 타고 kAdmittanceTargetForce까지 올라간다. 별도 토글인 이유: 목표
// 힘이 0이 아니면 안 닿았을 때 오차가 -20N이라 팔이 등을 찾아 스스로 전진한다.
// 그게 설계 의도(3.1 접근부터 접촉까지 한 컨트롤러)지만, 조준이 틀린 채 켜면
// 엉뚱한 데로 밀고 들어가므로 사람이 명시적으로 걸게 한다.
inline bool admittance_force_track_ = false;
inline double admittance_track_start_time_ = 0.0;
inline double admittance_target_ = 0.0;     // 램프 적용된 현재 목표 힘 [N]
inline double admittance_normal_force_ = 0.0;  // 법선 방향 실측 힘 [N]

// 필터링된 누름 방향, 월드 좌표. 접촉 전에는 back_normal_world_로 수렴해 있고
// 접촉하면 실측 반력 방향으로 끌려간다. 월드에 두는 이유는 제어 프레임이
// 손목 자세를 따라 돌기 때문이다 - 로컬에 두면 팔이 회전할 때 방향이 같이
// 돌아가 물리적으로 같은 방향을 가리키지 못한다.
inline Eigen::Vector3d admittance_press_dir_ = kBackNormalStand;  // set_posture()가 다시 잡는다
inline double admittance_dir_tilt_deg_ = 0.0;  // -x에서 얼마나 기울었나 [deg]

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
    inline Eigen::Vector3d ee_Kp_rot_hold, ee_Kd_rot_hold;
    inline Eigen::Vector3d ee_Kp_pos_hold, ee_Kd_pos_hold;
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
    inline Eigen::Vector3d ee_Kp_rot_hold, ee_Kd_rot_hold;
    inline Eigen::Vector3d ee_Kp_pos_hold, ee_Kd_pos_hold;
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

// 널스페이스 자세 유지 이득. 손끝 과제를 방해하면 안 되므로 태스크 이득
// (병진 5000 / 회전 50000)보다 훨씬 작게 둔다. 감쇠는 기존 posture_Kd를
// 그대로 쓴다 - 그쪽은 이미 임계감쇠로 맞춰져 있다.
inline constexpr double kNullspaceKp = 100.0;

// 촉진 시퀀스가 캡처 뒤 Home을 거치지 않고 바로 접근할지. 근거는 PALP_CAPTURE 주석.
inline bool palp_skip_home_ = false;

// 여유자유도를 붙잡아 둘 기준 자세. 이유는 ee_task_control() 주석.
inline Vector7d palp_nullspace_ref_ = Vector7d::Zero();
inline bool palp_nullspace_hold_ = false;

/// 런치의 posture 인자를 받아 자세별 상수를 고른다. main()이 한 번 부른다.
void set_posture(const std::string & posture);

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
// rot_boost: strong rotation gain for explicit rotation jogs (large intentional
// reorientation). rot_hold: moderate rotation gain (~10x position gain, matching
// the ratio in the original iCIRLab reference) used to hold orientation steady
// during translation-only jogs without dominating the shared pseudo-inverse solve.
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
void ForceSignalsCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
void palpation_update();
double spine_path_length();
Eigen::Vector3d spine_path_point(double s);
double spine_path_closest_s(const Eigen::Vector3d & p);
void publish_force_estimate();
void admittance_update();
void admittance_forget_tangential();
void robot_command();

#endif // ICIR_TUTORIAL_PINOCCHIO_SIM_HPP