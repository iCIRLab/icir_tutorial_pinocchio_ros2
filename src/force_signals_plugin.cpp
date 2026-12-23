/**
 * 외력 추정(어드미턴스 접촉 제어)에 필요한 mjData 신호를 한 메시지로 내보낸다.
 *
 * 왜 필요한가: 토크 잔차 tau_ext = M*qacc + nle - tau 를 계산하려면 qacc가
 * 필요한데, /mujoco_ros_interface/joint_states는 position/velocity/effort만
 * 준다. 수치미분으로 만들면 노이즈가 신호를 덮으므로 시뮬레이터가 이미 알고
 * 있는 값을 그대로 받아온다(iCIRLab의 phri_simul.cpp:223-231도 같은 방식).
 *
 * 왜 ctrl이 아니라 qfrc_actuator인가: 플러그인 update()는 ros2_control의
 * write() 단계에서, 즉 이번 주기 명령이 data->ctrl에 이미 쓰인 뒤에 호출된다
 * (mujoco_system_interface.cpp:996-1000). 그래서 data->ctrl은 "다음 스텝에
 * 들어갈 명령"인 반면 data->qacc는 "지난 스텝의 결과"라 한 틱 어긋난다.
 * qfrc_actuator는 그 지난 스텝에서 실제로 적용된 액추에이터 힘이므로 qacc와
 * 같은 시점이다. 잔차는 반드시 같은 시점의 (qacc, tau) 쌍으로 계산해야 하니
 * 이쪽을 쓴다.
 *
 * 왜 검증 채널까지 같이 내보내는가: 잔차 추정값이 맞는지 비교할 정답이
 * 없으면 튜닝을 못 한다. MuJoCo의 운동방정식
 *
 *   M*qacc = qfrc_actuator + qfrc_passive - qfrc_bias + qfrc_constraint
 *
 * 를 잔차 정의에 대입하면, nle ~ qfrc_bias이고 tau = qfrc_actuator일 때
 *
 *   r = M*qacc + nle - tau  ~  qfrc_constraint + qfrc_passive
 *
 * 가 된다. 즉 이 두 블록의 합이 잔차의 정답이다. 실제 모델로 검산하면
 * 1e-14까지 일치하므로, 우리 Pinocchio 잔차가 이 값에서 벗어나는 만큼이
 * 곧 URDF-MJCF 모델 불일치(프로브 질량 누락 등)의 크기다.
 *
 * arena 필드(contact, ncon, efc_*, mjdata.h에서 "arena-allocated" 아래의 전부)는
 * 여기에 추가하면 안 된다. update()는 락 없이 불리는데 물리 스레드가 mj_copyData로
 * 그 영역을 통째로 덮어쓰므로(mujoco_simulation.cpp:1148), 읽는 중에 덮이면
 * efc_address가 쓰레기가 되어 SIGSEGV로 죽는다 - mj_contactForce를 정답으로 쓰려다
 * 실제로 그렇게 됐다. 아래 필드는 전부 고정 버퍼라 최악이 한 틱 낡은 값이다.
 * test/test_force_signals_plugin.py가 이 규칙을 지킨다.
 *
 * 인덱스 규약: 관절 블록은 mjJNT_FREE를 건너뛰며 MJCF 관절 순서를 따른다.
 * 이는 mujoco_ros_interface_plugin.cpp:82-88이 joint_states를 채우는 순서와
 * 같으므로, 소비자는 joint_states와 이 메시지를 같은 인덱스로 짝지을 수 있다.
 *
 * 발행 레이트: 카메라 포즈 플러그인과 달리 스로틀하지 않는다. 힘 루프는
 * 제어 주기마다 돌아야 하므로 매 update()에 발행한다. RealtimePublisher의
 * trylock()이 실패하면 그 샘플만 버리고 실시간 루프는 블록하지 않는다.
 */
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp>

namespace icir_tutorial_pinocchio
{

constexpr const char* kTopic = "/mujoco_ros/force_signals";

// MJCF(GEN3_URDF_V12.xml) 끝의 <sensor> 블록에서 정의한 프로브 힘/토크 센서.
// qfrc_constraint가 접촉+마찰+관절한계를 뭉뚱그리는 것과 달리 프로브에 걸린
// 것만 따로 준다. 부호/자중 보정은 그 블록 주석 참고.
constexpr const char* kProbeForceSensor = "probe_force";
constexpr const char* kProbeTorqueSensor = "probe_torque";

// 힘 3 + 토크 3.
constexpr int kWrenchSize = 6;

// 손바닥 촉각 칸(husky_panda_hand.xml 의 palm_touch_<행>_<열> touch 센서). 칸별 법선력 [N] 을
// 행 우선으로 낸다. layout.dim 이 rows, cols 다. 센서가 없는 씬(gen3 프로브)에서는 안 낸다.
// 힘 루프에 들어가지 않으니 1kHz 로 낼 이유가 없다 - 뷰어(파이썬)가 따라오게 100Hz 로 줄인다.
constexpr const char* kPalmTopic = "/icir/palm/touch";
constexpr const char* kPalmSensorPrefix = "palm_touch_";
// 왼팔 패드(OpenArm, 2026-12-01). 센서가 있는 씬에서만 낸다.
constexpr const char* kLeftPalmTopic = "/icir/palm/touch_left";
constexpr const char* kLeftPalmSensorPrefix = "left_palm_touch_";
constexpr int kPalmDecimation = 10;

class ForceSignalsPlugin : public mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase
{
public:
  bool init(rclcpp::Node::SharedPtr node, const mjModel* model, mjData* /*data*/) override
  {
    node_ = node;

    // 팔 관절만 내보낸다. free joint를 빼는 것만으로는 부족하다 - 관절 마네킹이
    // 있는 씬(smplx_humanoid.xml)은 사람 관절 153개를 얹으므로, 그걸 걸러내지
    // 않으면 블록 길이가 7이 아니라 160이 된다. 소비자 쪽
    // publish_force_estimate()는 GEN3_DOF가 아니면 조용히 되돌아가므로,
    // 어드미턴스와 촉진이 아무 메시지 없이 통째로 멈춘다.
    //
    // 가르는 기준은 액추에이터다. 팔 관절은 ros2_control이 구동하므로 MJCF에
    // 액추에이터가 달려 있고, 마네킹 관절은 기구학으로 재생하므로 없다
    // (make_smplx_humanoid.py가 생성 단계에서 액추에이터를 통째로 뺀다).
    // 관절 순서나 include 순서에 기대지 않는 것이 요점이다.
    std::vector<bool> actuated(model->njnt, false);
    for (int a = 0; a < model->nu; a++)
    {
      if (model->actuator_trntype[a] == mjTRN_JOINT)
      {
        actuated[model->actuator_trnid[a * 2]] = true;
      }
    }
    for (int i = 0; i < model->njnt; i++)
    {
      if (model->jnt_type[i] != mjJNT_FREE && actuated[i])
      {
        dof_addresses_.push_back(model->jnt_dofadr[i]);
      }
    }

    force_sensor_adr_ = sensorAddress(model, kProbeForceSensor);
    torque_sensor_adr_ = sensorAddress(model, kProbeTorqueSensor);
    if (force_sensor_adr_ < 0 || torque_sensor_adr_ < 0)
    {
      // init()이 false를 반환하면 mujoco_ros2_control이 예외로 바꿔 시뮬레이션
      // 자체를 못 뜨게 한다. 접촉력 채널이 조용히 0을 내보내는 것보다 낫다 -
      // 0은 "안 닿았다"와 구별되지 않아서, 힘 제어가 안 되는 이유를 엉뚱한
      // 데서 찾게 만든다.
      RCLCPP_ERROR(node_->get_logger(),
                   "ForceSignalsPlugin: MJCF에 '%s'/'%s' 센서가 없습니다. "
                   "프로브 접촉력을 측정할 수 없어 시뮬레이션을 시작하지 않습니다.",
                   kProbeForceSensor, kProbeTorqueSensor);
      return false;
    }

    auto publisher = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
      kTopic, rclcpp::SensorDataQoS());
    realtime_publisher_ =
      std::make_shared<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>>(publisher);

    // layout은 init()에서 한 번만 채운다. update()는 숫자만 쓴다 (실시간
    // 루프에서 문자열 할당을 반복하지 않는다).
    const int n_jnt = static_cast<int>(dof_addresses_.size());
    auto& msg = realtime_publisher_->msg_;
    std::vector<std::pair<std::string, int>> blocks = {
      { "qacc", n_jnt },
      { "qfrc_actuator", n_jnt },
      { "qfrc_passive", n_jnt },
      { "qfrc_constraint", n_jnt },
      { "probe_ft_site", kWrenchSize },
      // 관절별 건조 마찰 한계. 잔차에서 마찰을 걸러낼 때 문턱으로 쓴다.
      // 상수라 매 틱 보낼 이유는 없지만, 소비자 쪽에 숫자를 복사해두면
      // MJCF를 튜닝했을 때 한쪽만 고쳐져 조용히 어긋난다. 마찰값은 앞으로
      // 더 내릴 예정이라 그 위험이 실재한다.
      { "frictionloss", n_jnt },
    };
    // 왼팔 패드(OpenArm, 2026-12-01). 센서가 있는 씬에서만 맨 뒤에 붙인다 - 앞 블록 순서는 그대로다.
    left_force_adr_ = sensorAddress(model, "left_probe_force");
    left_torque_adr_ = sensorAddress(model, "left_probe_torque");
    if (left_force_adr_ >= 0 && left_torque_adr_ >= 0) blocks.push_back({ "left_probe_ft_site", kWrenchSize });
    int offset = 0;
    for (const auto& [label, size] : blocks)
    {
      std_msgs::msg::MultiArrayDimension dim;
      dim.label = label;
      dim.size = size;
      dim.stride = size;
      msg.layout.dim.push_back(dim);
      offset += size;
    }
    msg.layout.data_offset = 0;
    msg.data.assign(offset, 0.0);

    // 각 블록의 시작 인덱스를 미리 잡아둔다.
    qacc_offset_ = 0;
    actuator_offset_ = n_jnt;
    passive_offset_ = 2 * n_jnt;
    constraint_offset_ = 3 * n_jnt;
    probe_ft_offset_ = 4 * n_jnt;
    frictionloss_offset_ = probe_ft_offset_ + kWrenchSize;
    left_ft_offset_ = frictionloss_offset_ + n_jnt;

    // 상수이므로 여기서 한 번만 채운다.
    for (size_t i = 0; i < dof_addresses_.size(); i++)
    {
      msg.data[frictionloss_offset_ + i] = model->dof_frictionloss[dof_addresses_[i]];
    }

    RCLCPP_INFO(node_->get_logger(),
                "ForceSignalsPlugin: %s 에 관절 %d개 x 4블록 + 프로브 힘/토크를 발행합니다.",
                kTopic, n_jnt);
    palms_[0] = initPalm(model, kPalmSensorPrefix, kPalmTopic);
    palms_[1] = initPalm(model, kLeftPalmSensorPrefix, kLeftPalmTopic);
    return true;
  }

  void update(const mjModel* /*model*/, mjData* data) override
  {
    // 실시간 스레드다. 힙 할당 없이 미리 잡아둔 버퍼에만 쓴다.
    if (!realtime_publisher_->trylock())
    {
      return;
    }

    auto& out = realtime_publisher_->msg_.data;

    // 전부 mjData의 고정 버퍼 영역이다. arena 필드를 여기 추가하지 말 것
    // (파일 상단 주석 참고 - 락 없이 읽으면 시뮬레이터가 죽는다).
    for (size_t i = 0; i < dof_addresses_.size(); i++)
    {
      const int dof = dof_addresses_[i];
      out[qacc_offset_ + i] = data->qacc[dof];
      out[actuator_offset_ + i] = data->qfrc_actuator[dof];
      out[passive_offset_ + i] = data->qfrc_passive[dof];
      out[constraint_offset_ + i] = data->qfrc_constraint[dof];
    }

    // sensordata도 고정 버퍼다(mjdata.h:273, arena 시작인 410행보다 앞).
    for (int i = 0; i < 3; i++)
    {
      out[probe_ft_offset_ + i] = data->sensordata[force_sensor_adr_ + i];
      out[probe_ft_offset_ + 3 + i] = data->sensordata[torque_sensor_adr_ + i];
    }
    if (left_force_adr_ >= 0 && left_torque_adr_ >= 0)
      for (int i = 0; i < 3; i++)
      {
        out[left_ft_offset_ + i] = data->sensordata[left_force_adr_ + i];
        out[left_ft_offset_ + 3 + i] = data->sensordata[left_torque_adr_ + i];
      }

    realtime_publisher_->unlockAndPublish();

    // touch 센서도 sensordata 고정 버퍼다.
    if (++palm_tick_ % kPalmDecimation == 0)
      for (auto& palm : palms_)
        if (palm.pub && palm.pub->trylock())
        {
          auto& touch = palm.pub->msg_.data;
          for (size_t i = 0; i < palm.adr.size(); i++) touch[i] = data->sensordata[palm.adr[i]];
          palm.pub->unlockAndPublish();
        }
  }

  void cleanup() override
  {
    realtime_publisher_.reset();
    for (auto& palm : palms_) palm.pub.reset();
  }

private:
  /// palm_touch_<r>_<c> 센서를 모아 행 우선 주소표를 만든다. 빈 칸이 있으면 안 낸다(칸이 어긋난 지도보다 낫다).
  struct Palm
  {
    realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub;
    std::vector<int> adr;   // 행 우선 칸 -> sensordata 주소
  };

  Palm initPalm(const mjModel* model, const char* prefix, const char* topic)
  {
    Palm out;
    const std::string fmt = std::string(prefix) + "%d_%d";
    int rows = 0, cols = 0;
    for (int i = 0; i < model->nsensor; i++)
    {
      int r, c;
      const char* name = mj_id2name(model, mjOBJ_SENSOR, i);
      if (name && std::strncmp(name, prefix, std::strlen(prefix)) == 0 && std::sscanf(name, fmt.c_str(), &r, &c) == 2)
      {
        rows = std::max(rows, r + 1);
        cols = std::max(cols, c + 1);
      }
    }
    if (rows == 0) return out;
    out.adr.assign(rows * cols, -1);
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < cols; c++)
        out.adr[r * cols + c] = sensorAddress(
            model, (std::string(prefix) + std::to_string(r) + "_" + std::to_string(c)).c_str());
    if (std::count(out.adr.begin(), out.adr.end(), -1) > 0)
    {
      RCLCPP_ERROR(node_->get_logger(), "ForceSignalsPlugin: 손바닥 촉각 칸 %dx%d 중 빈 칸이 있어 %s 를 내지 않습니다.",
                   rows, cols, topic);
      out.adr.clear();
      return out;
    }
    out.pub = std::make_shared<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>>(
        node_->create_publisher<std_msgs::msg::Float64MultiArray>(topic, rclcpp::SensorDataQoS()));
    auto& msg = out.pub->msg_;
    for (const auto& [label, size] : { std::pair<const char*, int>{ "rows", rows }, { "cols", cols } })
    {
      std_msgs::msg::MultiArrayDimension dim;
      dim.label = label;
      dim.size = size;
      msg.layout.dim.push_back(dim);
    }
    msg.layout.dim[0].stride = rows * cols;
    msg.layout.dim[1].stride = cols;
    msg.data.assign(rows * cols, 0.0);
    RCLCPP_INFO(node_->get_logger(), "ForceSignalsPlugin: 손바닥 촉각 %dx%d 를 %s 에 발행합니다.", rows, cols,
                topic);
    return out;
  }

  /// 센서 이름 -> sensordata 안의 시작 인덱스. 없으면 -1.
  static int sensorAddress(const mjModel* model, const char* name)
  {
    const int id = mj_name2id(model, mjOBJ_SENSOR, name);
    return id < 0 ? -1 : model->sensor_adr[id];
  }

  rclcpp::Node::SharedPtr node_;
  realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>::SharedPtr realtime_publisher_;
  std::vector<int> dof_addresses_;
  int force_sensor_adr_ = -1;
  int torque_sensor_adr_ = -1;
  int left_force_adr_ = -1;
  int left_torque_adr_ = -1;
  size_t qacc_offset_ = 0;
  size_t actuator_offset_ = 0;
  size_t passive_offset_ = 0;
  size_t constraint_offset_ = 0;
  size_t probe_ft_offset_ = 0;
  size_t frictionloss_offset_ = 0;
  size_t left_ft_offset_ = 0;
  std::array<Palm, 2> palms_;   // [오른 패드 palm_touch_*, 왼 패드 left_palm_touch_*]
  long palm_tick_ = 0;
};

}  // namespace icir_tutorial_pinocchio

PLUGINLIB_EXPORT_CLASS(icir_tutorial_pinocchio::ForceSignalsPlugin,
                       mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
