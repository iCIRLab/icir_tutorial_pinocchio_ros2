/**
 * 마네킹에게 랫풀다운을 시킨다. 매 스텝 qpos를 직접 써넣는 기구학 재생이다.
 *
 * 왜 물리로 세우지 않는가: SMPLSim이 만든 휴머노이드는 루트가 freejoint라
 * 그냥 두면 쓰러진다. 세우려면 전신 균형 제어기가 필요하고(PHC가 하는 일),
 * 그건 이 프로젝트가 풀려는 문제가 아니다. 우리가 원하는 것은 "사람이 정해진
 * 동작을 반복한다"뿐이므로, 자세를 매 틱 덮어쓰는 편이 싸고 정확하다.
 *
 * 부작용이 아니라 요구사항이기도 하다. 사람은 로봇 프로브에 밀리면 안 된다.
 * qpos를 덮어쓰면 접촉력이 로봇 쪽에는 정상으로 걸리면서 사람은 꿈쩍하지
 * 않는다 - 정지 마네킹의 mocap="true"가 주던 성질과 같다.
 *
 * qvel까지 0으로 미는 이유: 위치만 덮으면 속도가 남아 다음 스텝에 적분되고,
 * 접촉 솔버가 그 속도를 보고 있지도 않은 충격을 만든다.
 *
 * 왜 update()가 아니라 mjcb_control인가
 * ------------------------------------
 * 플러그인 update()가 받는 mjData는 물리 데이터가 아니라 그 복사본이다
 * (mujoco_simulation.cpp:1165의 mj_copyData가 매 주기 물리 -> 복사본 방향으로
 * 덮는다). 복사본에서 물리로 돌아가는 것은 ctrl과 qfrc_applied뿐이라
 * (:1069-1070), 거기에 qpos를 써봐야 다음 틱에 통째로 지워진다. 실제로 그렇게
 * 짰다가 마네킹이 중력에 무너지는 것을 봤다. mujoco_simulation.hpp의
 * xfrc_plugin_desired에 달린 "TODO: 쓰기 가능한 mujoco data 접근을 제대로
 * 제공할 것"이 이 한계를 말한다.
 *
 * mjcb_control은 mj_step 안에서 진짜 mjData를 넘겨주는 MuJoCo 자체 훅이라
 * 이 제약을 받지 않는다. 이 스택에서 아무도 안 쓰고 있어 비어 있다. 전역
 * 함수 포인터라 인스턴스가 하나뿐이라는 전제가 붙는데, 씬에 사람은 하나이므로
 * 문제가 없다. 혹시 누가 먼저 걸어놨으면 그것을 지우지 않고 이어서 부른다.
 *
 * 한 스텝 뒤처짐: mjcb_control은 그 스텝의 순기구학이 이미 끝난 뒤에 불린다.
 * 그래서 이번 스텝의 접촉은 직전 자세로 계산되고, 우리가 쓴 자세는 다음
 * 스텝부터 반영된다. 1kHz에서 1ms이고 동작 주기가 4초라 무시할 수 있다.
 *
 * 자세는 latpulldown_motion_poses.hpp에 있고 make_smplx_humanoid.py가 생성한다.
 * 관절을 이름으로 찾으므로, MJCF가 바뀌어 이름이 안 맞으면 조용히 엉뚱한
 * 관절을 돌리는 대신 시작 시점에 거부한다.
 */
#include <algorithm>
#include <atomic>
#include <cmath>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>

#include <mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp>

#include "icir_tutorial_pinocchio/latpulldown_motion_poses.hpp"

namespace icir_tutorial_pinocchio
{

// 휴머노이드 루트 body. 어떤 관절이 사람의 것인지 이 body의 부분트리로 가른다.
constexpr const char* kRootBody = "Pelvis";
// 랫풀다운 의자(씬의 mocap body). 표의 자리로 옮긴다.
constexpr const char* kSeatBody = "lat_seat";

// 허리 자세 변형 (등 아치 판별 시험용, 2026-11-16). 표 값에 더하는 Torso_y / Spine_y / Chest_y [deg], 양수 = 굽힘.
// 정상(표 그대로, 약한 아치) / 말림 / 과신전. 크기는 앉은 자세 사이 요추각 차이 문헌(약 10~16도)에 맞췄다:
// 정답 요추각(pelvis->spine1 대비 spine2->spine3) 기준 말림 -18.5도, 과신전 +15도.
// 같은 변형을 NLF 로 오프라인에서 재면(rack_cam) 말림 -16, 과신전 +50~70도로 읽혔다.
constexpr const char* kArchJoints[3] = { "Torso_y", "Spine_y", "Chest_y" };
constexpr double kArchDeg[3][3] = { { 0.0, 0.0, 0.0 }, { 12.5, 6.0, 3.0 }, { -9.0, -6.0, -3.0 } };
constexpr const char* kArchName[3] = { "정상", "말림", "과신전" };
constexpr double kArchRateDegPerSec = 15.0;   // 바꿀 때 천천히: 누르는 중에 등이 튀면 패드 힘이 튄다

/// 자세 표(행 우선, 칸마다 관절 joint_count 개).
struct MotionTable
{
  const char* name;
  double period;
  int samples;
  int joint_count;
  const std::string_view* joints;
  const double* track;   // [samples][joint_count]
  const double* root;    // [samples][7]
  const double* seat;    // 의자 윗면 (x y z)
};

const MotionTable kMotion{ "latpulldown", kLatPulldownPeriod, kLatPulldownSamples, kLatPulldownJointCount,
                           kLatPulldownJoints.data(), kLatPulldownTrack[0].data(), kLatPulldownRoot[0].data(),
                           kLatPulldownSeat.data() };

class PersonMotionPlugin : public mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase
{
public:
  bool init(rclcpp::Node::SharedPtr node, const mjModel* model, mjData* /*data*/) override
  {
    node_ = node;

    const int root_body = mj_name2id(model, mjOBJ_BODY, kRootBody);
    if (root_body < 0)
    {
      // 씬에 사람이 없으면 이 플러그인은 할 일이 없다. 에러가 아니라 정상이다 -
      // 같은 플러그인 목록을 여러 씬이 공유하기 때문이다.
      RCLCPP_INFO(node_->get_logger(),
                  "PersonMotionPlugin: '%s' body가 없습니다. 이 씬에는 관절 마네킹이 "
                  "없으므로 아무것도 하지 않습니다.", kRootBody);
      return true;   // 콜백을 걸지 않고 빠진다
    }

    for (int j = 0; j < model->njnt; j++)
    {
      if (!belongsTo(model, model->jnt_bodyid[j], root_body)) continue;
      if (model->jnt_type[j] == mjJNT_FREE)
      {
        root_qpos_adr_ = model->jnt_qposadr[j];
        root_dof_adr_ = model->jnt_dofadr[j];
      }
    }

    if (root_qpos_adr_ < 0)
    {
      RCLCPP_ERROR(node_->get_logger(),
                   "PersonMotionPlugin: '%s'에 freejoint가 없습니다. 루트를 옮길 수 "
                   "없어 마네킹을 자리에 세울 방법이 없습니다.", kRootBody);
      return false;
    }

    // 표에 적힌 순서대로 주소를 뽑아둔다. 표는 사람 관절을 전부 담고 있으므로
    // (자세에서 안 움직이는 손가락까지) 여기서 잡히면 흐느적거릴 관절이 없다.
    // 이름이 안 맞으면 조용히 엉뚱한 관절을 돌리는 대신 시작 시점에 죽는다.
    held_.reserve(table_->joint_count);
    for (int i = 0; i < table_->joint_count; i++)
    {
      const std::string wanted(table_->joints[i]);
      const int j = mj_name2id(model, mjOBJ_JOINT, wanted.c_str());
      if (j < 0 || !belongsTo(model, model->jnt_bodyid[j], root_body))
      {
        RCLCPP_ERROR(node_->get_logger(),
                     "PersonMotionPlugin: 자세 표의 관절 '%s'가 마네킹에 없습니다. "
                     "make_smplx_humanoid.py를 다시 돌려야 합니다.", wanted.c_str());
        return false;
      }
      held_.push_back({ model->jnt_qposadr[j], model->jnt_dofadr[j] });
    }

    // 씬마다 바닥 높이와 사람이 설 자리가 다르다. 자세 표는 바닥 z=0, x=1.0 을
    // 기준으로 구워져 있으므로(make_smplx_humanoid.py) 그 차이를 여기서 더한다.
    // 예: husky 씬은 바닥이 z=-0.25 라 root_offset 의 z 가 -0.25 다.
    //
    // declare 하지 않고 has_parameter 로 보는 이유: 이 플러그인이 받는 노드는
    // controller_manager 노드의 서브노드이고, 그 노드가 오버라이드를 자동으로
    // 선언한다(플러그인 로더의 mujoco_plugins.<name>.type 도 같은 방식이다).
    // 여기서 다시 declare 하면 이미 선언됐다고 예외가 난다.
    const std::string offset_param =
        "mujoco_plugins." + node_->get_sub_namespace() + ".root_offset";
    if (node_->has_parameter(offset_param))
    {
      const auto off = node_->get_parameter(offset_param).as_double_array();
      if (off.size() != 3)
      {
        RCLCPP_ERROR(node_->get_logger(),
                     "PersonMotionPlugin: %s 는 [x, y, z] 세 개여야 하는데 %zu 개입니다.",
                     offset_param.c_str(), off.size());
        return false;
      }
      std::copy(off.begin(), off.end(), root_offset_);
      RCLCPP_INFO(node_->get_logger(), "PersonMotionPlugin: 루트 오프셋 %.3f %.3f %.3f",
                  root_offset_[0], root_offset_[1], root_offset_[2]);
    }

    const int seat_body = mj_name2id(model, mjOBJ_BODY, kSeatBody);
    seat_mocap_ = seat_body < 0 ? -1 : model->body_mocapid[seat_body];

    // 비상정지 시험용: 이 토픽이 올 때마다 사람이 그 자세로 멈추거나 다시 움직인다(제어 터미널의 m 키).
    // 제어기는 이 토픽을 보지 않는다 - 멈춤은 힘과 자세로 스스로 알아채야 한다.
    pause_sub_ = node_->create_subscription<std_msgs::msg::Empty>(
        "/icir/person/toggle_pause", 1, [this](std_msgs::msg::Empty::SharedPtr) {
          paused_ = !paused_;
          RCLCPP_INFO(node_->get_logger(), "PersonMotionPlugin: %s", paused_ ? "사람 멈춤" : "사람 다시 움직임");
        });

    // 등 아치 판별 시험용: 올 때마다 허리 자세가 정상 -> 말림 -> 과신전 -> 정상 으로 바뀐다(제어 터미널의 d 키).
    for (int a = 0; a < 3; a++)
      for (int i = 0; i < table_->joint_count; i++)
        if (table_->joints[i] == kArchJoints[a]) arch_held_[a] = i;
    arch_sub_ = node_->create_subscription<std_msgs::msg::Empty>(
        "/icir/person/cycle_arch", 1, [this](std_msgs::msg::Empty::SharedPtr) {
          arch_ = (arch_ + 1) % 3;
          RCLCPP_INFO(node_->get_logger(), "PersonMotionPlugin: 허리 %s", kArchName[arch_]);
        });

    // mj_step 안에서 진짜 mjData를 받으려면 여기로 들어가야 한다. 전역
    // 포인터라 인스턴스 상태를 static으로 들고 있어야 콜백에서 볼 수 있다.
    instance_ = this;
    previous_callback_ = mjcb_control;
    mjcb_control = &controlCallback;

    RCLCPP_INFO(node_->get_logger(),
                "PersonMotionPlugin: %s - 관절 %zu개를 %.1f초 주기로 구동합니다.",
                table_->name, held_.size(), table_->period);
    return true;
  }

  /// 플러그인 update()가 받는 mjData는 복사본이라 여기서는 할 일이 없다.
  /// 실제 구동은 mjcb_control로 걸어둔 controlCallback이 한다.
  void update(const mjModel* /*model*/, mjData* /*data*/) override {}

  /// 전역 훅을 반드시 되돌린다. 안 그러면 이 객체가 사라진 뒤에도 MuJoCo가
  /// 죽은 포인터를 계속 부른다.
  void cleanup() override
  {
    if (instance_ == this)
    {
      mjcb_control = previous_callback_;
      instance_ = nullptr;
    }
  }

private:
  static void controlCallback(const mjModel* model, mjData* data)
  {
    if (instance_) instance_->drive(data);
    // 우리가 훅을 가로채기 전에 누가 걸어놨으면 그쪽도 불러준다.
    if (previous_callback_) previous_callback_(model, data);
  }

  void drive(mjData* data)
  {
    // 표 위의 위치. 마지막 칸을 넘지 않도록 잘라, 보간이 항상 [k, k+1] 안에서
    // 일어나게 한다.
    // 멈춘 동안 흐른 시뮬 시간을 빼서, 다시 움직일 때 멈춘 자세에서 이어지게 한다.
    const double dt = last_time_ >= 0.0 ? data->time - last_time_ : 0.0;
    if (paused_) paused_time_ += dt;
    last_time_ = data->time;
    const int n = table_->samples;
    const double u = phase(data->time - paused_time_, table_->period) * (n - 1);
    const int k = std::min(static_cast<int>(u), n - 2);
    const double f = u - k;

    // 의자. mocap 은 qpos 가 아니라 mocap_pos 로 옮긴다.
    if (seat_mocap_ >= 0)
      for (int i = 0; i < 3; i++) data->mocap_pos[3 * seat_mocap_ + i] = table_->seat[i] + root_offset_[i];

    const double* r0 = table_->root + 7 * k;
    const double* r1 = r0 + 7;
    for (int i = 0; i < 7; i++)
    {
      // 앞 3칸이 위치, 뒤 4칸이 쿼터니언이다. 오프셋은 위치에만 더한다.
      const double offset = (i < 3) ? root_offset_[i] : 0.0;
      data->qpos[root_qpos_adr_ + i] = r0[i] + f * (r1[i] - r0[i]) + offset;
    }
    // 쿼터니언을 성분별로 섞었으므로 다시 정규화한다. 이 동작은 몸을 돌리지
    // 않아 두 칸이 사실상 같지만, 나중에 도는 동작이 들어와도 깨지지 않게.
    mju_normalize4(data->qpos + root_qpos_adr_ + 3);
    for (int i = 0; i < 6; i++) data->qvel[root_dof_adr_ + i] = 0.0;

    const double* t0 = table_->track + table_->joint_count * k;
    const double* t1 = t0 + table_->joint_count;
    for (int i = 0; i < table_->joint_count; i++)
    {
      data->qpos[held_[i].qpos_adr] = t0[i] + f * (t1[i] - t0[i]);
      data->qvel[held_[i].dof_adr] = 0.0;
    }

    const double step = kArchRateDegPerSec * M_PI / 180.0 * dt;
    for (int a = 0; a < 3; a++)
    {
      if (arch_held_[a] < 0) continue;
      const double target = kArchDeg[arch_][a] * M_PI / 180.0;
      arch_now_[a] += std::clamp(target - arch_now_[a], -step, step);
      data->qpos[held_[arch_held_[a]].qpos_adr] += arch_now_[a];
    }
  }

  struct Held
  {
    int qpos_adr;
    int dof_adr;
  };

  /**
   * 한 회 안에서의 위치. 0이 시작 자세(팔 든 자세), 1이 반대 끝(바를 당긴 자세)이다.
   *
   * 삼각파가 아니라 코사인을 쓴다. 삼각파는 위아래 반환점에서 속도가 순간
   * 뒤집혀 관절 속도에 계단이 생기고, 그 계단이 인식 쪽 입력에 실제 사람에게는
   * 없는 신호로 들어간다. 코사인은 반환점에서 속도가 0으로 수렴한다 - 실제
   * 운동도 그렇게 움직인다.
   */
  static double phase(double time, double period)
  {
    const double t = std::fmod(time, period) / period;   // [0,1)
    return 0.5 * (1.0 - std::cos(2.0 * M_PI * t));
  }

  /// body가 root의 부분트리에 속하는가. 부모를 따라 올라가며 본다.
  static bool belongsTo(const mjModel* model, int body, int root)
  {
    while (body > 0)
    {
      if (body == root) return true;
      body = model->body_parentid[body];
    }
    return false;
  }

  rclcpp::Node::SharedPtr node_;
  const MotionTable* table_ = &kMotion;
  int seat_mocap_ = -1;
  std::vector<Held> held_;
  int root_qpos_adr_ = -1;
  int root_dof_adr_ = -1;
  double root_offset_[3] = { 0.0, 0.0, 0.0 };
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr pause_sub_;
  std::atomic<bool> paused_{ false };
  double paused_time_ = 0.0;   // 지금까지 멈춰 있던 시뮬 시간 합
  double last_time_ = -1.0;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr arch_sub_;
  std::atomic<int> arch_{ 0 };                    // kArchDeg 의 행
  int arch_held_[3] = { -1, -1, -1 };             // kArchJoints 의 held_ 인덱스
  double arch_now_[3] = { 0.0, 0.0, 0.0 };        // 지금 더하는 값 [rad], 목표로 천천히 따라간다

  // mjcb_control이 전역 함수 포인터라 인스턴스를 static으로 붙잡아야 한다.
  // 씬에 사람은 하나이므로 인스턴스도 하나다.
  static PersonMotionPlugin* instance_;
  static mjfGeneric previous_callback_;
};

PersonMotionPlugin* PersonMotionPlugin::instance_ = nullptr;
mjfGeneric PersonMotionPlugin::previous_callback_ = nullptr;

}  // namespace icir_tutorial_pinocchio

PLUGINLIB_EXPORT_CLASS(icir_tutorial_pinocchio::PersonMotionPlugin,
                       mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
