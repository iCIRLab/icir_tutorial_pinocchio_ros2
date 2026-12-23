/**
 * MuJoCo가 알고 있는 손목 카메라의 월드 포즈를 TF로 내보낸다.
 *
 * 왜 필요한가: /camera/wrist/camera_info는 렌즈 정보(K)만 주고,
 * frame_id의 'wrist_camera_frame'은 런치 파일에서 써 넣은 이름표일 뿐
 * 그 좌표계의 위치를 발행하는 주체가 없었다. 카메라는 손목에 달려 있어
 * 팔이 움직일 때마다 움직이므로 매 프레임 필요한 값이다.
 *
 * 왜 URDF FK가 아닌가: URDF와 MJCF의 불일치 오차가 NLF 오차 측정에
 * 섞인다. 여기서는 시뮬레이터가 실제로 렌더링에 사용한 값을 그대로
 * 내보내므로 FK 오차가 0이고, 측정된 오차는 전부 NLF 탓이 된다.
 *
 * 좌표 규약: MuJoCo 카메라는 -Z 전방 / +Y 상, ROS 광학 프레임은
 * +Z 전방 / +Y 하다. 이 변환은 프로젝트 전체에서 여기 한 곳에만 있다.
 * Python 쪽에서 다시 뒤집지 말 것.
 *
 * 실시간 발행: update()는 1kHz 실시간 스레드에서 호출된다. tf2_ros::
 * TransformBroadcaster::sendTransform()은 메시지를 vector로 감싸고
 * reliable/KeepLast(100) 퍼블리셔로 내보내는데, 이는 rviz2 같은 느린
 * /tf 구독자가 붙었을 때 실시간 스레드를 블록시킬 수 있다. 대신
 * realtime_tools::RealtimePublisher를 쓴다: header.frame_id/
 * child_frame_id는 init()에서 한 번만 채우고, update()는 trylock()이
 * 성공할 때만 숫자를 쓰고 unlockAndPublish()로 넘긴다. 실제 DDS 발행은
 * 별도 스레드가 담당하므로 trylock()이 실패해도(발행 스레드가 밀려
 * 있어도) 이번 TF 샘플만 버려질 뿐 1kHz 루프는 절대 블록되지 않는다.
 */
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <mujoco/mujoco.h>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/qos.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp>

namespace icir_tutorial_pinocchio
{

// MJCF(GEN3_URDF_V12.xml)의 카메라 이름, 런치 파일이 sensor에 준 frame_name과
// 짝을 이룬다.
constexpr const char* kCameraName = "wrist_cam";
constexpr const char* kCameraFrame = "wrist_camera_frame";
// 3인칭 카메라. 손목 카메라가 등에 붙으면 사람을 못 잡아 계획이 개루프가 된다.
// 촉진 씬은 랫풀다운 머신에 붙은 카메라(rack_cam, 2026-11-03), 다른 허스키 씬은 마스트(husky_cam)다. 씬에 있는 것을 모두 낸다.
// 둘 다 없는 씬(판다 단독)도 있으므로, 없으면 조용히 손목 것만 낸다.
// OpenArm 씬은 손목 카메라 없이 머리 ZED 왼쪽 렌즈(camera_head_left)로 본다(2026-11-24).
constexpr std::array<std::pair<const char*, const char*>, 3> kExtraCameras{{
    {"rack_cam", "rack_camera_frame"}, {"husky_cam", "husky_camera_frame"},
    {"camera_head_left", "camera_head_left_frame"}}};
constexpr const char* kWorldFrame = "world";

// 카메라 말고 같이 내보내는 body들. 카메라 플러그인에 얹은 이유는 하는 일이
// 같아서다 - mjData의 월드 포즈를 읽어 같은 RealtimePublisher로 /tf에 싣는다.
//
// smplx_mannequin: 정지 마네킹은 mocap body라 뷰어에서 Ctrl+드래그로 움직일 수
// 있다. 움직이면 생성기가 구워둔 정답 관절 좌표가 낡으므로, 지금 어디에 있는지를
// 같이 내보낸다. 소비자는 이 TF를 정답 관절 좌표에 곱한다.
//
// 나머지 스물둘: 운동 씬의 몸은 관절이 달려 매 스텝 움직인다. 자세가 고정이라야
// 성립하는 정답 JSON을 구울 수가 없으므로, 관절 위치 자체를 여기서 낸다 -
// 시뮬레이터가 FK를 이미 돌려 xpos에 갖고 있는 값이라 새로 계산할 것이 없다.
// 왼쪽이 SMPLSim이 MJCF에 붙인 body 이름이고, 프레임 이름은 SMPL-X 관절명을
// 따른다(정답 JSON과 같은 이름이라 소비자가 매핑을 또 들고 있지 않아도 된다).
// 순서와 집합은 pose_error.JOINT_NAMES와 같아야 하며 test_viewer_joint_tf.py가
// 그것을 지킨다. 손가락/턱/눈(SMPL-X 22번 이후)은 뺀다 - 운동 자세를 가르는
// 정보가 없고 인식이 가장 못 맞히는 부위다.
//
// body 원점은 관절 위치이지 표면이 아니다. Chest가 흉곽 '앞'이 아니라 척추 위에
// 있는 이유다 - 정지 마네킹의 spine3과 0.1mm 이내로 같은 점이다.
struct BodyFrame
{
  const char* body;
  const char* frame;
};
constexpr BodyFrame kExtraBodies[] = {
  {"smplx_mannequin", "smplx_mannequin"},
  {"Pelvis", "smplx_pelvis"},
  {"L_Hip", "smplx_left_hip"},           {"R_Hip", "smplx_right_hip"},
  {"Torso", "smplx_spine1"},
  {"L_Knee", "smplx_left_knee"},         {"R_Knee", "smplx_right_knee"},
  {"Spine", "smplx_spine2"},
  {"L_Ankle", "smplx_left_ankle"},       {"R_Ankle", "smplx_right_ankle"},
  {"Chest", "smplx_spine3"},
  {"L_Toe", "smplx_left_foot"},          {"R_Toe", "smplx_right_foot"},
  {"Neck", "smplx_neck"},
  {"L_Thorax", "smplx_left_collar"},     {"R_Thorax", "smplx_right_collar"},
  {"Head", "smplx_head"},
  {"L_Shoulder", "smplx_left_shoulder"}, {"R_Shoulder", "smplx_right_shoulder"},
  {"L_Elbow", "smplx_left_elbow"},       {"R_Elbow", "smplx_right_elbow"},
  {"L_Wrist", "smplx_left_wrist"},       {"R_Wrist", "smplx_right_wrist"},
};

// update()는 1000Hz 실시간 스레드에서 호출된다. 카메라 발행 레이트에 맞춰
// 내린다. 이 값을 올리면 실시간 루프에 부담이 간다.
// 한때 120Hz 였다. 소비자가 이미지 스탬프의 TF 를 기다리느라 멈칫하는 것을 막으려고
// 영상 주기의 두 배로 올린 값이었는데, 그 대기 자체가 뷰어에서 사라졌다(뷰어는 정확한
// 스탬프 조회가 실패하면 즉시 최신 TF 를 쓴다). 기다리는 쪽이 없으니 앞지를 필요도 없다.
//
// 대신 발행량이 소비자 비용으로 돌아왔다. 관절 TF 까지 한 메시지에 24개라 120Hz 면
// 초당 2880개이고, 파이썬 뷰어의 TransformListener 가 그걸 전부 역직렬화하면서
// 영상 콜백과 GIL 을 다툰다. 30Hz 로 내리면 초당 720개다. 스탬프가 최대 33ms
// 묵어지지만 그동안 카메라가 움직이는 거리는 팔 속도 기준 4mm 안쪽이다.
constexpr double kPublishRateHz = 30.0;

// MuJoCo(-Z 전방/+Y 상) -> ROS 광학(+Z 전방/+Y 하). X축 180도 회전.
// update()마다 새로 만들 필요 없는 상수라 파일 스코프로 뺐다.
const tf2::Matrix3x3 kMujocoToOptical(
  1.0, 0.0, 0.0,
  0.0, -1.0, 0.0,
  0.0, 0.0, -1.0);

class CameraPosePlugin : public mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase
{
public:
  bool init(rclcpp::Node::SharedPtr node, const mjModel* model, mjData* /*data*/) override
  {
    node_ = node;
    camera_id_ = mj_name2id(model, mjOBJ_CAMERA, kCameraName);
    // OpenArm 씬은 손목 카메라가 없다 - 머리 ZED 가 있으면 그것만 낸다.
    const bool has_head_cam = mj_name2id(model, mjOBJ_CAMERA, "camera_head_left") >= 0;
    if (camera_id_ < 0 && !has_head_cam)
    {
      // init()이 false를 반환하면 mujoco_ros2_control 쪽이 이를
      // std::runtime_error로 바꿔 on_init()을 중단시킨다. 즉 "TF만 안 나감"이
      // 아니라 시뮬레이션 자체가 뜨지 않는다 - MJCF에서 카메라 이름을 바꾼
      // 사람이 controller_manager 실패를 엉뚱하게 디버깅하지 않도록 명확히 적는다.
      RCLCPP_ERROR(node_->get_logger(),
                   "CameraPosePlugin: MJCF에 '%s' 카메라가 없습니다. "
                   "시뮬레이션을 시작할 수 없습니다.",
                   kCameraName);
      return false;
    }

    // /tf는 reliable + KeepLast(100)인 tf2_ros 기본 QoS와 호환돼야
    // rviz2 같은 기존 tf 구독자가 그대로 붙는다. 실제 발행은
    // RealtimePublisher의 별도 스레드가 담당하므로 이 reliable QoS가
    // 1kHz 스레드를 블록하지 않는다.
    auto tf_publisher = node_->create_publisher<tf2_msgs::msg::TFMessage>(
      "/tf", tf2_ros::DynamicBroadcasterQoS());
    realtime_tf_publisher_ =
      std::make_shared<realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>>(tf_publisher);

    // header.frame_id/child_frame_id는 매 호출 바뀌지 않는다. 여기서 한 번만
    // 채워 두면 update()는 숫자만 쓰면 된다 (child_frame_id 문자열 할당을
    // 1kHz 루프에서 반복하지 않는다).
    // 몸은 없어도 된다. 씬마다 있는 body가 다르고(정지 마네킹 씬에는 마네킹만,
    // 운동 씬에는 관절 여섯만 있다), 몸 없는 씬에 붙어도 카메라 TF는 계속
    // 나가야 하므로 카메라와 달리 실패로 취급하지 않는다.
    for (const auto& entry : kExtraBodies)
    {
      const int id = mj_name2id(model, mjOBJ_BODY, entry.body);
      if (id >= 0)
      {
        body_ids_.push_back(id);
        body_frames_.push_back(entry.frame);
      }
    }

    if (camera_id_ >= 0) {
      camera_ids_.push_back(camera_id_);
      camera_frames_.push_back(kCameraFrame);
    }
    for (const auto& [name, frame] : kExtraCameras)
    {
      const int id = mj_name2id(model, mjOBJ_CAMERA, name);
      if (id < 0) continue;
      camera_ids_.push_back(id);
      camera_frames_.push_back(frame);
      RCLCPP_INFO(node_->get_logger(),
                  "CameraPosePlugin: '%s'(id=%d) 도 찾았습니다. %s -> %s TF 를 같이 냅니다.",
                  name, id, kWorldFrame, frame);
    }
    if (camera_ids_.size() == 1)
    {
      // 이 줄이 뜨면 뷰어의 보조 카메라는 TF 가 없어 NLF 입력으로 못 들어간다.
      RCLCPP_INFO(node_->get_logger(), "CameraPosePlugin: 이 씬에는 3인칭 카메라가 없어 손목 카메라 TF 만 냅니다.");
    }

    realtime_tf_publisher_->msg_.transforms.resize(camera_ids_.size() + body_ids_.size());
    for (size_t i = 0; i < camera_ids_.size(); ++i)
    {
      auto& camera_transform = realtime_tf_publisher_->msg_.transforms[i];
      camera_transform.header.frame_id = kWorldFrame;
      camera_transform.child_frame_id = camera_frames_[i];
    }

    RCLCPP_INFO(node_->get_logger(),
                "CameraPosePlugin: '%s'(id=%d)의 포즈를 %s -> %s TF로 %.0fHz 발행합니다.",
                kCameraName, camera_id_, kWorldFrame, kCameraFrame, kPublishRateHz);

    for (size_t i = 0; i < body_ids_.size(); ++i)
    {
      auto& body = realtime_tf_publisher_->msg_.transforms[camera_ids_.size() + i];
      body.header.frame_id = kWorldFrame;
      body.child_frame_id = body_frames_[i];
      RCLCPP_INFO(node_->get_logger(),
                  "CameraPosePlugin: body(id=%d)의 포즈도 %s -> %s TF로 같이 냅니다.",
                  body_ids_[i], kWorldFrame, body_frames_[i]);
    }
    if (body_ids_.empty())
    {
      RCLCPP_INFO(node_->get_logger(),
                  "CameraPosePlugin: 이 모델에는 아는 몸 body가 없어 카메라 TF만 냅니다.");
    }
    return true;
  }

  void update(const mjModel* /*model*/, mjData* data) override
  {
    // 실시간 스레드다. 힙 할당과 블로킹 발행을 모두 피한다.
    // - 스로틀: data->time이 되감기면(리셋 등) 스로틀이 영원히 멈추지
    //   않도록 기준 시각을 다시 잡는다.
    // - 발행: RealtimePublisher::trylock()이 실패하면(비realtime
    //   발행 스레드가 이전 메시지를 아직 보내는 중이면) 이번 TF 샘플은
    //   버리고 다음 주기에 다시 시도한다 - 1kHz 루프는 절대 블록되지 않는다.
    if (data->time < last_publish_time_)
    {
      last_publish_time_ = data->time;
    }
    if (data->time - last_publish_time_ < 1.0 / kPublishRateHz)
    {
      return;
    }
    last_publish_time_ = data->time;

    if (!realtime_tf_publisher_->trylock())
    {
      return;
    }

    // use_sim_time=true이므로 이미지 스탬프와 같은 시계다. 이게 맞아야
    // 소비자가 "이 이미지를 찍던 순간의 카메라 위치"를 조회할 수 있다.
    const auto stamp = node_->now();
    for (size_t i = 0; i < camera_ids_.size(); ++i)
    {
      const mjtNum* pos = data->cam_xpos + 3 * camera_ids_[i];
      const mjtNum* mat = data->cam_xmat + 9 * camera_ids_[i];  // row-major 3x3

      const tf2::Matrix3x3 mujoco_rotation(
        mat[0], mat[1], mat[2],
        mat[3], mat[4], mat[5],
        mat[6], mat[7], mat[8]);

      tf2::Quaternion quaternion;
      (mujoco_rotation * kMujocoToOptical).getRotation(quaternion);

      auto& camera_transform = realtime_tf_publisher_->msg_.transforms[i];
      camera_transform.header.stamp = stamp;
      camera_transform.transform.translation.x = pos[0];
      camera_transform.transform.translation.y = pos[1];
      camera_transform.transform.translation.z = pos[2];
      camera_transform.transform.rotation.x = quaternion.x();
      camera_transform.transform.rotation.y = quaternion.y();
      camera_transform.transform.rotation.z = quaternion.z();
      camera_transform.transform.rotation.w = quaternion.w();
    }

    // 카메라와 달리 축 변환이 없다. 이건 광학 프레임이 아니라 그냥 body
    // 프레임이고, 소비자(뷰어)는 마네킹 TF는 정답 관절 좌표에 그대로 곱하고
    // 관절 TF는 위치만 읽는다.
    for (size_t i = 0; i < body_ids_.size(); ++i)
    {
      const mjtNum* body_pos = data->xpos + 3 * body_ids_[i];
      const mjtNum* body_mat = data->xmat + 9 * body_ids_[i];

      tf2::Quaternion body_quaternion;
      tf2::Matrix3x3(
        body_mat[0], body_mat[1], body_mat[2],
        body_mat[3], body_mat[4], body_mat[5],
        body_mat[6], body_mat[7], body_mat[8]).getRotation(body_quaternion);

      auto& body = realtime_tf_publisher_->msg_.transforms[camera_ids_.size() + i];
      body.header.stamp = stamp;
      body.transform.translation.x = body_pos[0];
      body.transform.translation.y = body_pos[1];
      body.transform.translation.z = body_pos[2];
      body.transform.rotation.x = body_quaternion.x();
      body.transform.rotation.y = body_quaternion.y();
      body.transform.rotation.z = body_quaternion.z();
      body.transform.rotation.w = body_quaternion.w();
    }

    realtime_tf_publisher_->unlockAndPublish();
  }

  void cleanup() override
  {
    realtime_tf_publisher_.reset();
  }

private:
  rclcpp::Node::SharedPtr node_;
  realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>::SharedPtr realtime_tf_publisher_;
  int camera_id_ = -1;
  std::vector<int> camera_ids_;
  std::vector<const char*> camera_frames_;
  std::vector<int> body_ids_;
  std::vector<const char*> body_frames_;
  double last_publish_time_ = -1.0;
};

}  // namespace icir_tutorial_pinocchio

PLUGINLIB_EXPORT_CLASS(icir_tutorial_pinocchio::CameraPosePlugin,
                       mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
