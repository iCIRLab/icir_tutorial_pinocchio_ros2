import os
import sys
import tempfile
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    try:
        pkg_share      = get_package_share_directory('icir_tutorial_pinocchio_ros2')
        gen3_desc_path = get_package_share_directory('icir_gen3_description')
    except PackageNotFoundError as e:
        print(f"Package not found: {e}")
        gen3_desc_path = ""

    # 마네킹 자세를 고른다. stand와 prone은 한 자세로 굳힌 메시를 쓰는 촉진용
    # 씬이고, make_smplx_mannequin.py --posture <자세>로 먼저 구워야 한다.
    #
    # LaunchConfiguration이 아니라 sys.argv에서 직접 읽는다. 씬 XML 경로가 아래
    # robot_description 문자열에 박히는데, 그건 런치 기술을 만드는 시점에
    # 완성돼야 해서 실행 시점에 풀리는 치환자를 못 넣는다.
    # OpaqueFunction으로 감싸면 정석대로 되지만 이 함수 전체를 다시
    # 들여써야 한다. 이런 인자가 하나 더 늘어나면 그때 옮기자.
    posture = next((a.split(':=', 1)[1] for a in sys.argv
                    if a.startswith('posture:=')), 'stand')
    if posture not in ('stand', 'prone'):
        raise ValueError(
            f"posture는 stand, prone 중 하나여야 한다: {posture!r}")

    scene_xml = {'stand': 'kinova_arm_workout.xml',
                 'prone': 'kinova_arm_workout_prone.xml'}[posture]
    kinova_arm_xml   = os.path.join(gen3_desc_path, '7dof/urdf', scene_xml)
    urdf_file_path   = os.path.join(gen3_desc_path, '7dof/urdf/GEN3_URDF_V12.urdf')
    # Gripper replaced by the massage probe in GEN3_URDF_V12.xml; the URDF is no
    # longer injected so robot_description matches the MJCF joint set (7, not 11).
    # gripper_urdf_path = os.path.join(get_package_share_directory('kortex_description'), 'grippers/gen3_lite_2f/urdf/gen3_gripper.urdf')
    rviz_config_path = os.path.join(pkg_share, 'rviz', 'simulation.rviz')

    with open(urdf_file_path, 'r') as f:
        robot_desc = f.read()
    # with open(gripper_urdf_path, 'r') as f:
    #     gripper_section = f.read()

    ros2_control_section = f"""
<ros2_control name="KinovaSystem" type="system">
  <hardware>
    <plugin>mujoco_ros2_control/MujocoSystemInterface</plugin>
    <param name="mujoco_model">{kinova_arm_xml}</param>
    <param name="headless">false</param>
  </hardware>
  <sensor name="wrist_cam">
    <param name="frame_name">wrist_camera_frame</param>
    <param name="info_topic">/camera/wrist/camera_info</param>
    <param name="image_topic">/camera/wrist/image_raw</param>
    <param name="depth_topic">/camera/wrist/depth/image_raw</param>
  </sensor>
</ros2_control>
"""
    # robot_desc = robot_desc.replace('</robot>', gripper_section + ros2_control_section + '</robot>')
    robot_desc = robot_desc.replace('</robot>', ros2_control_section + '</robot>')

    urdf_tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.urdf', delete=False)
    urdf_tmp.write(robot_desc)
    urdf_tmp.close()

    pub_mode_arg = DeclareLaunchArgument('pub_mode', default_value='false')
    # 값은 위에서 이미 읽었다. 여기 선언은 ros2 launch --show-args에 뜨게 하려는 것.
    posture_arg = DeclareLaunchArgument(
        'posture', default_value='stand',
        description='마네킹 자세: stand(서 있음), prone(엎드림)')

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_desc}],
    )

    mujoco_node = Node(
        package='mujoco_ros2_control',
        executable='ros2_control_node',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'robot_description': robot_desc},
            {'update_rate': 1000},
            {'window_scale': 0.6},
            {'mujoco_plugins.mujoco_ros_interface.type': 'mujoco_ros2_control_plugins/MujocoRosInterfacePlugin'},
            # 손목 카메라 포즈를 world -> wrist_camera_frame TF로 발행한다.
            # 이게 없으면 카메라가 월드 어디에 있는지 아무도 모른다.
            {'mujoco_plugins.camera_pose.type': 'icir_tutorial_pinocchio/CameraPosePlugin'},
            # 토크 잔차 외력 추정에 필요한 qacc/qfrc_actuator와, 그 추정값의
            # 정답인 qfrc_constraint/qfrc_passive를 /mujoco_ros/force_signals로 발행한다.
            {'mujoco_plugins.force_signals.type': 'icir_tutorial_pinocchio/ForceSignalsPlugin'},
        ],
        remappings=[('~/robot_description', '/robot_description')],
    )

    simulation_node = Node(
        package='icir_tutorial_pinocchio_ros2',
        executable='icir_tutorial_pinocchio_ros2_simulation',
        name='icir_gen3_pinocchio_sim',
        output='screen',
        arguments=['-keyboard'],
        prefix="gnome-terminal --wait --disable-factory -- ",
        parameters=[{
            'urdf_path': gen3_desc_path,
            'urdf_name': '/7dof/urdf/GEN3_URDF_V12.urdf',
            # 등 법선과 촉진 LOOK 자세가 자세마다 다르다. 안 넘기면 서 있는
            # 값으로 돌아 엎드린 마네킹의 옆구리를 향해 다가간다.
            'posture': posture,
        }]
    )

    # RViz 비활성화
    # rviz_node = Node(
    #     package='rviz2',
    #     executable='rviz2',
    #     name='rviz2',
    #     arguments=['-d', rviz_config_path],
    #     output='screen'
    # )

    # Live view of the wrist camera (see wrist_cam_viewer.py). It subscribes
    # to the wrist camera image/info topics and, in groundtruth mode,
    # reprojects the known mannequin joint positions into the frame to
    # verify camera pose, coordinate conventions, and intrinsics are correct.
    wrist_cam_viewer_node = Node(
        package='icir_tutorial_pinocchio_ros2',
        executable='wrist_cam_viewer.py',
        name='wrist_cam_viewer',
        # 자세마다 정답 관절 파일이 다르다. 안 넘기면 서 있는 자세의 정답을
        # 엎드린 씬에 겹쳐 그려서 오차가 통째로 틀린 값이 된다.
        arguments=['--posture', posture],
        # 이미지와 TF는 전부 시뮬레이터가 sim 시각으로 찍어 보낸다. 뷰어만
        # 시스템 시각으로 돌면 lookup_transform의 대기가 다른 시계를 기준으로
        # 돌아 "Lookup would require extrapolation into the future" 경고가
        # 계속 나고, tf_gap_ms 진단값도 의미가 없어진다.
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    force_plot_node = Node(
        package='rqt_plot',
        executable='rqt_plot',
        name='force_plot',
        arguments=[
            '/icir/force/target/data',
            '/icir/force/estimated/data',
            '/icir/force/measured/data',
        ],
        output='screen',
    )

    delayed_force_plot = TimerAction(period=4.0, actions=[force_plot_node])

    # Short delay so mujoco_node is up before the gravity-comp node starts
    # commanding torques - longer than this and the arm free-falls under
    # gravity before anything is compensating for it and settles sagging.
    delayed_pinocchio = TimerAction(period=1.0, actions=[simulation_node])

    return LaunchDescription([
        pub_mode_arg,
        posture_arg,
        robot_state_publisher_node,
        mujoco_node,
        delayed_pinocchio,
        wrist_cam_viewer_node,
        # rviz_node,          # rviz 꺼놓음
        delayed_force_plot,
    ])
