import os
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

    kinova_arm_xml   = os.path.join(gen3_desc_path, '7dof/urdf/kinova_arm.xml')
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
</ros2_control>
"""
    # robot_desc = robot_desc.replace('</robot>', gripper_section + ros2_control_section + '</robot>')
    robot_desc = robot_desc.replace('</robot>', ros2_control_section + '</robot>')

    urdf_tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.urdf', delete=False)
    urdf_tmp.write(robot_desc)
    urdf_tmp.close()

    pub_mode_arg = DeclareLaunchArgument('pub_mode', default_value='false')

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
            {'mujoco_plugins.mujoco_ros_interface.type': 'mujoco_ros2_control_plugins/MujocoRosInterfacePlugin'},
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
            'urdf_name': '/7dof/urdf/GEN3_URDF_V12.urdf'
        }]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen'
    )

    rqt_node = Node(
        package='rqt_gui',
        executable='rqt_gui',
        name='rqt_gui',
        output='screen'
    )

    delayed_pinocchio = TimerAction(period=3.0, actions=[simulation_node])

    return LaunchDescription([
        pub_mode_arg,
        robot_state_publisher_node,
        mujoco_node,
        delayed_pinocchio,
        rqt_node,
        rviz_node,
    ])
