cmake_minimum_required(VERSION 3.8)
project(icir_tutorial_pinocchio_ros2)

# C++ 표준 설정
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Ofast)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(mujoco_ros2_control_msgs REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(realtime_tools REQUIRED)


find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(Boost REQUIRED COMPONENTS system)


include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
)


add_library(${PROJECT_NAME} SHARED
  utility/urdf_to_pin.cpp
  utility/math_functions.cpp
)

# ROS 2 의존성 연결 
ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  std_msgs
  geometry_msgs
  mujoco_ros2_control_msgs
  hardware_interface
  pluginlib
  realtime_tools
)


target_link_libraries(${PROJECT_NAME} 
  pinocchio::pinocchio 
  Eigen3::Eigen
)


target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)


add_executable(${PROJECT_NAME}_simulation src/icir_tutorial_pinocchio_sim.cpp)

# force_estimator.hpp는 헤더 온리라 utility/를 인클루드 경로에 넣는다.
target_include_directories(${PROJECT_NAME}_simulation PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/utility
)

target_link_libraries(${PROJECT_NAME}_simulation
  ${PROJECT_NAME}
)

ament_target_dependencies(${PROJECT_NAME}_simulation
  rclcpp
  geometry_msgs
  mujoco_ros2_control_msgs
)


install(TARGETS ${PROJECT_NAME} ${PROJECT_NAME}_simulation
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch rviz rqt models config
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  utility/wrist_cam_viewer.py
  utility/camera_projection.py
  utility/nlf_estimator.py
  utility/pose_error.py
  utility/force_monitor.py
  DESTINATION lib/${PROJECT_NAME}
)

# --- 카메라 포즈 플러그인 ------------------------------------------------
# mjData의 카메라 포즈를 TF로 내보낸다. vendored mujoco_ros2_control을
# 포크하는 대신 그쪽이 제공하는 pluginlib 인터페이스에 꽂는다.
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(mujoco_ros2_control_plugins REQUIRED)

add_library(camera_pose_plugin SHARED src/camera_pose_plugin.cpp)
ament_target_dependencies(camera_pose_plugin
  rclcpp
  pluginlib
  tf2
  tf2_ros
  tf2_msgs
  geometry_msgs
  realtime_tools
  mujoco_ros2_control_plugins
)
# --- 힘 신호 플러그인 ----------------------------------------------------
# 토크 잔차 외력 추정에 필요한 mjData 신호(qacc 등)와 검증용 프로브 접촉력을
# 발행한다. joint_states에는 qacc가 없고, 수치미분으로 만들면 노이즈가
# 신호를 덮으므로 시뮬레이터 값을 그대로 받아온다.
find_package(std_msgs REQUIRED)

add_library(force_signals_plugin SHARED src/force_signals_plugin.cpp)
ament_target_dependencies(force_signals_plugin
  rclcpp
  pluginlib
  std_msgs
  realtime_tools
  mujoco_ros2_control_plugins
)

# --- 사람 운동 플러그인 ------------------------------------------------
# 관절이 달린 마네킹에게 랫풀다운을 시킨다. 자세 표(latpulldown_motion_poses.hpp)를
# include하므로 이 패키지의 include 디렉터리가 필요하다. mujoco 헤더는
# mujoco_ros2_control_plugins가 전이로 준다 - mujoco_vendor를 직접 걸면
# libmujoco.so 경로가 상대경로로 깨져 링크가 실패한다.
add_library(person_motion_plugin SHARED src/person_motion_plugin.cpp)
target_include_directories(person_motion_plugin PRIVATE include)
ament_target_dependencies(person_motion_plugin
  rclcpp
  pluginlib
  std_msgs
  mujoco_ros2_control_plugins
)

pluginlib_export_plugin_description_file(mujoco_ros2_control_plugins
  icir_tutorial_pinocchio_plugins.xml)

install(TARGETS camera_pose_plugin force_signals_plugin person_motion_plugin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include/
)

ament_package()
