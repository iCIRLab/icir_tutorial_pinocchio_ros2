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

install(DIRECTORY launch rviz
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include/
)

ament_package()
