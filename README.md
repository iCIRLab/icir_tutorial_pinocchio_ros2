# icir_tutorial_pinocchio_ros2

> CNU iCIR Lab tutorial package for the [Pinocchio](https://stack-of-tasks.github.io/pinocchio/) library and [MuJoCo](https://mujoco.org/) simulation.

All source codes are ported and optimized for **ROS 2 Humble** (originally written for ROS Noetic — see [icir_tutorial_pinocchio](https://github.com/iCIRLab/icir_tutorial_pinocchio) for the ROS 1 version).

---

## Table of Contents

- [1. Installation](#1-installation)
  - [System Dependencies](#system-dependencies)
  - [Pinocchio](#pinocchio)
  - [MuJoCo](#mujoco)
- [2. Prerequisites](#2-prerequisites)
- [3. Run](#3-run)
- [4. Usage](#4-usage)

---

## 1. Installation

### System Dependencies

```bash
sudo apt install git curl cmake-curses-gui
```

The rest of the ROS 2 dependencies (`ros2_control_cmake`, `hardware_interface`, `pluginlib`, `realtime_tools`, `controller_manager`, `robot_state_publisher`, `rviz2`, `rqt_gui`, `xacro`, `joint_state_publisher_gui`, `libeigen3-dev`, plus everything `mujoco_ros2_control`/`mujoco_vendor` need) are resolved automatically with `rosdep` once all repos are cloned — see [3. Run](#3-run). Don't hand-install these one by one; `mujoco_ros2_control`/`mujoco_vendor` are forked repos and their dependency list can change upstream.

### Pinocchio

Pinocchio itself is available directly from the ROS apt repository:

```bash
sudo apt install ros-humble-pinocchio
```

`eigenpy`/`eiquadprog` are still pulled from the robotpkg apt repository ([instructions](https://stack-of-tasks.github.io/pinocchio/download.html)):

```bash
sudo apt install -qqy lsb-release gnupg2 curl
sudo mkdir -p /etc/apt/keyrings
curl http://robotpkg.openrobots.org/packages/debian/robotpkg.asc | sudo tee /etc/apt/keyrings/robotpkg.asc
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub $(lsb_release -cs) robotpkg" | sudo tee /etc/apt/sources.list.d/robotpkg.list

sudo apt update
sudo apt install robotpkg-py310-eigenpy
sudo apt install robotpkg-eiquadprog
```

Add the following to your `~/.bashrc`:

```bash
echo "export PATH=/opt/openrobots/bin:$PATH" >> ~/.bashrc
echo "export PKG_CONFIG_PATH=/opt/openrobots/lib/pkgconfig:$PKG_CONFIG_PATH" >> ~/.bashrc
echo "export LD_LIBRARY_PATH=/opt/openrobots/lib:$LD_LIBRARY_PATH" >> ~/.bashrc
echo "export PYTHONPATH=/opt/openrobots/lib/python3.10/site-packages:/opt/openrobots/lib/python3/dist-packages:$PYTHONPATH" >> ~/.bashrc
echo "export CMAKE_PREFIX_PATH=/opt/openrobots:$CMAKE_PREFIX_PATH" >> ~/.bashrc
```

### MuJoCo

No license key is required. `mujoco_vendor` builds MuJoCo from source automatically as part of the workspace (`colcon build`) — just clone it into `src/` as shown below. `rosdep` (see [3. Run](#3-run)) will pull in `patchelf`, which avoids an RPATH warning during that build.

---

## 2. Prerequisites

Clone the required repositories into your workspace `src/`:

```bash
git clone https://github.com/iCIRLab/icir_gen3_robot_description_ros2.git
git clone https://github.com/iCIRLab/mujoco_vendor.git
git clone -b iCIR_custom https://github.com/iCIRLab/mujoco_ros2_control.git
git clone https://github.com/iCIRLab/icir_tutorial_pinocchio_ros2.git
```

---

## 3. Run

Resolve the remaining ROS 2 dependencies for every package now sitting in `src/` (safe to re-run any time):

```bash
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

Then build and launch:

```bash
colcon build --symlink-install
source install/setup.bash
ros2 launch icir_tutorial_pinocchio_ros2 simulation.launch.py
```

---

## 4. Usage

### Home position (press `h`)

https://github.com/user-attachments/assets/92574f97-9768-4140-acf0-995aa07c7cc5

### Jog (press `u`, `j`, `i`, `k`, `o`, `l`)

https://github.com/user-attachments/assets/7399f540-36b7-4f2d-b4c1-bd56b4d59362

### Gripper (press `f`, `c`)

https://github.com/user-attachments/assets/fcb842e1-7930-4c94-9d57-e7b3e47ebde5

### Pick-and-place

**Pick** — double-click the box on the MuJoCo screen

https://github.com/user-attachments/assets/10208772-2f3f-4422-89bb-67ceaa9c9e1b

**Place** — double-click a position on the table

https://github.com/user-attachments/assets/f34fb094-8295-42fd-99d9-a41f767227c7
