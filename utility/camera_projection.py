#!/usr/bin/env python3
"""월드 좌표를 카메라 이미지 픽셀로 투영한다.

ROS에 의존하지 않는다 - 런치 없이 테스트되고, 오프라인 평가에서 그대로
재사용한다.

카메라 프레임은 ROS 광학 관례(+Z 전방 / +Y 하 / +X 우)를 전제한다.
MuJoCo 관례(-Z 전방 / +Y 상)에서의 변환은 camera_pose_plugin.cpp가
TF를 발행하기 전에 이미 끝냈다. 여기서 다시 뒤집지 말 것.
"""
import numpy as np


def quaternion_to_matrix(x, y, z, w):
    """단위 쿼터니언 -> (3,3) 회전행렬."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_matrix(translation, quaternion):
    """평행이동 (x,y,z)와 쿼터니언 (x,y,z,w)로 (4,4) 동차변환을 만든다."""
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_to_matrix(*quaternion)
    matrix[:3, 3] = translation
    return matrix


def project_to_image(points_world, world_to_camera, intrinsics):
    """월드 좌표 점들을 이미지 픽셀로 투영한다.

    points_world:    (N,3) 월드 미터
    world_to_camera: (4,4) 월드 -> 카메라 광학 프레임
    intrinsics:      (3,3) K
    반환: (픽셀 (N,2) float, 카메라 앞에 있는지 (N,) bool)
    """
    points_world = np.atleast_2d(np.asarray(points_world, dtype=np.float64))
    homogeneous = np.hstack([points_world, np.ones((len(points_world), 1))])
    in_camera = (np.asarray(world_to_camera) @ homogeneous.T).T[:, :3]
    depth = in_camera[:, 2]
    in_front = depth > 1e-6
    safe_depth = np.where(in_front, depth, 1.0)
    pixels = (np.asarray(intrinsics) @ (in_camera / safe_depth[:, None]).T).T[:, :2]
    return pixels, in_front
