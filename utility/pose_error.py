#!/usr/bin/env python3
"""마네킹 정답 관절과 추정 관절의 오차를 산출한다.

지표가 두 개인 이유는 오차 하나로는 원인을 특정할 수 없기 때문이다.

- world_error_mm        : 월드 좌표 그대로 비교. 카메라 포즈/좌표 규약/K가
                          틀려도, NLF가 틀려도 커진다.
- pelvis_aligned_error_mm: 골반을 맞춘 뒤 비교. 평행이동에 불변이므로
                          오직 NLF의 자세/형상 오차만 남는다.

절대만 크고 정렬 후가 작으면 몸 전체가 통째로 밀린 것이고, 원인은 우리
좌표 코드다. 둘 다 크면 NLF가 자세를 못 맞춘 것이다.

ROS에도 NLF에도 의존하지 않는다 - 오프라인 평가에서 그대로 재사용한다.
"""
import json

import numpy as np

# 비교하는 관절. SMPL-X 몸통 22관절이고 순서는 SMPL-X 인덱스 순이다
# (nlf_estimator.SMPLX_JOINT_INDEX와 같은 집합 - test_nlf_estimator.py가 지킨다).
#
# 처음에는 척추 여섯 개뿐이었다. 촉진이 쓰는 것이 척추 궤적뿐이었기 때문인데,
# 그 사이 NLF 쪽은 운동 종류 판별 때문에 팔다리까지 넓혔다. 정답이 여섯 개로
# 남아 있으면 넓힌 절반은 맞는지 틀리는지 확인할 방법이 없다.
JOINT_NAMES = (
    'pelvis',
    'left_hip', 'right_hip',
    'spine1',
    'left_knee', 'right_knee',
    'spine2',
    'left_ankle', 'right_ankle',
    'spine3',
    'left_foot', 'right_foot',
    'neck',
    'left_collar', 'right_collar',
    'head',
    'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
)

_MM_PER_M = 1000.0

# 자세별 (좌우, 세로, 법선) 단위벡터. 법선은 등 바깥 방향이고
# icir_tutorial_pinocchio_sim.hpp의 kBackNormalStand/kBackNormalProne과 같다.
# 세로는 골반 -> 머리 방향이다.
POSTURE_AXES = {
    'stand': ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
    'prone': ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}

AXIS_LABELS = ('좌우', '세로', '법선')


def load_groundtruth(path: str) -> dict:
    """make_smplx_mannequin.py가 내보낸 정답 JSON에서 관절 위치를 읽는다.

    좌표계는 MuJoCo 월드(x 전방, y 좌, z 상), 단위는 미터다.
    """
    with open(path, 'r') as handle:
        data = json.load(handle)
    joints = data['joints']
    # 파일에 있는 것만 읽는다. 관절을 넓히기 전에 구운 파일이 남아 있어도
    # 척추 여섯 개로 계속 돌아가야 한다 - 여기서 KeyError를 내면 뷰어가
    # 정답을 통째로 버려 화면이 빈다.
    return {name: np.asarray(joints[name], dtype=np.float64)
            for name in JOINT_NAMES if name in joints}


def _common_joints(pred: dict, gt: dict):
    return [name for name in JOINT_NAMES if name in pred and name in gt]


def world_error_mm(pred: dict, gt: dict) -> dict:
    """관절별 유클리드 거리(mm). 양쪽에 다 있는 관절만 반환한다."""
    return {
        name: float(np.linalg.norm(np.asarray(pred[name]) - gt[name]) * _MM_PER_M)
        for name in _common_joints(pred, gt)
    }


def pelvis_aligned_error_mm(pred: dict, gt: dict) -> dict:
    """골반을 원점에 맞춘 뒤의 관절별 오차(mm).

    골반 자신은 정의상 항상 0이므로 결과에서 제외한다. 예측과 정답 어느
    쪽이든 골반이 없으면 정렬 기준이 없으므로 빈 dict를 반환한다.
    """
    if 'pelvis' not in pred or 'pelvis' not in gt:
        return {}
    pred_origin = np.asarray(pred['pelvis'])
    gt_origin = gt['pelvis']
    return {
        name: float(
            np.linalg.norm((np.asarray(pred[name]) - pred_origin) - (gt[name] - gt_origin))
            * _MM_PER_M)
        for name in _common_joints(pred, gt)
        if name != 'pelvis'
    }


def axis_error_mm(pred: dict, gt: dict, posture: str) -> dict:
    """관절별 오차를 (좌우, 세로, 법선) 성분으로 쪼갠다. 부호를 남긴다.

    스칼라 거리 하나로는 이 오차를 제어가 흡수할 수 있는지 판단할 수 없다.
    법선 성분은 어드미턴스 힘 루프가 표면까지 알아서 찾아가므로 흡수되지만,
    좌우 성분은 궤적이 척추를 벗어난다는 뜻이라 흡수할 곳이 없다. 같은
    10mm라도 어느 축이냐에 따라 결론이 반대가 된다.

    부호를 남기는 이유는 치우침과 흩어짐이 다른 문제이기 때문이다. 관절이
    모두 한쪽으로 밀려 있으면 좌표 규약이나 배치의 문제이고, 부호가 섞여
    있으면 NLF 자체의 산포다.
    """
    axes = np.asarray(POSTURE_AXES[posture], dtype=np.float64)
    out = {}
    for name in _common_joints(pred, gt):
        delta = (np.asarray(pred[name], dtype=np.float64) - gt[name]) * _MM_PER_M
        out[name] = tuple(float(v) for v in axes @ delta)
    return out


def mean_mm(errors: dict) -> float:
    """오차 dict의 평균. 비어 있으면 nan."""
    if not errors:
        return float('nan')
    return float(np.mean(list(errors.values())))
