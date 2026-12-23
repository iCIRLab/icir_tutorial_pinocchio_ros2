#!/usr/bin/env python3
"""손목 카메라(/camera/wrist/image_raw) 라이브 뷰어.

모드:
  groundtruth - 정답 관절을 카메라 포즈와 K로 역투영해 그린다. 좌표 규약과
                시간 동기가 맞는지 확인하는 계기 교정용이다. NLF를 쓰지 않는다.
  none        - 영상만 표시한다.

실행 (워크스페이스 source 후):
    python3 wrist_cam_viewer.py [--mode groundtruth] [--topic /camera/wrist/image_raw]

역투영이 마네킹 척추 위에 정확히 찍히면 카메라 포즈, 좌표 규약, K, 시간
동기가 모두 옳다는 뜻이다. 이게 확인된 뒤에야 NLF 오차를 NLF 탓으로
해석할 수 있다.
"""
import argparse
import json
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy
import tf2_ros
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from cv_bridge import CvBridge
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, Float32, Float64MultiArray, String
from geometry_msgs.msg import PointStamped

import camera_projection
import pose_error
import nlf_estimator

_GROUNDTRUTH_FILENAME = os.path.join('smplx', 'mannequin_groundtruth.json')

# 계획에 넣기 전 튐 거르개. 사람이 0.5초 안에 0.5m 를 움직이지는 않는다.
_PLAN_JUMP_MAX_M = 0.5
_PLAN_JUMP_WINDOW_SEC = 0.5


def groundtruth_filename(posture: str) -> str:
    """자세별 정답 파일 이름. 서 있는 자세는 접미사 없는 원래 이름을 그대로 쓴다.

    make_smplx_mannequin.py의 paths_for()와 같은 규칙이다 - 한쪽만 바꾸면
    정답 파일을 못 찾고 역투영이 조용히 꺼진다.
    """
    suffix = '' if posture == 'stand' else f'_{posture}'
    return os.path.join('smplx', f'mannequin_groundtruth{suffix}.json')
_WORLD_FRAME = 'world'
# camera_pose_plugin이 내는 마네킹 body 프레임. 사람이 뷰어에서 마네킹을 끌면
# 이 TF만 움직이고 정답 관절 파일은 그대로라, 둘을 여기서 합쳐 쓴다.
_MANNEQUIN_FRAME = 'smplx_mannequin'
# 같은 플러그인이 내는 관절별 TF의 이름 앞머리. 뒤에 SMPL-X 관절명이 붙는다 -
# 정답 JSON의 이름과 같으므로 여기에 매핑표를 또 두지 않는다.
_JOINT_FRAME_PREFIX = 'smplx_'
# NLF 추론 사이 최소 간격 [s]. 매 프레임 돌리면 워커가 GIL 과 GPU 를 계속
# 물고 있어 영상 콜백이 그만큼 밀린다 - 실측으로 화면이 초당 3~5장까지
# 떨어졌고, 같은 구간에서 MuJoCo 렌더 루프도 60Hz 에서 14.9Hz 로 주저앉았다.
# 자세는 초당 5회면 충분하다. 캡처 중에는 이 제한을 걸지 않는다.
_NLF_MIN_INTERVAL_SEC = 0.2

_JOINT_COLOR = (0, 255, 0)
_CHAIN_COLOR = (255, 255, 0)
_PRED_COLOR = (0, 128, 255)
# 발행한 궤적. 초록/청록(정답)과 주황(NLF 추정) 어느 쪽과도 안 헷갈리는 색으로
# 고른다 - 이 선만 팔이 실제로 따라가는 것이라 구별이 되어야 한다.
_PATH_COLOR = (255, 0, 255)
_NLF_MODEL_SUBDIR = 'nlf'

# 척추 사슬. 그리퍼가 접근할 경로이므로 이 순서로 이어 그린다.
# 촉진이 쓰는 척추 사슬. 정의는 nlf_estimator에 한 곳만 두고 여기서는 빌려 쓴다 -
# 예전에 이 파일에 두 벌(_CHAIN과 궤적용 order)이 복제돼 있었다.
_CHAIN = nlf_estimator.SPINE_CHAIN

# 사슬 밖의 관절(팔다리). 운동 종류 판별에 쓰는 것들이라 사슬과 구분해서
# 점으로만 찍는다 - 선으로 이으면 어느 뼈인지 알 수 없는 거미줄이 된다.
_LIMB_COLOR = (0, 165, 255)
# 쓸 만한 관절이 안 나왔을 때 스스로 다시 찍는 횟수. 이유는 _finish_capture 참고.
# 한 번이 10프레임이라 3회를 다 써도 촉진 시퀀스의 캡처 제한시간(60s) 안이다.
_CAPTURE_RETRIES = 3


def smooth_path(points, count: int = 40, degree: int = 3) -> np.ndarray:
    """관절 몇 개를 잇는 꺾은선 대신, 그 점들을 따라가는 곡선 하나를 뽑는다.

    보간이 아니라 최소제곱 근사다. 관절을 반드시 지나가게 하면 NLF의 프레임간
    떨림이 그대로 곡선에 실리고, 관절 간격이 47mm에서 168mm까지 들쭉날쭉해서
    보간 곡선은 짧은 구간에서 부풀어 오른다.

    차수가 3인 이유는 척추 만곡이 둘이기 때문이다. 2차는 한 방향으로만 휘어
    S자를 담지 못한다. 정답 관절 다섯 개에 직접 적합해보면 - 인식 오차가 0인
    조건에서 - 2차는 12.1mm(최대 21.1mm) 벗어나고 부호가 +--+로 번갈아 나온다.
    3차는 6.3mm로 절반이다(실측 2026-08-20, 엎드린 자세).

    2차를 골랐던 근거는 NLF 떨림을 눌러야 한다는 것이었으나, 같은 측정에서
    떨림은 0.7~5.0mm로 나왔다. 막으려던 것보다 막는 비용이 컸다.

    4차로 더 올리지는 않는다. 관절이 다섯 개뿐이라 4차는 자유도가 0인 보간이고,
    애초에 피하려던 꺾은선으로 돌아간다.

    파라미터는 점 사이 거리의 누적이다. 그냥 등간격으로 두면 47mm 구간과
    168mm 구간이 같은 비중을 받아 곡선이 촘촘한 쪽으로 끌려간다.

    점이 둘이면 이미 직선이라 그대로 돌려준다.
    """
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return p
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    deg = min(degree, len(p) - 1)
    ts = np.linspace(t[0], t[-1], count)
    return np.stack([np.polyval(np.polyfit(t, p[:, axis], deg), ts)
                     for axis in range(3)], axis=1)


def _find_pkg_subdir(name: str) -> str:
    """설치된 share 디렉터리를 먼저 보고, 없으면 소스 트리에서 찾는다."""
    try:
        candidate = os.path.join(get_package_share_directory('icir_tutorial_pinocchio_ros2'), name)
        if os.path.isdir(candidate):
            return candidate
    except PackageNotFoundError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', name)


def _find_model_dir() -> str:
    return _find_pkg_subdir('models')


def tf_gap_ms(tf_buffer, target_frame, source_frame, stamp):
    """이미지 스탬프가 버퍼의 최신 TF보다 얼마나 앞서는지(ms). 조회 불가면 nan.

    tf2가 "extrapolation into the future"로 조회를 거부할 때, 그 간격이
    얼마인지가 원인 판별의 핵심 숫자다. 작고 들쭉날쭉하면 단순 전달 지연,
    크고 일정하면 스탬프 소스가 계통적으로 어긋난 것이다.

    nanoseconds로 직접 빼는 이유: get_latest_common_time()은 clock_type이
    SYSTEM_TIME인 Time을 주고 Time.from_msg()는 ROS_TIME을 주는데, rclpy는
    clock_type이 다른 Time의 뺄셈을 TypeError로 거부한다. 두 값 모두 같은
    ROS 시각을 담고 있으므로 정수끼리 빼면 된다.

    예외를 밖으로 내보내지 않는다. 이 함수는 순수 진단용인데 여기서 던진
    예외는 이미지 콜백을 타고 올라가 뷰어를 통째로 죽인다 - 실제로 한 번
    그렇게 죽었다. 진단 코드가 진단 대상을 죽여선 안 된다.
    """
    try:
        latest = tf_buffer.get_latest_common_time(target_frame, source_frame)
        return (Time.from_msg(stamp).nanoseconds - latest.nanoseconds) / 1e6
    except Exception:
        return float('nan')


class PalpationPlanner:
    """NLF 로 본 랫풀다운에서 촉진 계획(정지 목표)을 만든다.

    트레이너는 움직이는 부위가 아니라 거의 안 움직이는 곳(허리 아치, 견갑)을 짚는다(2026-10-19 랫풀다운 전환).
    t 에서 관찰을 시작해 OBSERVE_SEC 동안 본 피부점·법선의 중앙값으로 고정 계획을 낸다. 정답은 쓰지 않는다.
    메시지 형식은 주기 계획 때 그대로다(1차·2차 고조파 0) - 제어기는 바꾸지 않는다.
    """

    # 랫풀다운(2026-10-27)부터는 견갑 사이 척추(spine3)를 짚는다. 견갑에 가장 가까운 SMPL 척추 관절이다.
    # 피부까지 거리는 선 자세 메시에 -x 광선을 쏴서 잰 값(Chest 0.141)을 그대로 쓴다 - 앉은 자세 값은 아직 안 쟀고,
    # 깊이는 접촉이 맞춘다.
    TARGET_JOINT = 'spine3'
    SKIN_BEHIND_JOINT = 0.141    # [m]
    # L 양어깨 누르기 목표: NLF 어깨 관절(left/right_shoulder)에서 몸통 뒤로 이만큼 간 등 피부점.
    # MuJoCo 사람 모델에서 어깨 몸체 위치로 -x 광선을 쏴 잰 값(왼 0.091~0.097, 오른 0.083~0.090, 2026-12-02).
    SHOULDER_SKIN_BEHIND = 0.09  # [m]
    # 누르는 방향은 목표 높이의 등 기울기로 잡는다: 몸통 위 방향을 그 부근 척추 마디(spine2 -> neck)에서 잰다.
    # 골반->목 전체 축은 흉추 후만을 못 담아, 견갑 사이에서는 실제 등보다 덜 숙인 법선이 나온다.
    UP_SEGMENT = ('spine2', 'neck')
    MAX_UNCERTAINTY_MM = 600.0   # TARGET_JOINT 의 NLF 불확실도가 이보다 크면 계획에 안 넣는다(_nlf_loop 참고)
    # [m] 관찰 표본의 중앙값에서 이만큼 먼 피부점은 뺀다. 튐 거르개(0.5초 창)는 추정이 몇 번 비면 창이 닫혀
    # 2.8m 짜리도 통과시켰다.
    FIT_OUTLIER_M = 0.45
    FIT_NORMAL_COS = np.cos(np.radians(45.0))   # 법선이 관찰 중앙값에서 이만큼 넘게 돌면 뺀다
    OBSERVE_SEC = 4.0            # 랫풀다운 한 회
    STATIC_MIN_SAMPLES = 8
    # 주기 칸에는 운동 한 회 길이를 넣는다. 제어기가 비상정지 기준선 창(1~2주기)에 쓴다.
    STATIC_PERIOD_SEC = 4.0

    def __init__(self):
        self.state = 'idle'
        self._samples = []
        self.period = None
        self.t0 = None
        self.coef = None     # (6, 5)
        self.shoulders = None  # (6,) 왼 어깨 피부점, 오른 어깨 피부점

    def start(self):
        self.state = 'observing'
        self._samples = []
        self.period = self.t0 = self.coef = self.shoulders = None

    @classmethod
    def skin_and_normal(cls, joints):
        """NLF 관절에서 등 피부점과 누르는 방향(몸통 앞, 단위). 몸통 로컬 x=앞, y=왼쪽, z=위."""
        up = joints[cls.UP_SEGMENT[1]] - joints[cls.UP_SEGMENT[0]]
        up = up / np.linalg.norm(up)
        lat = (joints['left_shoulder'] + joints['left_hip']) - (joints['right_shoulder'] + joints['right_hip'])
        lat = lat - (lat @ up) * up
        lat = lat / np.linalg.norm(lat)
        fwd = np.cross(lat, up)
        return joints[cls.TARGET_JOINT] - cls.SKIN_BEHIND_JOINT * fwd, fwd

    def evaluate(self, t):
        """계획의 피부점과 법선. 정지 목표라 t 와 무관하다."""
        return self.coef[:3, 0].copy(), self.coef[3:, 0].copy()

    def add(self, t, joints):
        """NLF 결과 하나를 넣는다. 계획이 새로 나오면 발행할 리스트, 아니면 None."""
        if self.state != 'observing':
            return None
        skin, normal = self.skin_and_normal(joints)
        # 가까이서 락온 추정이 망가지면 NaN 이 나온다. 넣으면 계획 전체가 NaN 이 된다.
        if not (np.all(np.isfinite(skin)) and np.all(np.isfinite(normal))):
            return None
        shoulders = np.r_[joints['left_shoulder'] - self.SHOULDER_SKIN_BEHIND * normal,
                          joints['right_shoulder'] - self.SHOULDER_SKIN_BEHIND * normal]
        if not np.all(np.isfinite(shoulders)):
            return None
        self._samples.append((t, skin, normal, shoulders))
        if len(self._samples) < self.STATIC_MIN_SAMPLES or t - self._samples[0][0] < self.OBSERVE_SEC:
            return None
        return self._fix_static(t)

    def _fix_static(self, t):
        """관찰 표본의 중앙값(튄 표본은 뺀다)을 상수 계획으로 굳힌다."""
        y = np.array([np.r_[x[1], x[2], x[3]] for x in self._samples])   # (N, 12): 피부점, 법선, 왼·오른 어깨 피부점
        med = np.median(y, axis=0)
        keep = np.linalg.norm(y[:, :3] - med[:3], axis=1) < self.FIT_OUTLIER_M
        keep &= y[:, 3:] @ (med[3:] / np.linalg.norm(med[3:])) > self.FIT_NORMAL_COS
        if keep.sum() < self.STATIC_MIN_SAMPLES:
            return None
        coef = np.zeros((6, 5))
        med_keep = np.median(y[keep], axis=0)
        coef[:, 0] = med_keep[:6]
        coef[3:, 0] /= np.linalg.norm(coef[3:, 0])
        # 어깨(L, K 목표)는 낮은 쪽 절반의 중앙값. NLF 는 카메라 광선을 따라 멀고 높은 쪽으로만 튀어서(좌우가 바뀐 표본도 그쪽),
        # 8개 중 5개가 튄 런에서 전체 중앙값이 앞 5cm, 위 7cm 밀렸다(2026-12-22).
        sh = y[keep, 6:]
        self.shoulders = np.median(sh[np.argsort(sh[:, 2] + sh[:, 5])[:max(1, len(sh) // 2)]], axis=0)
        self.period, self.t0, self.coef = self.STATIC_PERIOD_SEC, t, coef
        self.state = 'ready'
        return self.message()

    def message(self):
        if self.state != 'ready':
            return [0.0] * 39
        # 33 칸(주기 계획 형식) 뒤에 왼·오른 어깨 피부점 6 칸을 붙인다. 제어기는 33 칸만 읽어도 된다.
        return ([1.0, float(self.period), float(self.t0)] + [float(v) for v in self.coef.reshape(-1)]
                + [float(v) for v in self.shoulders])


def lumbar_angle_deg(joints):
    """요추각 [deg]: 시상면에서 spine2->spine3 마디가 pelvis->spine1 마디보다 뒤로 젖혀진 각. +면 신전(아치).
    시상면 법선은 골반 좌->우 방향이다. 절대값은 SMPL 관절 배치 때문에 임상 요추각(Cobb)과 다르다 - 차이만 본다."""
    right = joints['right_hip'] - joints['left_hip']
    right = right / np.linalg.norm(right)
    a = joints['spine1'] - joints['pelvis']
    b = joints['spine3'] - joints['spine2']
    a, b = a - a.dot(right) * right, b - b.dot(right) * right
    return float(np.degrees(np.arctan2(right.dot(np.cross(a, b)), a.dot(b))))


class ArchJudge:
    """등 아치 3값 판정(정상/말림/과신전). 머신캠(rack_cam) NLF 로 잰 요추각을 처음 BASELINE_SEC 동안의
    중앙값(정상 자세로 시작한다고 본다)과 비교한다. 한 회(WINDOW_SEC) 창의 중앙값으로 판정한다.

    근거(2026-11-16 오프라인, 위상 8~32 / 33): NLF 요추각은 정답과 순서는 맞지만 팔 위치 따라 같은 자세에서도
    20도 흔들리고, 팔을 머리 위로 든 구간(손목이 머리보다 0.25m 넘게 위)은 말림/과신전을 뒤집어 읽었다.
    정상 대비 NLF 차이: 말림(정답 -18.5도) -16, 말림(-11) -7, 과신전(+9) +16, 과신전(+15) +50~70."""
    WRIST_ABOVE_HEAD_MAX_M = 0.22   # 이보다 손목이 높으면 버린다
    WINDOW_SEC = 4.0                # 랫풀다운 한 회
    BASELINE_SEC = 12.0             # 세 회
    MIN_SAMPLES = 3                 # 과신전 땐 팔 거르개에 더 걸려 4초에 3~4개뿐(2026-11-16 실행)
    ROUNDED_DEG = -10.0             # 기준 대비 이보다 작으면 말림
    HYPER_DEG = +7.0                # 기준 대비 이보다 크면 과신전. 실행에선 과신전이 +8~17 로만 읽혔다(오프라인 +50 과 다름)
    # 기준선 하나(위상 무관). 위상별 기준선이면 말림 -11도까지 내려가지만 위상 추정이 필요하다.

    def __init__(self):
        self._samples = []      # (t, 각도)
        self.baseline = None

    def add(self, t, joints):
        """채택하면 각도를, 팔을 들었거나 관절이 없으면 None."""
        try:
            wrist_z = (joints['left_wrist'][2] + joints['right_wrist'][2]) / 2
            if wrist_z - joints['head'][2] > self.WRIST_ABOVE_HEAD_MAX_M:
                return None
            angle = lumbar_angle_deg(joints)
        except (KeyError, ZeroDivisionError):
            return None
        if not np.isfinite(angle):
            return None
        self._samples.append((t, angle))
        t_first = self._samples[0][0]
        if self.baseline is None and t - t_first >= self.BASELINE_SEC:
            self.baseline = float(np.median([a for ts, a in self._samples if ts - t_first <= self.BASELINE_SEC]))
        self._samples = [(ts, a) for ts, a in self._samples
                         if self.baseline is None or t - ts <= self.WINDOW_SEC]
        return angle

    def verdict(self):
        """('보정중'|'모름'|'정상'|'말림'|'과신전', 기준 대비 차이 또는 nan)"""
        if self.baseline is None:
            return '보정중', float('nan')
        if len(self._samples) < self.MIN_SAMPLES:
            return '모름', float('nan')
        delta = float(np.median([a for _, a in self._samples])) - self.baseline
        if delta < self.ROUNDED_DEG:
            return '말림', delta
        if delta > self.HYPER_DEG:
            return '과신전', delta
        return '정상', delta


class WristCamViewer(Node):
    def __init__(self, topic: str, info_topic: str, mode: str, camera_frame: str,
                 capture_path: str = '', capture_frames: int = 10,
                 max_uncertainty_mm: float = 80.0,
                 groundtruth_file: str = _GROUNDTRUTH_FILENAME,
                 posture: str = 'stand',
                 detector_weights: str = 'yolov8n.pt',
                 aux_topic: str = '', aux_info_topic: str = '',
                 aux_camera_frame: str = ''):
        super().__init__('wrist_cam_viewer')
        self._posture = posture
        self._bridge = CvBridge()
        self.window_name = 'wrist_cam'
        self._mode = mode
        self._camera_frame = camera_frame
        self._intrinsics = None

        # 보조 카메라. 한 대로는 두 단계를 다 못 본다 - 멀리 있는 계획 단계는
        # 허스키 카메라가, 등에 붙는 촉진 단계는 손목 카메라가 잡는다. 관절은
        # 어느 쪽에서 나오든 월드 좌표라 계획은 하나로 합친다.
        # 보조 프레임은 화면에 그리지 않고 NLF 입력으로만 쓴다.
        self._aux_camera_frame = aux_camera_frame
        self._aux_intrinsics = None
        self._aux_stamp = None

        self._tf_buffer = tf2_ros.Buffer()
        # TransformListener는 /tf 구독을 ReentrantCallbackGroup에 넣는다.
        # 그래서 main()의 MultiThreadedExecutor 아래에서는 이미지 콜백이
        # TF 도착을 기다리는 동안에도 다른 스레드가 /tf를 처리할 수 있다.
        # spin_thread=True를 쓰면 안 된다 - 별도 노드를 만드는 게 아니라
        # 이 노드를 자기 실행기에 등록하는데, main의 spin이 같은 노드를
        # 가져가면서 rclpy가 앞 실행기에서 제거해버려 전용 스레드가 빈
        # 실행기를 돌게 된다. 효과가 없으면서 있는 것처럼 보인다.
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._groundtruth = None
        if mode in ('groundtruth', 'nlf'):
            path = os.path.join(_find_model_dir(), groundtruth_file)
            if os.path.exists(path):
                try:
                    self._groundtruth = pose_error.load_groundtruth(path)
                    self.get_logger().info(f'정답 관절 {len(self._groundtruth)}개 로드: {path}')
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    # 파일이 잘렸거나 관절 이름이 빠져도 영상은 계속 나와야 한다.
                    self._groundtruth = None
                    self.get_logger().warn(
                        f'정답 파일을 읽지 못해 역투영을 건너뜁니다: {path} ({exc})\n'
                        'utility/make_smplx_mannequin.py로 다시 생성하십시오.')
            else:
                # 계기가 없어도 영상은 계속 나와야 한다.
                self.get_logger().info(
                    f'정답 파일이 없습니다: {path}\n'
                    '관절 TF(smplx_*)가 오면 그걸로 그리고, 안 오면 건너뜁니다. '
                    '정지 마네킹 씬이라면 utility/make_smplx_mannequin.py로 생성하십시오.')

        # 표시용 슬롯. 콜백은 워커 스레드에서, 출력은 메인 스레드에서.
        self._display_frame = None
        self._display_lock = threading.Lock()
        # 보조 카메라 화면. 주 화면과 같은 한 칸짜리 슬롯이다.
        self._aux_display_frame = None
        self.aux_window_name = 'husky_cam'

        # 지연 진단용 누적치. 2초마다 한 줄 내고 비운다. 화면 밀림의 원인이
        # 발행 쪽(프레임이 안 온다)인지 뷰어 쪽(콜백이 오래 걸린다)인지는
        # 이 세 숫자로 갈린다 - 콜백 시간이 도착 간격과 비슷하면 뷰어가
        # 병목이고, 도착 간격만 크면 발행이 못 따라오는 것이다. 스탬프 간격은
        # 카메라가 실제로 렌더한 주기라 시계 종류와 무관하게 읽을 수 있다.
        self._diag_n = 0
        self._diag_cb = 0.0
        self._diag_gap = 0.0
        self._diag_stamp_gap = 0.0
        self._diag_prev_arrival = None
        self._diag_prev_stamp = None
        self._diag_last_report = time.time()
        self._diag_tf = 0.0          # 콜백당 TF 조회에 쓴 시간 [s]
        self._diag_nlf_runs = 0      # 구간 동안 NLF 워커가 돈 횟수
        self._diag_nlf_none = 0      # 그중 결과가 None 이었던 횟수
        self._diag_nlf_box = '-'     # 마지막 박스 출처
        self._diag_nlf_drawn = -1    # 마지막으로 그린 주황 점 중 화면 안 개수 (-1: 안 그림)

        # NLF 입력/결과 슬롯. 각각 한 칸이고 덮어쓴다. 큐를 쓰면 입력과
        # 추론 속도 차이만큼 지연이 무한히 누적된다.
        self._nlf_seen = False      # 첫 결과를 한 번만 로그로 알린다
        self._nlf_last_run = 0.0    # 마지막 추론 시각. _NLF_MIN_INTERVAL_SEC 참고
        self._nlf_input = None      # (frame, stamp, intrinsics, world_to_camera)
        # 보조 카메라는 자기 슬롯을 따로 쓴다. 한 칸을 같이 쓰면 늦게 온 쪽이
        # 앞 프레임을 덮어써서, 두 대를 붙여도 실제로는 한 대만 추론에 들어간다.
        self._nlf_input_aux = None
        self._nlf_take_aux = False  # 워커가 번갈아 집도록
        self._nlf_has_aux = False   # 보조(허스키)캠이 있으면 NLF 는 그쪽만 돈다(캡처 중 제외)
        self._aux_frames = 0        # 보조 프레임이 오긴 오는지 보는 계기(2초 창)
        self._aux_seen = False      # 첫 프레임 로그를 한 번만 내려고
        self._plan_last_spine3 = (None, 0.0)   # 계획에 넣은 마지막 spine3 와 그 시각
        self._nlf_result = None     # (EstimateResult 또는 None, stamp)
        self._nlf_lock = threading.Lock()

        # 척추 궤적 스냅샷. 마네킹은 정지해 있으므로 매 프레임 다시 추정해도
        # 정보가 늘지 않고 인식 잡음만 제어 루프로 들어간다. 한 번 찍어 얼려두고
        # 컨트롤러는 그 파일만 읽는다.
        self._capture_left = 0
        self._capture_retries = 0
        # 마지막으로 발행한 궤적(월드 좌표). NLF 워커가 쓰고 영상 콜백이 읽는데,
        # 배열을 통째로 갈아끼우기만 하므로 잠금은 두지 않는다.
        self._spine_path_world = None
        self._capture_samples = []
        self._capture_lock = threading.Lock()
        self._capture_path = capture_path
        self._capture_frames = capture_frames
        self._max_uncertainty_mm = max_uncertainty_mm
        self._estimator = None
        if mode == 'nlf':
            self._estimator = nlf_estimator.ProcessEstimator(
                os.path.join(_find_model_dir(), _NLF_MODEL_SUBDIR), detector_weights)
            threading.Thread(target=self._nlf_loop, daemon=True).start()

        # 촉진 시퀀스가 캡처를 요청하고 결과를 받아가는 통로.
        #
        # 궤적은 TRANSIENT_LOCAL로 낸다. 시퀀스가 캡처보다 늦게 구독을 시작해도
        # 마지막 값을 받는다.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._spine_pub = self.create_publisher(
            Float64MultiArray, '/icir/spine_path', latched)
        self.create_subscription(Empty, '/icir/capture_spine',
                                 lambda _msg: self.start_capture(), 1)

        # 촉진 계획: 제어기 t -> /icir/palpation/start, 준비되면 /icir/palpation/plan (래치)
        self._planner = PalpationPlanner()
        self._nlf_log = []   # 오프라인 분석용 (t, 카메라, 준비여부, 관절)
        self._plan_pub = self.create_publisher(Float64MultiArray, '/icir/palpation/plan', latched)
        # 허스키캠 화면 위쪽(머리·어깨 영역)의 움직임 양. 제어기가 누르는 동안 평소보다 크게 줄면 사람이 멈춘 것으로 보고 비상정지한다.
        # 판다 팔은 화면 아래·왼쪽에 있어 이 영역에 안 들어온다(누르기 자세가 고정, 2026-10-12 영상). 배경은 허스키가 서 있어 정지.
        self._motion_pub = self.create_publisher(Float32, '/icir/palpation/person_motion', 10)
        self._motion_prev = None   # (작은 회색 영상, 시각)
        self.create_subscription(Empty, '/icir/palpation/start', self._on_palpation_start, 1)
        # rqt_plot 용 목표 관절(spine1) 세 줄: 정답 TF, 계획(로봇이 따라가는 값), NLF 추정.
        # rqt_plot 은 헤더 시각에서 '벽시계' 시작 시각을 빼서 x 축을 만든다. 그래서 헤더에 시뮬 시각이 아니라
        # 벽시계를 넣는다. NLF 는 이미지를 찍은 시각으로 거슬러 찍어 추론 지연(0.5~2s)만큼 밀리지 않게 한다.
        # 정답과 계획은 NLF 와 따로 30Hz 로 낸다 - 누르는 동안 팔이 사람을 가려 NLF 가 비면 그래프가 멈췄다.
        joint = PalpationPlanner.TARGET_JOINT
        self._eval_est_pub = self.create_publisher(PointStamped, f'/icir/eval/{joint}_nlf', 10)
        self._eval_gt_pub = self.create_publisher(PointStamped, f'/icir/eval/{joint}_gt', 10)
        self._eval_plan_pub = self.create_publisher(PointStamped, f'/icir/eval/{joint}_plan', 10)
        self._eval_recent = []   # 그래프 튐 거르개용 최근 채택 추정 (계획의 중앙값 거르개와 같은 기준)
        self.create_timer(1.0 / 30.0, self._publish_eval, callback_group=ReentrantCallbackGroup())
        # 등 아치 판정. 각도는 rqt_plot 용 Float32(NLF, 정답 TF), 판정은 String.
        self._arch = ArchJudge()
        self._arch_last = None
        self._arch_log = []
        self._lumbar_pub = self.create_publisher(Float32, '/icir/posture/lumbar_angle', 10)
        self._lumbar_gt_pub = self.create_publisher(Float32, '/icir/posture/lumbar_angle_gt', 10)
        self._arch_pub = self.create_publisher(String, '/icir/posture/arch', 10)
        # 촉각 아치 판정: 제어기가 요추를 쓸어 내려가며 잰 아치각(/icir/palpation/stroke 첫 값)을 첫 쓸기와 비교한다.
        self._touch_pub = self.create_publisher(String, '/icir/posture/arch_touch', 10)
        self.create_subscription(Float64MultiArray, '/icir/palpation/stroke', self._on_stroke, 10)

        # ⚠ 발행 쪽(mujoco_cameras.cpp)이 SensorDataQoS(best-effort)로 낸다. 여기서
        # 기본 QoS(reliable)로 구독하면 아예 매칭이 안 돼 화면이 안 온다.
        self.create_subscription(CameraInfo, info_topic, self._on_camera_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data)
        self.get_logger().info(f"'{topic}' 표시 중 - q/ESC로 종료")

        if aux_topic and aux_info_topic and aux_camera_frame:
            # 전용 콜백 그룹에 넣는다. 노드 기본 그룹은 상호배타라 손목 영상
            # 콜백(105~440ms)이 잡고 있는 동안 여기가 한 번도 못 돈다 - 구독은
            # 만들어졌는데 보조 화면이 계속 비어 있던 것이 이것이다.
            aux_group = ReentrantCallbackGroup()
            self.create_subscription(CameraInfo, aux_info_topic, self._on_aux_camera_info,
                                     qos_profile_sensor_data, callback_group=aux_group)
            self.create_subscription(Image, aux_topic, self._on_aux_image,
                                     qos_profile_sensor_data, callback_group=aux_group)
            self._nlf_has_aux = True
            self.get_logger().info(f"보조 카메라 '{aux_topic}' 로 NLF 를 돌린다 (손목은 척추 캡처 때만)")

    # 촉각 판정 문턱 [deg]: spine2 부터 10cm 쓴 윤곽의 기울기(수직 기준, 내려갈수록 몸 안쪽). T 는 한 번만 쓴다.
    # 2026-11-17 시뮬 기록(사람 모델 하나): 정상 27~29, 말림 13, 과신전 41~44. 문턱은 그 사이.
    TOUCH_ROUNDED_BELOW_DEG = 20.0
    TOUCH_HYPER_ABOVE_DEG = 35.0

    # 안전 중단(카메라가 윗등에 막힘)일 때 과신전으로 볼 조건: 그때까지 기울기가 이보다 크고 영상도 과신전.
    TOUCH_ABORT_HYPER_ABOVE_DEG = 30.0

    def _on_stroke(self, msg):
        """T 한 번에 결과 한 줄. 촉각(쓸기 기울기)이 판정이고, 쓸기가 안전 중단되면 영상과 함께 본다."""
        d = list(msg.data) + [float('nan')] * 3
        slope, slope_any, aborted = float(d[0]), float(d[1]), d[2] == 1.0
        recent = [v for t, _, _, _, v in self._arch_log[-200:]
                  if self._arch_log and t > self._arch_log[-1][0] - 20.0 and v in ('정상', '말림', '과신전')]
        vision = max(set(recent), key=recent.count) if recent else '없음'
        if np.isfinite(slope):
            verdict = ('말림' if slope < self.TOUCH_ROUNDED_BELOW_DEG else
                       '과신전' if slope > self.TOUCH_HYPER_ABOVE_DEG else '정상')
            touch = f'요추 기울기 {slope:.1f}도 (말림 <{self.TOUCH_ROUNDED_BELOW_DEG:g} / 과신전 >{self.TOUCH_HYPER_ABOVE_DEG:g})'
        elif aborted:
            part = f'{slope_any:.1f}도' if np.isfinite(slope_any) else '못 잼'
            hyper = (np.isfinite(slope_any) and slope_any > self.TOUCH_ABORT_HYPER_ABOVE_DEG and vision == '과신전')
            verdict = '과신전' if hyper else '판정 불가'
            touch = (f'카메라가 윗등에 막혀 쓸기 중단, 그때까지 기울기 {part}'
                     + (' + 영상 과신전' if hyper else f' (과신전으로 보려면 >{self.TOUCH_ABORT_HYPER_ABOVE_DEG:.0f}도 이고 영상도 과신전)'))
        else:
            verdict, touch = '판정 불가', '등에 덜 닿음'
        self._touch_pub.publish(String(data=verdict))
        self.get_logger().info(f'===== 등 아치 확인 결과: {verdict} =====  촉각: {touch} | 영상: {vision}')

    def _on_palpation_start(self, _msg):
        self._planner.start()
        self._plan_pub.publish(Float64MultiArray(data=self._planner.message()))
        self.get_logger().info('[촉진 계획] 관찰 시작 - 사람이 화면에 다 들어오게 두십시오(인식 자세)')

    def _on_camera_info(self, msg: CameraInfo):
        self._intrinsics = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_aux_camera_info(self, msg: CameraInfo):
        self._aux_intrinsics = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_aux_image(self, msg: Image):
        """보조 카메라 프레임을 NLF 입력 슬롯에만 넣는다(화면에는 안 그린다).

        주 카메라가 사람을 못 잡는 구간을 메우는 것이 목적이다. 슬롯은 한 칸
        짜리라 두 카메라가 번갈아 덮어쓰는데, 그래도 되는 이유는 결과가 둘 다
        월드 좌표계 관절이고 계획은 그걸 시간축으로만 쌓기 때문이다.
        """
        frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self._publish_person_motion(frame, msg.header.stamp)

        # 오버레이를 못 그리는 경로(TF 실패 등)에서만 원본을 화면에 낸다. 예전엔 원본을
        # 먼저 걸고 TF 조회(10~200ms) 뒤 오버레이로 덮어서, 그 사이 화면 루프가 원본을 집어
        # 정답·NLF 관절이 매 프레임 깜빡였다.
        def show_raw():
            with self._display_lock:
                self._aux_display_frame = frame.copy()

        self._aux_frames += 1   # 진단 줄이 2초마다 0으로 되돌리는 창 단위 계수다
        if not self._aux_seen:
            self._aux_seen = True
            self.get_logger().info(f"보조 카메라 첫 프레임 도착 ('{self._aux_camera_frame}')")

        if self._mode != 'nlf':
            show_raw()
            return
        if self._aux_intrinsics is None:
            self.get_logger().warn('보조 카메라 camera_info 대기 중',
                                   throttle_duration_sec=10.0)
            show_raw()
            return
        try:
            world_to_camera = self._lookup_world_to_camera_frame(
                self._aux_camera_frame, msg.header.stamp)
        except tf2_ros.TransformException as error:
            self.get_logger().warn(f'보조 카메라 TF 없음({self._aux_camera_frame}): {error}',
                                   throttle_duration_sec=10.0)
            show_raw()
            return
        with self._nlf_lock:
            self._nlf_input_aux = (frame, msg.header.stamp,
                                   self._aux_intrinsics, world_to_camera, '허스키')

        # 오버레이는 NLF 입력을 넣은 뒤 사본에 그린다. 주 화면과 같은 이유로
        # 원본을 그린 뒤 넘기면 네트워크가 자기 답을 입력으로 받는다.
        overlay = frame.copy()
        self._draw_groundtruth(overlay, self._aux_intrinsics, world_to_camera)
        self._draw_nlf(overlay, None, world_to_camera, self._aux_intrinsics)
        with self._display_lock:
            self._aux_display_frame = overlay

    def _publish_person_motion(self, frame, stamp):
        """화면 위쪽 영역(가로 40~100%, 세로 0~50%)의 프레임 간 평균 밝기 변화 / 시간 [1/s]."""
        h, w = frame.shape[:2]
        roi = cv2.cvtColor(frame[: h // 2, int(0.4 * w):], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(roi, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        t = stamp.sec + stamp.nanosec * 1e-9
        prev = self._motion_prev
        self._motion_prev = (small, t)
        if prev is None or not (0.0 < t - prev[1] < 0.5):
            return
        self._motion_pub.publish(Float32(data=float(np.mean(np.abs(small - prev[0])) / (t - prev[1]))))

    def _lookup_world_to_camera(self, stamp):
        """이미지 스탬프 시점의 월드 -> 카메라 광학 프레임 (4,4).

        정확한 시각의 보간값을 먼저 노리는 이유는 이미지와 카메라 포즈가
        어긋난 만큼이 곧 NLF 탓으로 오독될 오차이기 때문이다. 실패하면 최신
        TF 로 대체한다 - 어긋남은 TF 한 주기(8ms)뿐이고, 그동안 카메라가 움직인
        거리는 팔 속도 기준 1mm 안쪽이다.

        기다리지 않는다. 예전에는 timeout=0.1s 를 줬는데, 이 조회는 기다려도
        절대 성공하지 않는다: 이미지 스탬프는 mjData 의 시뮬 시각을 그대로 찍은
        것이라 언제나 최신이고, TF 스탬프는 /clock 을 받아 재구성한 node_->now()
        라 늘 조금 뒤처진다. 즉 이미지는 항상 TF 보다 미래이고 tf2 는 매번
        "extrapolation into the future" 로 거부한다. 그 사이 can_transform 은
        20ms 씩 자면서 시간초과까지 버틴다(tf2_ros/buffer.py).

        그 대기가 영상 콜백을 통째로 붙잡았다 - 실측 콜백 250~1150ms 중
        TF 가 80~1072ms 였고, 화면이 초당 1~2장으로 떨어져 팔보다 0.6~1.2초
        밀렸다. 같은 시간에 렌더 루프는 60.0Hz 를 내고 있었다.
        """
        return self._lookup_world_to_camera_frame(self._camera_frame, stamp)

    def _lookup_world_to_camera_frame(self, camera_frame, stamp):
        """위와 같되 카메라 프레임을 골라서 조회한다(보조 카메라용)."""
        tf_start = time.perf_counter()
        try:
            transform = self._tf_buffer.lookup_transform(
                camera_frame, _WORLD_FRAME, Time.from_msg(stamp))
        except tf2_ros.TransformException:
            transform = self._tf_buffer.lookup_transform(
                camera_frame, _WORLD_FRAME, Time())
            self.get_logger().info('카메라 TF: 스탬프 조회 실패로 최신 값을 썼다',
                                   throttle_duration_sec=30.0)
        self._diag_tf += time.perf_counter() - tf_start
        t = transform.transform.translation
        q = transform.transform.rotation
        return camera_projection.transform_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    def save_placement(self):
        """지금 마네킹이 있는 자리를 config/mannequin_placement.json에 적는다.

        MuJoCo 창의 Ctrl+드래그는 구워진 배치 위에 얹히는 mocap 오프셋일 뿐이라
        런치를 다시 하면 사라진다. 여기서 적어두고 생성기를 다시 돌려야 메시에
        구워진다 - 그래서 저장 후에 그 명령을 같이 찍어준다.

        회전은 적지 않는다. 설정 파일과 생성기 어느 쪽에도 마네킹을 돌리는
        인자가 없어서, 적어봐야 다음 생성 때 조용히 버려진다. 돌린 채로
        저장하면 그 사실을 경고로 남긴다.
        회전이 필요해지면 생성기에 yaw 인자를 넣고 여기서 같이 쓴다.
        """
        matrix = self._mannequin_transform()
        if matrix is None:
            self.get_logger().warn(
                'world -> smplx_mannequin TF가 없어 저장하지 못했습니다. '
                '시뮬레이터가 떠 있고 마네킹이 있는 씬인지 확인하십시오.')
            return

        path = os.path.join(_find_pkg_subdir('config'), 'mannequin_placement.json')
        try:
            with open(path) as fh:
                placement = json.load(fh)
        except (OSError, ValueError) as exc:
            self.get_logger().error(f'배치 파일을 읽지 못했습니다: {path} ({exc})')
            return

        entry = placement.setdefault(self._posture, {})
        before = (entry.get('x'), entry.get('y'))
        entry['x'] = round(float(entry.get('x', 0.0)) + float(matrix[0, 3]), 4)
        entry['y'] = round(float(entry.get('y', 0.0)) + float(matrix[1, 3]), 4)

        # 회전 성분이 항등에서 벗어났는지. 대각합 3이 항등이다.
        if abs(float(np.trace(matrix[:3, :3])) - 3.0) > 1e-6:
            self.get_logger().warn(
                '마네킹을 회전시킨 상태입니다. 생성기에 회전 인자가 없어 '
                '이동만 저장했습니다.')
        if abs(float(matrix[2, 3])) > 1e-6:
            self.get_logger().warn(
                'z 방향으로도 옮겼지만 생성기가 바닥에 붙이므로 z는 버립니다.')

        try:
            with open(path, 'w') as fh:
                json.dump(placement, fh, indent=2, ensure_ascii=False)
                fh.write('\n')
        except OSError as exc:
            self.get_logger().error(f'배치 파일을 쓰지 못했습니다: {path} ({exc})')
            return

        self.get_logger().info(
            f"[{self._posture}] 배치 저장: x {before[0]} -> {entry['x']}, "
            f"y {before[1]} -> {entry['y']}  ({path})\n"
            '        메시에 구우려면: python3 utility/make_smplx_mannequin.py'
            + ('' if self._posture == 'stand' else f' --posture {self._posture}'))

    def _mannequin_transform(self):
        """world -> smplx_mannequin 4x4. TF가 없으면 None.

        마네킹은 mocap body라 MuJoCo 창에서 Ctrl+드래그로 옮길 수 있고, 그러면
        생성기가 구워둔 정답 관절 좌표가 그만큼 낡는다. 정답 좌표는 body가
        원점에 있을 때의 월드 좌표 = 곧 body 로컬 좌표이므로, 이 변환을 그대로
        곱하면 지금 위치가 나온다. 안 옮겼으면 항등이라 아무것도 안 바뀐다.

        시각 인자를 안 주고 최신 TF를 쓴다. 카메라와 달리 마네킹은 사람이 끌 때
        말고는 정지해 있어서 33ms 지연이 오차에 실리지 않고, 여기서 이미지
        시각을 요구하면 드래그 직후 한동안 조회가 실패해 정답이 통째로 사라진다.
        """
        try:
            tf = self._tf_buffer.lookup_transform(
                _WORLD_FRAME, _MANNEQUIN_FRAME, Time()).transform
        except tf2_ros.TransformException:
            return None
        t, q = tf.translation, tf.rotation
        return camera_projection.transform_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    def groundtruth_world(self):
        """지금 이 순간의 정답 관절 월드 좌표. 마네킹을 옮겼으면 따라간다.

        정답을 읽는 곳이 역투영과 오차 계산 두 군데인데, 한쪽만 보정하면 화면과
        숫자가 조용히 어긋난다. 그래서 둘 다 이 함수를 지난다.
        """
        if self._groundtruth is None:
            return self._groundtruth_from_tf()
        matrix = self._mannequin_transform()
        if matrix is None:
            return self._groundtruth
        return {name: (matrix[:3, :3] @ np.asarray(point) + matrix[:3, 3])
                for name, point in self._groundtruth.items()}

    def _groundtruth_from_tf(self):
        """정답 관절을 TF에서 읽는다. 구워둔 파일이 없을 때 쓴다.

        운동 씬의 몸은 관절이 달려 매 스텝 움직이므로, 자세가 고정이라야
        성립하는 정답 JSON을 애초에 구울 수 없다. 대신 camera_pose_plugin이
        시뮬레이터가 이미 FK로 갖고 있는 body 원점을 관절마다 TF로 낸다.

        예전에는 하나라도 빠지면 통째로 포기했다. 사슬이 끊긴 그림과 "TF가 아직
        안 온 관절"을 구분하려던 것인데, 실제로는 한 관절이 잠깐 빠질 때마다
        골격 전체가 사라져 화면이 깜빡였다. 지금은 읽힌 것만 돌려주고, 절반도
        못 읽었을 때만 포기한다.
        """
        joints = {}
        for name in pose_error.JOINT_NAMES:
            try:
                tf = self._tf_buffer.lookup_transform(
                    _WORLD_FRAME, _JOINT_FRAME_PREFIX + name, Time()).transform
            except tf2_ros.TransformException:
                continue
            joints[name] = np.array(
                [tf.translation.x, tf.translation.y, tf.translation.z])
        if len(joints) < len(pose_error.JOINT_NAMES) // 2:
            return None
        return joints

    def _draw_reason(self, frame, reason):
        """정답이 안 그려진 사유를 화면 아래에 적는다.

        사유를 반환만 하고 버리던 자리다. 화면에 아무것도 없을 때 원인이
        정답 파일인지, camera_info인지, TF인지, 그냥 카메라가 딴 데를 보는
        것인지 구분할 방법이 없었다.
        """
        if not reason:
            return
        # 사유가 영문인 이유: cv2의 Hershey 폰트에 한글 글리프가 없어서
        # 한글로 적으면 화면에 물음표만 찍힌다.
        cv2.putText(frame, f'no groundtruth: {reason}',
                    (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1, cv2.LINE_AA)

    def _draw_groundtruth(self, frame, intrinsics=None, world_to_camera=None):
        """정답 관절을 역투영해 그린다. 안 그려졌으면 사유를 반환한다.

        intrinsics/world_to_camera 를 주면 그 카메라 기준으로 그린다(보조 화면).
        안 주면 주 카메라 것을 쓰고 TF 도 여기서 조회한다.
        """
        groundtruth = self.groundtruth_world()
        if groundtruth is None:
            return 'no groundtruth file, no joint TF'
        if intrinsics is None:
            intrinsics = self._intrinsics
        if intrinsics is None:
            return 'waiting for camera_info'
        if world_to_camera is not None:
            return self._draw_groundtruth_points(frame, groundtruth,
                                                 world_to_camera, intrinsics)
        try:
            world_to_camera = self._lookup_world_to_camera(self._stamp)
        except tf2_ros.TransformException as error:
            # 예외 문자열을 자르면 tf2가 알려주는 시각 정보가 사라지므로
            # 간격을 직접 재서 함께 남긴다.
            gap_ms = tf_gap_ms(self._tf_buffer, self._camera_frame, _WORLD_FRAME, self._stamp)
            self.get_logger().warn(
                f'TF 조회 실패 (이미지가 최신 TF보다 {gap_ms:+.1f}ms 앞섬): {error}',
                throttle_duration_sec=30.0)
            return f'no TF ({gap_ms:+.0f}ms)'

        return self._draw_groundtruth_points(frame, groundtruth, world_to_camera, intrinsics)

    def _draw_groundtruth_points(self, frame, groundtruth, world_to_camera, intrinsics):
        """위에서 고른 카메라로 실제 투영해 그리는 부분."""
        names = [name for name in _CHAIN if name in groundtruth]  # noqa: F841 - 순서 고정용
        pixels, in_front = camera_projection.project_to_image(
            np.array([groundtruth[name] for name in names]),
            world_to_camera, intrinsics)

        # 화면 안에 실제로 찍힌 개수를 센다. cv2는 화면 밖 좌표를 조용히
        # 잘라내므로, 세지 않으면 "카메라가 등을 안 보고 있다"와 "정답이
        # 없다"가 똑같이 빈 화면으로 보인다.
        height, width = frame.shape[:2]
        drawn = 0
        previous = None
        for name, (x, y), visible in zip(names, pixels, in_front):
            if not visible or not (np.isfinite(x) and np.isfinite(y)):
                previous = None
                continue
            point = (int(round(x)), int(round(y)))
            if previous is not None:
                cv2.line(frame, previous, point, _CHAIN_COLOR, 2)
            cv2.circle(frame, point, 4, _JOINT_COLOR, -1)
            previous = point
            if 0 <= x < width and 0 <= y < height:
                drawn += 1

        # 사슬 밖 관절(팔다리). NLF 쪽과 같은 이유로 점만 찍는다 - 뼈 연결 없이
        # 선으로 이으면 읽을 수 없는 거미줄이 된다. 색은 척추 정답과 같은 초록이다:
        # 화면에서 갈라야 하는 것은 몸통이냐 팔다리냐가 아니라 정답이냐 추정이냐다.
        limbs = [name for name in groundtruth if name not in _CHAIN]
        if limbs:
            pixels, in_front = camera_projection.project_to_image(
                np.array([groundtruth[name] for name in limbs]),
                world_to_camera, intrinsics)
            for (x, y), visible in zip(pixels, in_front):
                if not visible or not (np.isfinite(x) and np.isfinite(y)):
                    continue
                cv2.circle(frame, (int(round(x)), int(round(y))), 3, _JOINT_COLOR, -1)
                if 0 <= x < width and 0 <= y < height:
                    drawn += 1

        if drawn == 0:
            return 'projected off-screen (camera not aimed at the back)'
        return None

    def _draw_spine_path(self, frame, world_to_camera):
        """발행한 궤적 자체를 그린다. 관절 스켈레톤이 아니라 팔이 따라갈 경로다.

        이게 없으면 화면에는 관절을 이은 꺾은선(주황)밖에 없어서, 실제로 나간
        것이 그 꺾은선인지 곡선인지 보는 사람이 알 방법이 없다. 관절 점이
        아니라 곡선 위 점을 그대로 투영하므로, 곡선이면 곡선으로 보인다.

        점은 찍지 않고 선만 긋는다 - 40점을 다 찍으면 굵은 점선이 되어
        꺾은선과 구별이 안 된다.
        """
        path = self._spine_path_world
        if path is None or world_to_camera is None or self._intrinsics is None:
            return
        pixels, in_front = camera_projection.project_to_image(
            path, world_to_camera, self._intrinsics)
        previous = None
        for (x, y), visible in zip(pixels, in_front):
            if not visible or not (np.isfinite(x) and np.isfinite(y)):
                previous = None
                continue
            point = (int(round(x)), int(round(y)))
            if previous is not None:
                cv2.line(frame, previous, point, _PATH_COLOR, 2)
            previous = point
        # 시작점만 표시한다. 프로브가 처음 닿는 곳이라 시퀀스를 볼 때 제일
        # 먼저 확인하게 되는 점이다.
        start = pixels[0]
        if in_front[0] and np.isfinite(start).all():
            cv2.circle(frame, (int(round(start[0])), int(round(start[1]))),
                       6, _PATH_COLOR, 2)

    @staticmethod
    def _eval_point(p, wall_sec):
        msg = PointStamped()
        msg.header.frame_id = _WORLD_FRAME
        msg.header.stamp.sec = int(wall_sec)
        msg.header.stamp.nanosec = int((wall_sec % 1.0) * 1e9)
        msg.point.x, msg.point.y, msg.point.z = (float(v) for v in p)
        return msg

    def _publish_eval(self):
        """정답 TF 와 계획(지금 시각 값)의 목표 관절을 30Hz 로 낸다."""
        joint = PalpationPlanner.TARGET_JOINT
        wall = time.time()
        try:
            tf = self._tf_buffer.lookup_transform(_WORLD_FRAME, _JOINT_FRAME_PREFIX + joint, Time()).transform
            self._eval_gt_pub.publish(self._eval_point(
                (tf.translation.x, tf.translation.y, tf.translation.z), wall))
        except tf2_ros.TransformException:
            pass
        truth = self._groundtruth_from_tf()
        try:
            self._lumbar_gt_pub.publish(Float32(data=lumbar_angle_deg(truth)))
        except (TypeError, KeyError):
            pass
        p = self._planner
        if p.state == 'ready':
            # 계획은 피부점을 담는다. 관절은 몸통 앞쪽(법선)으로 SKIN_BEHIND_JOINT 만큼 안이다.
            skin, normal = p.evaluate(self.get_clock().now().nanoseconds * 1e-9)
            n = normal / max(np.linalg.norm(normal), 1e-9)
            self._eval_plan_pub.publish(self._eval_point(skin + PalpationPlanner.SKIN_BEHIND_JOINT * n, wall))

    def _plan_jump_rejected(self, result, stamp):
        """직전 채택값에서 너무 멀리 뛴 추정을 계획에서 뺀다.

        가까이서 락온이 깨지면 spine3 가 3.1~3.4m 로 튀거나 NaN 이 나왔다(사람은 2.0m).
        사람이 0.5초 안에 0.5m 를 움직일 수는 없으므로, 그런 값은 추정 실패로 본다.
        """
        joint = result.joints.get('spine3')
        if joint is None:
            return False
        now = stamp.sec + stamp.nanosec * 1e-9
        position = np.asarray(joint, dtype=float)
        if not np.all(np.isfinite(position)):
            return True

        previous, previous_time = self._plan_last_spine3
        if previous is not None and now - previous_time < _PLAN_JUMP_WINDOW_SEC:
            jump = float(np.linalg.norm(position - previous))
            if jump > _PLAN_JUMP_MAX_M:
                self.get_logger().warn(
                    f'계획에서 뺌: spine3 가 {jump:.2f}m 튐 (추정 실패로 본다)',
                    throttle_duration_sec=5.0)
                return True

        self._plan_last_spine3 = (position, now)
        return False

    def _nlf_loop(self):
        """NLF를 전용 스레드에서 돌린다.

        493MB GPU 로드가 수 초 걸리므로 여기서 로드한다. 그동안에도 영상은
        정상 표시된다. 로드에 실패해도 예외를 밖으로 내보내지 않는다 -
        NLF는 부가 계기이고 뷰어가 죽으면 안 된다.
        """
        warm_sec = self._estimator.load()
        self.get_logger().info(f'NLF 상태: {self._estimator.status} (별도 프로세스)')
        if not self._estimator.is_ready:
            return
        self.get_logger().info(self._estimator.detector_status)
        self.get_logger().info(f'NLF 워밍업 끝: {warm_sec:.1f}s')

        while rclpy.ok():
            # 두 카메라를 번갈아 집는다. 한쪽만 먼저 보면 그쪽이 사람을 못 잡는
            # 동안 다른 쪽 프레임이 계속 밀려 나가 추론이 한 대에만 매인다.
            with self._nlf_lock:
                if self._nlf_take_aux and self._nlf_input_aux is not None:
                    pending = self._nlf_input_aux
                    self._nlf_input_aux = None
                    self._nlf_take_aux = False
                elif self._nlf_input is not None:
                    pending = self._nlf_input
                    self._nlf_input = None
                    self._nlf_take_aux = True
                else:
                    pending = self._nlf_input_aux
                    self._nlf_input_aux = None
            if pending is None:
                time.sleep(0.01)
                continue

            frame, stamp, intrinsics, world_to_camera, source = pending
            # 캡처 중에는 전속력으로 돈다 - 표본 10장을 빨리 모아야 하고,
            # 그동안 팔은 서 있어서 화면이 느려져도 상관없다.
            with self._capture_lock:
                capturing = self._capture_left > 0
            if not capturing:
                wait = _NLF_MIN_INTERVAL_SEC - (time.time() - self._nlf_last_run)
                if wait > 0:
                    time.sleep(wait)
            self._nlf_last_run = time.time()

            # 검출+추론은 자식 프로세스가 한다. 캡처 중에만 증강을 올린다.
            try:
                result, box_found = self._estimator.estimate(
                    frame, intrinsics, world_to_camera,
                    num_aug=nlf_estimator.NUM_AUG_CAPTURE if capturing else None)
            except Exception as error:
                self.get_logger().warn(f'NLF 추론 실패: {error}',
                                       throttle_duration_sec=5.0)
                continue
            if result is not None and not self._nlf_seen:
                self._nlf_seen = True
                self.get_logger().info(
                    f'NLF 첫 결과: 관절 {len(result.joints)}개, '
                    f'박스 {box_found or "없음"}')
            elif result is None:
                # estimate() 는 예외를 안에서 잡고 status 에만 남긴 뒤 None 을
                # 준다. 그래서 밖에서는 "주황색이 안 뜬다"만 보이고 사유가 없다.
                self.get_logger().warn(
                    f'NLF 결과 없음: {self._estimator.status} '
                    f'(박스 {box_found or "없음"})',
                    throttle_duration_sec=5.0)
            with self._nlf_lock:
                self._nlf_result = (result, stamp)

            # 평가용: 같은 관절을 NLF 추정과 정답 TF 로 나란히 찍는다. 계획 피부점이
            # 실제 등보다 70cm 앞에 찍히는 원인이 깊이인지 방향인지를 이 한 줄이 가른다.
            # 정답은 여기(계측)에서만 쓴다 - 제어는 비전만 본다.
            if result is not None:
                truth = self.groundtruth_world()
                if truth is not None and 'spine3' in result.joints and 'spine3' in truth:
                    estimate = np.asarray(result.joints['spine3'], dtype=float)
                    reference = np.asarray(truth['spine3'], dtype=float)
                    error = estimate - reference
                    self.get_logger().debug(
                        'NLF 오차(%s) spine3 추정 %s 정답 %s 차이 %s |d| %.3fm'
                        % (source, np.round(estimate, 3), np.round(reference, 3),
                           np.round(error, 3), float(np.linalg.norm(error))),
                        throttle_duration_sec=2.0)
            # 그래프용 NLF 추정: 계획에 들어가는 카메라 것만, 튄 값은 뺀다(2m 튐 하나에 축이 펴져 나머지가 납작했다).
            joint = PalpationPlanner.TARGET_JOINT
            if (result is not None and joint in result.joints
                    and (source == '허스키' or not self._nlf_has_aux)):
                est = np.asarray(result.joints[joint], dtype=float)
                med = np.median(self._eval_recent, axis=0) if len(self._eval_recent) >= 5 else None
                if np.all(np.isfinite(est)) and (med is None or np.linalg.norm(est - med) < PalpationPlanner.FIT_OUTLIER_M):
                    self._eval_recent = (self._eval_recent + [est])[-20:]
                    age = (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds * 1e-9
                    self._eval_est_pub.publish(self._eval_point(est, time.time() - max(age, 0.0)))
            now = stamp.sec + stamp.nanosec * 1e-9
            p = self._planner
            # 오프라인 분석용 NLF 표본 기록. 어떤 신호(피부점 z, 무릎각, 카메라별)로 위상을 재야 하는지
            # 합성 데이터로는 못 가렸다 - 실제 추정을 남긴다. ~/.ros/palp_nlf_samples.npz
            if result is not None:
                names = sorted(result.joints)
                self._nlf_log.append((now, 0 if source == '손목' else 1, 1 if p.state == 'ready' else 0,
                                      np.array([result.joints[n] for n in names], dtype=float).ravel()))
                if len(self._nlf_log) % 20 == 0:
                  try:   # 기록 실패가 NLF 루프를 죽이면 안 된다
                    np.savez(os.path.expanduser('~/.ros/palp_nlf_samples.npz'),
                             t=np.array([r[0] for r in self._nlf_log]),
                             camera=np.array([r[1] for r in self._nlf_log]),   # 0 손목, 1 허스키
                             ready=np.array([r[2] for r in self._nlf_log]),
                             joints=np.array([r[3] for r in self._nlf_log]), names=np.array(names),
                             period=p.period if p.period else np.nan, t0=p.t0 if p.t0 else np.nan)
                  except Exception as error:
                    self.get_logger().warn(f'NLF 표본 기록 실패: {error}', throttle_duration_sec=10.0)

            # 캠 진단 줄에 붙는 NLF 계기
            self._diag_nlf_runs += 1
            self._diag_nlf_none += result is None
            self._diag_nlf_box = f"{source}:{box_found or '없음'}"

            # NLF 가 자세를 못 푼 추정은 계획에서 뺀다. 랫풀다운을 뒤에서 보면 팔을 든 구간 내내 골반이 2.8m 엉뚱한
            # 자리(박스 밖, 깊이 0.47m)로 나왔고 불확실도가 1064mm 였다. 팔을 내린 구간은 오차 0.08m / 224mm(2026-10-19 오프라인).
            # 튐 거르개보다 먼저 거른다 - 고장 출력이 튐 기준점이 되면 정상 추정이 거꾸로 튐으로 빠진다.
            joint = PalpationPlanner.TARGET_JOINT
            unc = result.uncertainties.get(joint, np.inf) if result is not None else None
            if result is not None and not unc <= PalpationPlanner.MAX_UNCERTAINTY_MM:
                self.get_logger().warn(f'계획에서 뺌: {joint} 불확실도 {unc:.0f}mm (NLF 가 자세를 못 풂)',
                                       throttle_duration_sec=2.0)
                result = None

            if result is not None and self._plan_jump_rejected(result, stamp):
                result = None   # 계획만 건너뛴다. 화면의 주황 관절은 그대로 둔다

            # 등 아치: 머신캠 것만 (손목캠은 등에 붙어 몸통을 못 본다)
            if result is not None and (source == '허스키' or not self._nlf_has_aux):
                angle = self._arch.add(stamp.sec + stamp.nanosec * 1e-9, result.joints)
                if angle is not None:
                    self._lumbar_pub.publish(Float32(data=angle))
                    verdict, delta = self._arch.verdict()
                    self._arch_pub.publish(String(data=verdict))
                    # 오프라인 분석용 기록: ~/.ros/arch_log.npz (t, NLF 각, 정답 TF 각, 기준 대비 차이, 판정)
                    try:
                        gt = lumbar_angle_deg(self._groundtruth_from_tf())
                    except (TypeError, KeyError):
                        gt = float('nan')
                    self._arch_log.append((stamp.sec + stamp.nanosec * 1e-9, angle, gt, delta, verdict))
                    if len(self._arch_log) % 10 == 0:
                        try:
                            np.savez(os.path.expanduser('~/.ros/arch_log.npz'),
                                     **{k: np.array(v) for k, v in zip(
                                         ('t', 'nlf', 'gt', 'delta', 'verdict'), zip(*self._arch_log))})
                        except Exception as error:
                            self.get_logger().warn(f'등 아치 기록 실패: {error}', throttle_duration_sec=10.0)
                    if verdict != self._arch_last:
                        self._arch_last = verdict
                        self.get_logger().debug(f'[등 아치] {verdict} (기준 대비 {delta:+.1f}도, '
                                               f'기준 {self._arch.baseline if self._arch.baseline is not None else float("nan"):.1f}도)')

            if result is not None:
                was = self._planner.state
                try:
                    # 손목캠 추정은 위상과 상관이 없다(절대 높이 -0.08). 보조(허스키)캠이 있으면 그것만 쓴다.
                    plan = (self._planner.add(stamp.sec + stamp.nanosec * 1e-9, result.joints)
                            if source == '허스키' or not self._nlf_has_aux else None)
                except Exception as error:   # 계획이 실패해도 뷰어는 계속 돈다
                    self.get_logger().warn(f'[촉진 계획] 갱신 실패: {error}', throttle_duration_sec=5.0)
                    plan = None
                if plan is not None:
                    self._plan_pub.publish(Float64MultiArray(data=plan))
                    if was != 'ready':
                        p = self._planner
                        top, _ = p.evaluate(p.t0)
                        self.get_logger().info(
                            f'[촉진 계획] 준비(정지 목표): 피부점 {np.round(top, 3).tolist()}, '
                            f'왼 어깨 {np.round(p.shoulders[:3], 3).tolist()}, 오른 어깨 {np.round(p.shoulders[3:], 3).tolist()}, '
                            f'표본 {len(p._samples)}개')

            done = None
            with self._capture_lock:
                # estimate()는 모델이 없거나 추론이 비면 None을 준다. 그걸
                # 표본에 넣으면 평균 단계에서 터진다 - 세지 않고 넘긴다.
                if self._capture_left > 0 and result is not None:
                    self._capture_samples.append(
                        (result, world_to_camera, frame.shape[1], frame.shape[0]))
                    self._capture_left -= 1
                    if len(self._capture_samples) % 10 == 0:
                        self.get_logger().info(
                            f'  캡처 {len(self._capture_samples)}/{self._capture_frames}')
                    if self._capture_left == 0:
                        done, self._capture_samples = self._capture_samples, []
            if done is not None:
                try:
                    self._finish_capture(done)
                except Exception as error:   # 캡처가 실패해도 뷰어는 계속 돈다
                    self.get_logger().error(
                        f'척추 궤적 저장 실패: {error}\n'
                        '  NLF가 척추 관절(neck/spine3/spine2/spine1/pelvis)을 '
                        '충분히 잡지 못했습니다. 카메라가 등을 보고 있는지 확인하십시오.')

    def start_capture(self, _retry: bool = False):
        """척추 궤적 스냅샷을 시작한다. NLF 워커가 프레임을 모으면 저장된다."""
        if self._estimator is None:
            self.get_logger().error(
                'NLF 모드가 아니라 캡처할 수 없습니다. '
                '뷰어를 --mode nlf 로 다시 띄우십시오.')
            return
        with self._capture_lock:
            if self._capture_left > 0:
                return
            if not _retry:
                self._capture_retries = _CAPTURE_RETRIES
            self._capture_left = self._capture_frames
            self._capture_samples = []
        self.get_logger().info(
            f'척추 궤적 캡처 시작 - {self._capture_frames}프레임. 팔을 움직이지 마십시오.')

    def _finish_capture(self, samples):
        """모은 표본을 평균내 궤적을 만들고, 못 믿을 관절은 버린다.

        NLF는 프레임 전체를 사람 박스로 받으므로(whole_image_box) "사람이 없다"
        거나 "여기까지밖에 못 봤다"고 말하지 못한다. 빈 화면에도 척추를 하나
        만들어내고, 등 일부만 보이는 근접 촬영에서도 목부터 골반까지 전부
        채워 넣는다. 그 판단을 여기서 대신 한다.

        두 가지로 거른다.

        되쏘기: 추정 관절을 그 프레임의 카메라로 다시 투영해 화면 밖이면
        버린다. 화면 밖 관절은 관측된 것이 아니라 바디 모델이 외삽한 것이다.
        근접해서 등 일부만 보이는 경우가 정확히 이걸로 잘린다.

        불확실도: NLF가 스스로 내는 값(mm)이 문턱을 넘으면 버린다. 빈 화면처럼
        아무 근거가 없을 때 커진다.

        살아남은 관절이 둘 미만이면 궤적을 만들지 않고 빈 메시지를 보낸다 -
        시퀀스가 기다리다 타임아웃하는 것보다 즉시 사유를 아는 편이 낫다.
        """
        # 목에서 골반으로 - 프로브가 쓸어내리는 방향이다.
        order = tuple(reversed(nlf_estimator.SPINE_CHAIN))[1:]
        results = [s[0] for s in samples]
        world_to_camera = samples[-1][1]
        width, height = samples[-1][2], samples[-1][3]

        # 역투영과 같은 보정을 거친 정답을 쓴다. 한쪽만 옮겨진 정답을 보면
        # 화면의 초록 점과 아래 오차 숫자가 서로 다른 것을 가리키게 된다.
        groundtruth = self.groundtruth_world()

        # 관절별 (좌우, 세로, 법선) 성분. 스칼라 오차만 보면 힘 루프가 흡수할
        # 수 있는 오차인지 판단할 수 없다 - pose_error.axis_error_mm 참고.
        axis_mm = {}

        rows = []
        for name in order:
            pts = [r.joints[name] for r in results if name in r.joints]
            if len(pts) < len(results) // 2:
                rows.append((name, None, 0.0, float('nan'), float('nan'), '표본 부족'))
                continue
            arr = np.asarray(pts, dtype=np.float64)
            mean = arr.mean(axis=0)
            jitter_mm = float(np.linalg.norm(arr - mean, axis=1).mean() * 1000.0)
            unc = [r.uncertainties.get(name) for r in results if name in r.uncertainties]
            unc_mm = float(np.mean(unc)) if unc else float('nan')
            gt_mm = float('nan')
            if groundtruth and name in groundtruth:
                gt_mm = float(np.linalg.norm(mean - np.asarray(groundtruth[name])) * 1000.0)
                if self._posture in pose_error.POSTURE_AXES:
                    axis_mm.update(pose_error.axis_error_mm(
                        {name: mean}, groundtruth, self._posture))

            reason = ''
            if self._intrinsics is not None and world_to_camera is not None:
                pixels, in_front = camera_projection.project_to_image(
                    mean.reshape(1, 3), world_to_camera, self._intrinsics)
                x, y = pixels[0]
                if not in_front[0] or not (np.isfinite(x) and np.isfinite(y)):
                    reason = '카메라 뒤/투영 불가'
                elif not (0 <= x < width and 0 <= y < height):
                    reason = f'화면 밖 ({x:.0f},{y:.0f})'
            if not reason and np.isfinite(unc_mm) and unc_mm > self._max_uncertainty_mm:
                reason = f'불확실도 {unc_mm:.0f} > {self._max_uncertainty_mm:.0f}mm'
            rows.append((name, mean, jitter_mm, unc_mm, gt_mm, reason))

        for name, mean, jit, unc, gt, reason in rows:
            self._logger_row(name, mean, jit, unc, gt, reason, axis_mm.get(name))

        # 살아남은 관절 중 체인에서 끊기지 않고 이어지는 가장 긴 구간만 쓴다.
        # 중간이 비면 그 사이를 직선으로 이어 몸 안이나 밖을 가로지르게 된다.
        best, run = [], []
        for name, mean, jit, unc, gt, reason in rows:
            if mean is not None and not reason:
                run.append((name, mean))
            else:
                if len(run) > len(best):
                    best = run
                run = []
        if len(run) > len(best):
            best = run

        if len(best) < 2:
            # 처음 한 번은 거의 항상 여기로 떨어진다. 팔이 LOOK에 선 직후의 추정은
            # 불확실도가 87~115mm로 문턱(80mm)을 넘고, 몇 초 뒤 같은 자리에서 다시
            # 찍으면 내려간다(실측 2026-08-10). 문턱을 올리지는 않는다 - 버려진
            # 추정들은 정답에서 z로 180~220mm 어긋나 있었다.
            # 왜 그 몇 초가 필요한지는 아직 모른다. 원인이 잡히면
            # 재시도가 아니라 그 조건을 기다리는 게 맞다.
            if self._capture_retries > 0:
                self._capture_retries -= 1
                self.get_logger().warn(
                    f'쓸 만한 척추 관절이 {len(best)}개뿐이라 다시 찍습니다 '
                    f'(재시도 {_CAPTURE_RETRIES - self._capture_retries}/'
                    f'{_CAPTURE_RETRIES}).')
                self.start_capture(_retry=True)
                return
            self._spine_pub.publish(Float64MultiArray())   # 빈 메시지 = 캡처 실패
            self.get_logger().error(
                f'쓸 만한 척추 관절이 {len(best)}개뿐이라 궤적을 만들지 않았습니다 '
                f'({_CAPTURE_RETRIES}번 다시 찍어도 같습니다). '
                '카메라가 등을 충분히 보고 있는지 확인하십시오.')
            return

        os.makedirs(os.path.dirname(os.path.abspath(self._capture_path)), exist_ok=True)
        with open(self._capture_path, 'w', encoding='utf-8') as handle:
            handle.write('# 척추 궤적 스냅샷 (월드 좌표, 미터). 위 -> 아래 순서.\n')
            handle.write(f'# NLF {len(results)}프레임 평균. 마네킹이 정지 상태일 때만 유효.\n')
            handle.write('# 화면 밖으로 투영되거나 불확실도가 큰 관절은 제외했다.\n')
            for name, mean in best:
                handle.write(f'{name} {mean[0]:.6f} {mean[1]:.6f} {mean[2]:.6f}\n')

        path = smooth_path([mean for _name, mean in best])
        # 화면에 그릴 것도 이 배열 하나를 그대로 쓴다. 그리기용으로 따로
        # 만들면 언젠가 발행한 것과 보이는 것이 갈린다.
        self._spine_path_world = path
        msg = Float64MultiArray()
        msg.data.extend(float(v) for v in path.reshape(-1))
        self._spine_pub.publish(msg)
        self.get_logger().info(
            f'척추 궤적 관절 {len(best)}개 -> 곡선 {len(path)}점 발행 '
            f'({" -> ".join(n for n, _ in best)}): {self._capture_path}')

    def _logger_row(self, name, mean, jit, unc, gt, reason, axis=None):
        """캡처 한 줄. 버려진 관절도 사유와 함께 남긴다.

        정답오차는 축을 쪼개서도 적는다. 촉진에서 법선 성분은 힘 루프가
        흡수하지만 좌우 성분은 궤적이 척추를 벗어난 것이라 흡수되지 않는다.
        """
        head = f'  {name:8s}'
        if mean is None:
            self.get_logger().warn(f'{head} 버림 - {reason}')
            return
        split = ''
        if axis is not None:
            split = '  ' + ' '.join(
                f'{label}{value:+6.1f}'
                for label, value in zip(pose_error.AXIS_LABELS, axis))
        body = (f' xyz=({mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f})  '
                f'산포 {jit:5.1f}mm  불확실도 {unc:6.1f}mm  정답오차 {gt:6.1f}mm'
                f'{split}')
        if reason:
            self.get_logger().warn(f'{head}{body}  <- 버림: {reason}')
        else:
            self.get_logger().info(f'{head}{body}')

    def _lookup_nlf_pose(self):
        """NLF에 필요한 카메라 자세를 조회한다.

        성공하면 (None, world_to_camera), 실패하면 (사유 문자열, None)을
        돌려준다. 제출(_submit_nlf_frame)과 그리기(_draw_nlf) 양쪽이 같은
        조회 결과를 나눠 써야 하므로 한 곳에 모아둔다 - 두 번 조회하면
        TF 대기 시간이 콜백당 최대 두 배로 늘어난다.
        """
        if self._intrinsics is None:
            return 'camera_info 대기 중', None
        try:
            world_to_camera = self._lookup_world_to_camera(self._stamp)
        except tf2_ros.TransformException:
            return 'TF 없음', None
        return None, world_to_camera

    def _person_box(self, frame, world_to_camera):
        """정답 관절을 투영해 만든 사람 박스 (x1, y1, x2, y2). 못 만들면 None.

        NLF 에 프레임 전체를 주면 안 되는 이유: 네트워크는 이 박스로 사람의
        크기를 가늠해 절대 깊이를 잡는다. 사람이 화면의 26%인 판다허스키 인식
        자세에서 실측하면 전체 프레임은 평균오차 2184mm / 불확실도 1904mm 였고,
        맞는 박스는 152mm / 398mm 였다. gen3 씬은 사람이 화면을 채워서 전체
        프레임으로도 문제가 없었던 것뿐이다.

        박스를 정사각으로 만드는 것이 핵심이다. NLF 는 박스를 정사각 크롭으로
        바꿔 넣는데, 세로로 길쭉한 박스(팔 내린 사람은 1:3 이 된다)를 주면 그
        변환에서 스케일이 깨져 추정이 통째로 어긋난다. 같은 프레임 실측:

            타이트 106x332  -> 2D 644px, 3D 2094mm, 불확실도 1502mm
            정사각 321x321  -> 2D 2.0px, 3D  131mm, 불확실도   92mm

        시뮬레이터라 정답 관절이 있으니 그걸로 박스를 만든다. 실기로 가면 이
        자리에 사람 검출기가 들어와야 하고, 그때도 정사각으로 넓혀서 넘겨야 한다.
        """
        groundtruth = self.groundtruth_world()
        if groundtruth is None or self._intrinsics is None or world_to_camera is None:
            return None
        points = np.array(list(groundtruth.values()))
        if len(points) == 0:
            return None
        pixels, in_front = camera_projection.project_to_image(
            points, world_to_camera, self._intrinsics)
        pixels = np.asarray(pixels)[np.asarray(in_front)]
        if len(pixels) < 4:
            return None
        height, width = frame.shape[:2]
        x1, y1 = pixels.min(axis=0)
        x2, y2 = pixels.max(axis=0)
        # 긴 변에 맞춘 정사각. 1.2배는 여유분이다 - 관절점은 표면이 아니라 뼈
        # 위치라 몸 두께만큼은 넓혀야 한다. 프레임 밖으로 나가도 자르지 않는다.
        # 잘라서 다시 길쭉해지면 위에 적은 실패 모드로 되돌아간다.
        half = max(x2 - x1, y2 - y1) * 0.6
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if half < 20:
            return None
        return (cx - half, cy - half, cx + half, cy + half)

    def _submit_nlf_frame(self, frame, world_to_camera):
        """원본 프레임을 NLF 워커 입력 슬롯에 넣는다.

        반드시 그 어떤 그리기보다도 먼저 호출해야 한다. NLF의 목적은 척추
        사슬(pelvis~head)의 자세를 추정하는 것인데, 정답/추정 오버레이를
        그린 뒤의 프레임을 넘기면 네트워크가 자신이 추정해야 할 답을 바로
        그 관절 위에 그려진 채로 입력받게 되어 추정치 전체가 오염된다.
        이 함수가 호출되는 시점 - _on_image에서 그리기가 시작되기 전 -
        이 정확성의 핵심이다. 이 순서를 절대 바꾸지 말 것.

        frame을 복사해서 슬롯에 넣는 이유도 같은 문제의 연장이다: 이 뒤
        _on_image가 같은 배열에 계속 덧그리므로, 복사하지 않으면 워커
        스레드가 아직 읽기 전에 오버레이 픽셀이 섞여 들어갈 수 있다.
        """
        # 보조캠이 있으면 손목 프레임은 NLF 에 넣지 않는다 - 손목캠 추정은 위상에 쓸모가 없고(상관 -0.08),
        # 번갈아 돌리면 허스키 표본이 반으로 준다(NLF 결과 초당 ~0.5개). 척추 캡처는 손목캠 기능이라 예외.
        if self._nlf_has_aux and self._capture_left == 0:
            return
        with self._nlf_lock:
            # 밀린 프레임은 버린다. 최신 한 장만 처리한다.
            # 마지막 항목은 출처다 - 두 카메라의 추정이 얼마나 다른지 보려면
            # 결과마다 어느 쪽이 만든 것인지 남아야 한다.
            self._nlf_input = (frame.copy(), self._stamp, self._intrinsics,
                               world_to_camera, '손목')

    def _draw_nlf(self, frame, pose_status, world_to_camera, intrinsics=None):
        """최신 추정 결과를 그린다. (제출은 호출자가 이미 끝냈다.)

        상태 문구는 화면에 올리지 않는다. TF 대기나 검출 실패는 그릴 것이
        없다는 뜻일 뿐이고, 영상 위에 글자를 얹으면 정작 봐야 할 스켈레톤을
        가린다. 진짜 실패는 캡처 단계에서 로그로 나온다.
        """
        if pose_status is not None:
            return

        # intrinsics 를 안 주면 주 카메라다. 보조 카메라는 자기 K 를 넘겨 같은
        # 월드 좌표 관절을 자기 화면에 투영한다.
        primary = intrinsics is None
        if primary:
            intrinsics = self._intrinsics
        if intrinsics is None:
            return

        with self._nlf_lock:
            snapshot = self._nlf_result

        if not self._estimator.is_ready or snapshot is None:
            return
        result, _stamp = snapshot
        if result is None:
            return

        names = [name for name in _CHAIN if name in result.joints]
        pixels, in_front = camera_projection.project_to_image(
            np.array([result.joints[name] for name in names]),
            world_to_camera, intrinsics)
        height, width = frame.shape[:2]
        if primary:   # 진단 계수는 주 화면 기준으로만 센다
            self._diag_nlf_drawn = int(sum(
                1 for (x, y), visible in zip(pixels, in_front)
                if visible and 0 <= x < width and 0 <= y < height))
        previous = None
        for (x, y), visible in zip(pixels, in_front):
            if not visible or not (np.isfinite(x) and np.isfinite(y)):
                previous = None
                continue
            point = (int(round(x)), int(round(y)))
            if previous is not None:
                cv2.line(frame, previous, point, _PRED_COLOR, 2)
            cv2.circle(frame, point, 4, _PRED_COLOR, -1)
            previous = point

        # 사슬 밖 관절(팔다리). 운동 종류 판별이 보는 것들이고, 화면에 안 나오면
        # 추정이 되고 있는지 확인할 방법이 없다. 점만 찍는다 - 뼈 연결 없이
        # 선으로 이으면 읽을 수 없는 거미줄이 된다.
        limbs = [name for name in result.joints if name not in _CHAIN]
        if not limbs:
            return
        pixels, in_front = camera_projection.project_to_image(
            np.array([result.joints[name] for name in limbs]),
            world_to_camera, intrinsics)
        for (x, y), visible in zip(pixels, in_front):
            if visible and np.isfinite(x) and np.isfinite(y):
                cv2.circle(frame, (int(round(x)), int(round(y))), 3, _LIMB_COLOR, -1)

    def _on_image(self, msg: Image):
        """주석까지 그린 프레임을 슬롯에 넣는다. 화면 출력은 하지 않는다.

        이 콜백은 MultiThreadedExecutor의 워커 스레드에서 돈다. OpenCV의
        GUI(Qt 백엔드)는 창을 만든 스레드에서만 제대로 동작하므로 여기서
        imshow/waitKey를 부르면 창이 아예 뜨지 않는다 - 예외도 안 나고
        Qt 경고만 남아서 원인을 찾기 어렵다. 출력은 main()이 맡는다.
        """
        cb_start = time.perf_counter()
        if self._diag_prev_arrival is not None:
            self._diag_gap += cb_start - self._diag_prev_arrival
        self._diag_prev_arrival = cb_start
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._diag_prev_stamp is not None:
            self._diag_stamp_gap += stamp_sec - self._diag_prev_stamp
        self._diag_prev_stamp = stamp_sec

        frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self._stamp = msg.header.stamp

        nlf_pose_status, world_to_camera = None, None
        if self._mode == 'nlf':
            nlf_pose_status, world_to_camera = self._lookup_nlf_pose()
            if nlf_pose_status is None:
                # frame이 아직 카메라가 준 그대로인 지금, 그리기가 시작되기
                # 전에 제출한다. _submit_nlf_frame의 docstring 참고 - 이 뒤에
                # 순서를 바꾸면 NLF가 정답 오버레이를 입력으로 받게 된다.
                self._submit_nlf_frame(frame, world_to_camera)

        if self._mode == 'groundtruth':
            self._draw_reason(frame, self._draw_groundtruth(frame))
        elif self._mode == 'nlf':
            # 정답도 함께 그린다. 두 스켈레톤이 얼마나 벌어지는지 보는 것이
            # 숫자보다 빠르다.
            self._draw_reason(frame, self._draw_groundtruth(frame))
            self._draw_nlf(frame, nlf_pose_status, world_to_camera)
            # 마지막. 실제로 팔이 따라갈 경로라 다른 선에 가리면 안 된다.
            self._draw_spine_path(frame, world_to_camera)

        with self._display_lock:
            # 한 칸짜리 슬롯. 밀린 프레임은 버린다.
            self._display_frame = frame

        self._diag_cb += time.perf_counter() - cb_start
        self._diag_n += 1
        now = time.time()
        if now - self._diag_last_report >= 2.0:
            n = self._diag_n
            self.get_logger().debug(
                '캠 진단: 수신 %.1fHz, 콜백 %.0fms(TF %.0fms), 도착간격 %.0fms, '
                '스탬프간격 %.1fms | NLF %d회(None %d, 박스 %s), 주황 화면안 %d점'
                ', 보조프레임 %d장'
                % (n / (now - self._diag_last_report),
                   self._diag_cb / n * 1e3,
                   self._diag_tf / n * 1e3,
                   self._diag_gap / max(n - 1, 1) * 1e3,
                   self._diag_stamp_gap / max(n - 1, 1) * 1e3,
                   self._diag_nlf_runs, self._diag_nlf_none,
                   self._diag_nlf_box, self._diag_nlf_drawn,
                   self._aux_frames))
            self._aux_frames = 0
            self._diag_nlf_runs = self._diag_nlf_none = 0
            self._diag_nlf_drawn = -1
            self._diag_n = 0
            self._diag_cb = self._diag_gap = self._diag_stamp_gap = 0.0
            self._diag_tf = 0.0
            self._diag_last_report = now

    def take_aux_display_frame(self):
        """보조 카메라의 최신 프레임을 꺼낸다(꺼내면 슬롯은 빈다)."""
        with self._display_lock:
            frame = self._aux_display_frame
            self._aux_display_frame = None
        return frame

    def take_display_frame(self):
        """표시할 프레임을 꺼낸다. 새 프레임이 없으면 None."""
        with self._display_lock:
            frame = self._display_frame
            self._display_frame = None
        return frame


def _fit(img, w, h):
    """비율을 지켜 w x h 칸 가운데에 넣는다. 아직 안 온 그림은 검은 칸."""
    cell = np.zeros((h, w, 3), np.uint8)
    if img is None:
        return cell
    s = min(w / img.shape[1], h / img.shape[0])
    iw, ih = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
    x0, y0 = (w - iw) // 2, (h - ih) // 2
    cell[y0:y0 + ih, x0:x0 + iw] = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
    return cell


def _compose(left, right, bottom, w, h):
    """위: 두 카메라 반반, 아래: 패널. 창 크기 그대로 그려 늘어나 보이지 않게 한다."""
    top_h = int(w / 2 * 480 / 848)   # 카메라 848x480 비율
    top = np.hstack([_fit(left, w // 2, top_h), _fit(right, w - w // 2, top_h)])
    return np.vstack([top, _fit(bottom, w, h - top_h)])


def _compose4(tl, tr, bl, br, w, h):
    """4분할: 위 두 카메라, 아래 왼/오른 패드 히트맵 (OpenArm 양팔, 2026-12-01)."""
    w2, h2 = w // 2, h // 2
    return np.vstack([np.hstack([_fit(tl, w2, h2), _fit(tr, w - w2, h2)]),
                      np.hstack([_fit(bl, w2, h - h2), _fit(br, w - w2, h - h2)])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/camera/wrist/image_raw')
    parser.add_argument('--info-topic', default='/camera/wrist/camera_info')
    parser.add_argument('--camera-frame', default='wrist_camera_frame')
    # 보조 카메라. 화면에는 안 나오고 NLF 입력으로만 들어간다. 한 대로는
    # 계획 단계(멀다)와 촉진 단계(등에 붙는다)를 동시에 못 본다.
    parser.add_argument('--aux-topic', default='')
    parser.add_argument('--aux-info-topic', default='')
    parser.add_argument('--aux-camera-frame', default='')
    parser.add_argument('--mode', default='nlf', choices=('nlf', 'groundtruth', 'none'))
    # 한 창 모드: 보조 카메라 | 손목 카메라를 위에, 이 토픽의 그림(촉각 패드 뷰어)을 아래에 붙여 창 하나로 띄운다.
    parser.add_argument('--panel-topic', default='')
    # 주면 4분할: 위 카메라 둘, 아래 왼쪽 = 이 토픽(왼 패드), 아래 오른쪽 = --panel-topic(오른 패드)
    parser.add_argument('--panel-left-topic', default='')
    # 창 위치·크기 "x,y,w,h" [px]. 안 주면 창 관리자가 아무 데나 둔다.
    parser.add_argument('--window-geometry', default='')
    # 촉각 판정 문턱 "말림,과신전" [deg]. 안 주면 판다 값(TOUCH_*). OpenArm 은 런치가 넘긴다.
    parser.add_argument('--arch-thresholds', default='')
    parser.add_argument('--posture', default='stand',
                        choices=('stand', 'prone', 'latpulldown'),
                        help='어느 자세의 마네킹을 띄웠는지. 정답 관절 파일을 고르는 데만 쓴다')
    # 기본값을 자세별로 가른다. 하나였을 때는 엎드린 자세로 캡처하면 서 있는
    # 자세의 기록을 덮어썼다 - 둘 다 '척추 궤적'이라 파일만 보면 구분이 안 된다.
    parser.add_argument('--spine-path-out', default=None,
                        help='캡처한 척추 궤적 스냅샷을 남길 파일 (기록용). '
                             '기본값은 자세별로 갈린다')
    parser.add_argument('--capture-frames', type=int, default=10,
                        help='스냅샷 하나를 만들 때 평균낼 NLF 프레임 수')
    parser.add_argument('--detector', default=os.path.expanduser('~/yolov8n.pt'),
                        help='사람 검출기 가중치. NLF 에 줄 박스를 여기서 얻는다 - '
                             '정답 관절을 쓰지 않으므로 측정이 순환하지 않고 실기로도 간다. '
                             '못 열면 프레임 전체를 쓴다(정확도는 크게 떨어진다)')
    parser.add_argument('--max-uncertainty-mm', type=float, default=80.0,
                        help='이 값을 넘는 관절은 궤적에서 뺀다. 등을 제대로 볼 때 '
                             '26~38mm가 나왔으므로 그 두 배로 잡은 잠정값이다')
    args, ros_args = parser.parse_known_args()
    if args.spine_path_out is None:
        suffix = '' if args.posture == 'stand' else f'_{args.posture}'
        args.spine_path_out = os.path.join(
            _find_model_dir(), 'smplx', f'spine_path{suffix}.txt')

    rclpy.init(args=ros_args)
    node = WristCamViewer(args.topic, args.info_topic, args.mode, args.camera_frame,
                          args.spine_path_out, args.capture_frames,
                          args.max_uncertainty_mm,
                          groundtruth_filename(args.posture),
                          args.posture, args.detector,
                          args.aux_topic, args.aux_info_topic, args.aux_camera_frame)
    if args.arch_thresholds:
        node.TOUCH_ROUNDED_BELOW_DEG, node.TOUCH_HYPER_ABOVE_DEG = map(float, args.arch_thresholds.split(','))

    # 역할을 스레드로 나눈다.
    #
    # 실행기가 MultiThreadedExecutor여야 하는 이유: 이미지 콜백이
    # lookup_transform 안에서 다음 TF를 기다리는데, 단일 스레드면 그 콜백이
    # 실행기를 붙잡고 있어 /tf를 처리하지 못한다. 자기가 기다리는 메시지를
    # 스스로 막아 대기가 반드시 시간초과되고 역투영이 깜빡인다.
    #
    # 그런데 OpenCV GUI(Qt 백엔드)는 창을 만든 스레드에서만 제대로 돈다.
    # 그래서 실행기를 배경으로 보내고 메인 스레드가 창을 맡는다. 둘을
    # 바꾸면(실행기가 메인) 창이 아예 뜨지 않는다.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    geometry = [int(v) for v in args.window_geometry.split(',')] if args.window_geometry else None
    combined = bool(args.panel_topic)
    if combined:
        # 촉각 패드 뷰어가 그린 그림(bgr8). 패널은 작아서 cv_bridge 없이 바로 푼다.
        panel = {'img': None, 'left': None}
        node.create_subscription(
            Image, args.panel_topic,
            lambda m: panel.__setitem__('img', np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)), 1)
        if args.panel_left_topic:
            node.create_subscription(
                Image, args.panel_left_topic,
                lambda m: panel.__setitem__('left', np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)), 1)
        last = {'main': None, 'aux': None}
        windows = ['icir_view']
    else:
        # 보조 카메라 창. 인자를 안 줬으면 프레임이 안 와서 창만 비어 있게 되므로 아예 만들지 않는다.
        windows = [node.window_name] + ([node.aux_window_name] if args.aux_topic else [])
    for name in windows:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    if geometry:
        x, y, w, h = geometry
        cv2.moveWindow(windows[0], x, y)
        cv2.resizeWindow(windows[0], w, h)
    try:
        while rclpy.ok():
            frame = node.take_display_frame()
            aux_frame = node.take_aux_display_frame() if args.aux_topic else None
            if combined:
                last['main'] = frame if frame is not None else last['main']
                last['aux'] = aux_frame if aux_frame is not None else last['aux']
                if frame is not None or aux_frame is not None:
                    w, h = (geometry[2], geometry[3]) if geometry else (1000, 720)
                    if args.panel_left_topic:
                        cv2.imshow('icir_view', _compose4(last['aux'], last['main'], panel['left'], panel['img'], w, h))
                    else:
                        cv2.imshow('icir_view', _compose(last['aux'], last['main'], panel['img'], w, h))
            else:
                if frame is not None:
                    cv2.imshow(node.window_name, frame)
                if aux_frame is not None:
                    cv2.imshow(node.aux_window_name, aux_frame)
            # 새 프레임이 없어도 호출해야 창이 반응한다.
            # 20ms 로 두면 프레임 도착(33.3ms)과 폴링 주기가 어긋나 같은 프레임을
            # 두 번 그리거나 한 프레임을 건너뛰는 맥놀이가 생긴다 - 화면이 미묘하게
            # 끊겨 보이고 팔 움직임과 어긋나 보인다. 1ms 면 도착 즉시 그린다.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            # MuJoCo 창에서 Ctrl+드래그로 옮긴 마네킹 위치를 설정 파일에 남긴다.
            # 이 창에 포커스가 있어야 먹는다.
            if key == ord('m'):
                node.save_placement()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        executor.shutdown()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
