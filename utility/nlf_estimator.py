#!/usr/bin/env python3
"""NLF(Neural Localizer Fields, NeurIPS'24)로 이미지에서 3D 관절을 추정한다.

핵심은 NLF에 카메라 포즈(extrinsic)를 넘긴다는 점이다. 그러면 NLF가 결과를
월드 좌표로 직접 내놓으므로 카메라->월드 변환을 우리가 구현하지 않는다.
변환 코드가 두 군데 생겨 어긋나는 사고를 구조적으로 막는다.

ROS에 의존하지 않는다 - 런치 없이 이미지 한 장으로 테스트할 수 있고,
오프라인 평가에서 그대로 재사용한다.

의존성은 torch/torchvision뿐이며 numpy를 건드리지 않는다. 이 프로젝트는
cv_bridge 때문에 numpy를 1.26.4로 고정하고 있으므로 중요한 성질이다.

모델: https://github.com/isarandi/nlf/releases (noncommercial research use)
"""
import os

import numpy as np

# --- 조정 상수 -----------------------------------------------------------
# 6GB VRAM에서 nlf_l이 안 들어가면 nlf_s_multi_0.2.2.torchscript로 내린다.
MODEL_FILENAME = 'nlf_l_multi_0.3.2.torchscript'
# Step 3의 스키마 확인 결과에 따른다. smplx가 안 되면 'smpl'.
BODY_MODEL = 'smplx'
# 테스트타임 증강. 올리면 정확하지만 느려진다. 화면 오버레이는 매 프레임
# 돌아야 하므로 1로 둔다.
NUM_AUG = 1
# 척추 궤적 캡처에만 쓰는 값. 캡처는 열 프레임을 평균내지만 프레임 간 산포가
# 0.3mm라 평균은 이미 포화 상태다 - 남은 오차는 편향이고 증강으로만 준다.
NUM_AUG_CAPTURE = 3
BETA_REGULARIZER = 10.0
# MuJoCo는 Z-up.
WORLD_UP_VECTOR = (0.0, 0.0, 1.0)
# 내장 검출기는 쓰지 않으므로 임계값 상수도 없다 - 이유는 whole_image_box() 참고.
# -------------------------------------------------------------------------

# SMPL 운동학 트리 순서. SMPL과 SMPL-X가 이 관절들에 대해 동일하므로
# 릴리스 모델이 smplx를 못 내놓아도 비교 대상은 바뀌지 않는다.
# SMPL-X 몸통 관절 22개. 인덱스는 SMPL과 공유하는 순서라, 릴리스 모델이 smplx를
# 못 내놓아도 이 대응은 그대로 쓸 수 있다.
#
# 처음에는 척추 6개만 뽑았다. 촉진에 필요한 것이 척추 궤적뿐이었기 때문이고,
# NLF의 한계가 아니라 우리가 고른 범위였다. 운동 종류를 판별하려면 무릎 굴곡과
# 고관절 힌지를 봐야 하므로 팔다리까지 넓힌다.
#
# 22에서 끊는 이유: SMPL-X는 55관절이고 22번부터는 턱(22), 눈(23-24), 손가락
# (25-54)이다. 운동 자세를 가르는 정보가 거기에는 없고, 손가락은 NLF가 가장
# 못 맞히는 부위다 - 불확실도만 키운다.
SMPLX_JOINT_INDEX = {
    'pelvis': 0,
    'left_hip': 1, 'right_hip': 2,
    'spine1': 3,
    'left_knee': 4, 'right_knee': 5,
    'spine2': 6,
    'left_ankle': 7, 'right_ankle': 8,
    'spine3': 9,
    'left_foot': 10, 'right_foot': 11,
    'neck': 12,
    'left_collar': 13, 'right_collar': 14,
    'head': 15,
    'left_shoulder': 16, 'right_shoulder': 17,
    'left_elbow': 18, 'right_elbow': 19,
    'left_wrist': 20, 'right_wrist': 21,
}

# 촉진이 쓰는 척추 사슬. 골반에서 목까지 순서대로다. 위 표가 넓어져도 이 여섯은
# 반드시 들어 있어야 하며, test_nlf_estimator.py가 그것을 지킨다.
SPINE_CHAIN = ('pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head')

_MM_PER_M = 1000.0

# 박스 신뢰도. 우리가 직접 주는 박스이므로 항상 1.0이다.
_BOX_SCORE = 1.0


def whole_image_box(width, height, torch_module):
    """프레임 전체를 덮는 사람 박스 (x1, y1, x2, y2, score) 하나.

    NLF 내장 검출기를 쓰지 않는 이유: 이 기계의 GPU(GTX 1660 Ti)는
    fp16 합성곱에서 NaN을 낸다. fp32로 4.7e-3(fp16 표현 범위 안)인 값이
    fp16에서는 4층 만에 NaN이 되며, Inf는 나오지 않으므로 오버플로가
    아니다. NLF 모델은 전체가 fp16이고 내장 검출기는 conv 덩어리
    (ultralytics YOLO)라 이 결함에 그대로 당한다 - 마네킹뿐 아니라 실제
    사람 사진에서도 검출이 0명이었다. 포즈 추정망은 같은 fp16인데도
    살아남아 정상값을 내므로(전신 1691mm, 척추 단조 배열), 검출기만
    우회하면 된다.

    화면 전체를 박스로 쓰는 이유: 정답을 전혀 사용하지 않으므로 측정이
    순환하지 않는다. 정상 검출기가 주었을 정보("이 프레임 어딘가에 사람이
    있다")와 같은 수준만 알려준다. 씬에 마네킹 하나뿐이라 이걸로 충분하다.

    실물 로봇으로 갈 때는 다시 봐야 한다. 그때는 검출이 실제로
    필요하므로 fp16이 정상인 GPU가 있어야 한다.
    """
    return torch_module.tensor(
        [[0.0, 0.0, float(width), float(height), _BOX_SCORE]]).cuda()


class EstimateResult:
    """한 프레임의 추정 결과."""

    def __init__(self, joints, uncertainties, num_detections):
        self.joints = joints                  # 관절명 -> (3,) 월드 미터
        self.uncertainties = uncertainties    # 관절명 -> mm
        self.num_detections = num_detections


def extrinsic_from_world_to_camera(world_to_camera):
    """NLF가 받는 extrinsic_matrix 형식으로 맞춘다.

    NLF는 월드->카메라 (4,4)를 그대로 받는다. 좌표 규약 변환은 카메라 포즈
    플러그인(camera_pose_plugin.cpp)에서 이미 끝났으므로 여기서 다시 뒤집지
    않는다. 변환 지점을 하나로 유지하는 것이 이 함수가 통과 함수인 이유다.

    이 함수는 입력을 미터 단위 그대로 통과시킨다 - 단위 변환은 하지 않는다.
    NLF의 extrinsic_matrix 입력이 밀리미터를 기대하므로, 이 함수가 반환한
    행렬의 평행이동 성분(`[:3, 3]`)을 밀리미터로 스케일하는 것은 호출자인
    estimate()의 책임이다(회전 블록은 무단위이므로 그대로 둔다). 이 함수를
    단위 변환 없는 순수 포맷 통과 함수로 유지해야 단위 변환 지점이 estimate()
    하나로 고정되고, 두 곳에서 각자 변환하다 어긋나는 사고를 막는다.
    """
    return np.asarray(world_to_camera, dtype=np.float64).reshape(4, 4)


class NlfEstimator:
    """지연 로드되는 NLF 래퍼.

    생성자는 아무것도 로드하지 않는다. load()가 493MB를 GPU에 올리며 수 초
    걸리므로 워커 스레드에서 부른다. 실패해도 예외를 던지지 않고 status에
    사유를 남긴다 - NLF는 부가 계기이므로 뷰어가 죽으면 안 된다.
    """

    def __init__(self, model_dir: str):
        self._model_path = os.path.join(model_dir, MODEL_FILENAME)
        self._model = None
        self.status = '로딩 전'

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if not os.path.exists(self._model_path):
            self.status = f'모델 파일 없음: {self._model_path}'
            return
        self.status = '로딩 중'
        try:
            import torch
            import torchvision  # noqa: F401 - 이걸 import해야 모델이 로드된다
            self._torch = torch
            self._model = torch.jit.load(self._model_path).cuda().eval()
            self.status = f'준비됨 ({BODY_MODEL})'
        except Exception as error:  # OOM, CUDA 미가용, 파일 손상 모두 여기로
            self._model = None
            self.status = f'로드 실패: {str(error)[:80]}'

    def estimate(self, frame_bgr, intrinsics, world_to_camera, num_aug=None, box=None):
        """BGR 프레임 한 장에서 월드 좌표 관절을 추정한다.

        intrinsics:      (3,3) K
        world_to_camera: (4,4) 월드 -> 카메라 광학 프레임, 단위 미터
        num_aug:         테스트타임 증강 횟수. 기본값은 NUM_AUG
        box:             사람 박스 (x1, y1, x2, y2) 픽셀. None이면 프레임 전체.

        ⚠ box를 주는 것이 중요하다. NLF는 이 박스로 사람의 크기를 가늠해 절대
        깊이를 잡는다. 프레임 전체를 주면 사람이 화면을 꽉 채운다고 보고 실제보다
        가깝게 놓는다. 사람이 화면의 26%인 판다허스키 인식 자세에서 실측하면
        전체 프레임 2184mm / 불확실도 1904mm, 맞는 박스 152mm / 398mm 였다.
        gen3 씬은 사람이 화면을 채워서 전체 박스로도 문제가 없었다.
        반환: EstimateResult, 또는 모델 미준비/사람 미검출/추론 실패 시 None

        단위 경계: NLF의 공개 인터페이스(extrinsic_matrix 입력, joints3d /
        joint_uncertainties 출력)는 전부 밀리미터다. 이는 NLF 내부 구현이
        SMPL(-X) 바디 모델에 넣기 전 /1000, 낼 때 *1000을 하기 때문이며
        (nlf/pt/multiperson/multiperson_model.py), v_template 자체가 1.72m
        스케일인 것으로도 확인된다. 이 클래스가 유일한 변환 경계다 - 여기서
        미터<->밀리미터를 놓치거나 두 번 적용하면 이후 어디에서도 다시 잡을
        기회가 없다. joints는 미터로, uncertainties는 밀리미터로 내보낸다
        (EstimateResult 문서 및 pose_error.py의 기대와 일치).
        NLF/CUDA 예외(모델 파일 문제, 입력 shape 불일치, OOM 등)는 뷰어가
        영상을 계속 보여줘야 한다는 프로젝트 규칙에 따라 여기서 모두 잡고
        status에 사유를 남긴 뒤 None을 반환한다 - 삼키지 않고 기록한다.
        """
        if self._model is None:
            return None

        try:
            torch = self._torch
            rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
            image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()

            extrinsic = extrinsic_from_world_to_camera(world_to_camera)
            # NLF는 extrinsic translation을 밀리미터로 받는다(위 docstring
            # 참고). 회전 블록은 무단위이므로 그대로 둔다.
            extrinsic_mm = extrinsic.copy()
            extrinsic_mm[:3, 3] *= _MM_PER_M

            height, width = frame_bgr.shape[:2]
            with torch.inference_mode(), torch.device('cuda'):
                # 내장 검출기를 쓰지 않고 박스를 직접 준다. 이 GPU에서는
                # 검출기가 어떤 이미지에서도 0명을 반환한다 (아래 참고).
                # 씬에 마네킹 하나뿐이라 검출 자체가 불필요하기도 하다.
                if box is None:
                    boxes = whole_image_box(width, height, torch)
                else:
                    x1, y1, x2, y2 = (float(v) for v in box)
                    boxes = torch.tensor([[x1, y1, x2, y2, _BOX_SCORE]]).cuda()
                pred = self._model.estimate_parametric_batched(
                    image,
                    [boxes],
                    intrinsic_matrix=torch.from_numpy(
                        np.asarray(intrinsics, dtype=np.float32)).unsqueeze(0).cuda(),
                    extrinsic_matrix=torch.from_numpy(
                        extrinsic_mm.astype(np.float32)).unsqueeze(0).cuda(),
                    world_up_vector=torch.tensor(WORLD_UP_VECTOR).cuda(),
                    num_aug=NUM_AUG if num_aug is None else num_aug,
                    beta_regularizer=BETA_REGULARIZER,
                    model_name=BODY_MODEL,
                )

            joints3d = pred['joints3d'][0]
            if joints3d.shape[0] == 0:
                return None

            # 마네킹은 한 명이므로 첫 검출만 쓴다.
            person = joints3d[0].detach().cpu().numpy()
            uncertainty = pred['joint_uncertainties'][0][0].detach().cpu().numpy()

            joints = {}
            uncertainties = {}
            for name, index in SMPLX_JOINT_INDEX.items():
                if index < len(person):
                    # NLF 출력은 밀리미터 -> 미터로 나눠 EstimateResult 계약을
                    # 지킨다.
                    joints[name] = person[index].astype(np.float64) / _MM_PER_M
                    # uncertainty는 이미 밀리미터이므로 추가 배율을 곱하지
                    # 않는다.
                    uncertainties[name] = float(uncertainty[index])
            return EstimateResult(joints, uncertainties, int(joints3d.shape[0]))
        except Exception as error:  # OOM, 잘못된 shape 등 - 뷰어는 계속 돌아야 한다
            self.status = f'추정 실패: {str(error)[:80]}'
            return None


# --- 별도 프로세스 실행 ------------------------------------------------------
# 뷰어 스레드로 돌리면 GIL 경쟁으로 첫 결과까지 3분이 넘었다. 자식 프로세스는 자기 GIL 을 쓴다.

DETECT_CONF = 0.10   # 사람 검출 문턱 (질감 없는 마네킹이라 낮게)
BOX_HOLD_SEC = 1.0   # 검출이 빈 프레임에서 직전 박스를 유지하는 시간 [s]


def square_box(x1, y1, x2, y2):
    """긴 변에 맞춘 정사각 박스(1.8배). 길쭉한 박스는 NLF 스케일을 깨뜨린다(3D 오차 2094mm vs 131mm).
    프레임 밖으로 나가도 자르지 않는다.
    1.2배였을 때 허스키캠 앉은 랫풀다운(3.2m)은 정답 박스를 줘도 33장 중 대부분이 카메라 앞 0.5m 에
    불확실도 1.2m 로 찍혔다. 1.8배에서 불확실도 600mm 이하 31장, 중앙 오차 0.36m(2026-11-02 오프라인).
    1.5배/2.1배/2.4배/3배는 더 나빴다."""
    half = max(x2 - x1, y2 - y1) * 0.9
    return ((x1 + x2) / 2 - half, (y1 + y2) / 2 - half,
            (x1 + x2) / 2 + half, (y1 + y2) / 2 + half)


def _serve(conn, model_dir, detector_weights):
    """자식 프로세스 본체. 로드와 워밍업 뒤 요청을 하나씩 처리한다.
    사람 박스는 fp32 YOLO 로 얻는다(내장 fp16 검출기는 이 GPU 에서 NaN, whole_image_box() 참고)."""
    import time

    estimator = NlfEstimator(model_dir)
    estimator.load()
    if not estimator.is_ready:
        conn.send((False, estimator.status, 0.0, '-'))
        return

    warm_start = time.time()
    try:
        from ultralytics import YOLO
        detector = YOLO(detector_weights)
        detector_status = f'사람 검출기 로드: {detector_weights}'
    except Exception as error:
        detector = None
        detector_status = f'검출기를 못 열었다. 프레임 전체를 쓴다: {error}'
    last_box = None         # (정사각 박스, 시각)
    locked_joints = None    # 락온용 직전 추정 관절 (N,3) 월드
    import camera_projection

    def detect(frame):
        nonlocal last_box
        if detector is None:
            return None
        try:
            found = detector.predict(frame, classes=[0], conf=DETECT_CONF,
                                     verbose=False, device=0)[0].boxes
        except Exception:
            found = []
        now = time.time()
        if len(found):
            last_box = (square_box(*(float(v) for v in found.xyxy[0].cpu().numpy())), now)
        elif last_box is not None and now - last_box[1] > BOX_HOLD_SEC:
            last_box = None
        return None if last_box is None else last_box[0]

    # 워밍업: TorchScript 첫 두 추론이 느리다(7.5s, 9.9s, 이후 0.27s). 프로파일링을 끄면 추론이 실패한다.
    dummy = np.zeros((480, 848, 3), dtype=np.uint8)
    detect(dummy)
    last_box = None
    dummy_k = np.array([[433.0, 0.0, 424.0], [0.0, 433.0, 240.0], [0.0, 0.0, 1.0]])
    dummy_pose = np.eye(4)
    dummy_pose[2, 3] = 2.5
    for _ in range(2):
        estimator.estimate(dummy, dummy_k, dummy_pose, box=(324, 140, 524, 340))
    conn.send((True, estimator.status, time.time() - warm_start, detector_status))

    while True:
        try:
            request = conn.recv()
        except EOFError:
            return
        if request is None:
            return
        frame, intrinsics, world_to_camera, num_aug = request
        box = detect(frame)
        source = '검출' if box is not None else ''
        if box is None and locked_joints is not None:
            # 락온: 검출기가 놓치면(가까이서 등만 보일 때) 직전 추정 관절을 투영해 박스를 만든다.
            # 풀리는 조건이 없다. 필요해지면 검출이 N초 동안 안 맞으면 푼다.
            pixels, in_front = camera_projection.project_to_image(locked_joints, world_to_camera, intrinsics)
            pixels = np.asarray(pixels)[np.asarray(in_front)]
            if len(pixels) >= 4:
                x1, y1 = pixels.min(axis=0)
                x2, y2 = pixels.max(axis=0)
                box = square_box(x1, y1, x2, y2)
                source = '락온'
        if box is None and detector is not None:
            # 사람을 못 잡았으면 추론하지 않는다(프레임 전체 박스는 2m 넘게 틀린다).
            conn.send((None, '', '사람 미검출 - 추론 건너뜀'))
            continue
        result = estimator.estimate(frame, intrinsics, world_to_camera, num_aug=num_aug, box=box)
        if result is not None:
            # NaN 추정으로 덮으면 투영이 전부 NaN 이 되어 락온이 영영 박스를 못 만든다(누르는 내내 '사람 미검출').
            joints = np.array(list(result.joints.values()))
            if np.all(np.isfinite(joints)):
                locked_joints = joints
        conn.send((result, source, estimator.status))


class ProcessEstimator:
    """NlfEstimator + 사람 검출기를 자식 프로세스(spawn, 데몬)에서 돌리는 대리자."""

    def __init__(self, model_dir: str, detector_weights: str):
        import multiprocessing
        ctx = multiprocessing.get_context('spawn')
        self._conn, child_conn = ctx.Pipe()
        self._process = ctx.Process(target=_serve, args=(child_conn, model_dir, detector_weights),
                                    daemon=True)
        self._process.start()
        child_conn.close()
        self._ready = False
        self.status = '로딩 중'
        self.detector_status = '-'

    @property
    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> float:
        """자식의 로드+워밍업이 끝날 때까지 기다린다. 워밍업에 걸린 시간 [s]을 준다."""
        try:
            self._ready, self.status, warm_sec, self.detector_status = self._conn.recv()
        except (EOFError, OSError) as error:
            self._ready, self.status, warm_sec = False, f'NLF 프로세스가 죽었다: {error}', 0.0
        return warm_sec

    def estimate(self, frame_bgr, intrinsics, world_to_camera, num_aug=None):
        """(EstimateResult 또는 None, 박스 출처 "검출"|"락온"|""). 자식이 죽었으면 (None, "")."""
        try:
            self._conn.send((frame_bgr, intrinsics, world_to_camera, num_aug))
            result, box_found, self.status = self._conn.recv()
        except (EOFError, BrokenPipeError, OSError) as error:
            self._ready = False
            self.status = f'NLF 프로세스 통신 실패: {error}'
            return None, ''
        return result, box_found
