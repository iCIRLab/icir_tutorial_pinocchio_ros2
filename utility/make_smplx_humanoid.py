"""관절이 달린 SMPL-X 휴머노이드를 만든다 - 씬 안에서 실제로 운동시키기 위한 몸.

make_smplx_mannequin.py와 나란한 자리에 있지만 목적이 다르다. 그쪽은 한 자세로
굳힌 단일 메시를 굽는다(촉진 대상: 등이 매끈하고 접촉값이 실측으로 맞춰져 있다).
이쪽은 관절 트리가 살아 있는 몸을 만든다(랫풀다운을 실제로 한다).

몸을 손으로 짜지 않고 SMPLSim(ZhengyiLuo/SMPLSim)의 SMPL_Robot을 쓴다. SMPL/
SMPL-H/SMPL-X를 MuJoCo MJCF로 바꿔주는 코드이고 PHC(ICCV 2023), UHC(NeurIPS
2021/2022), PULSE가 전부 이걸 쓴다. 55관절 트리와 본별 스키닝 메시를 직접 짜는
것보다 압도적으로 낫다.

두 몸이 같은 사람인지는 확인했다. 척추 5분절 길이가 정지 마네킹과 0.1mm 이내로
일치한다(합계 638.5 -> 638.6mm).

실행:

    ~/.venvs/smplsim/bin/python make_smplx_humanoid.py

별도 venv에서 도는 이유: SMPLSim이 numpy 상한 없이 의존성을 끌어와 ROS 환경의
numpy를 2.x로 올리면 cv_bridge가 깨진다. opencv-python과 torch도 같이 부딪힌다.
이 스크립트는 산출물만 만들고 런타임에는 안 들어가므로, 격리해두면 그 충돌이
아예 발생하지 않는다.

    python3 -m venv ~/.venvs/smplsim
    ~/.venvs/smplsim/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    ~/.venvs/smplsim/bin/pip install git+https://github.com/ZhengyiLuo/SMPLSim.git

torch를 CPU 휠로 먼저 박는 것은 CUDA 빌드 2.5GB를 안 받으려는 것이다. 메시를
굽는 데 GPU는 필요 없다.

내보내는 것:

    <desc_pkg>/7dof/urdf/smplx_humanoid.xml          씬이 include하는 MJCF
    <desc_pkg>/7dof/meshes/smplx_humanoid/*.stl      본별 메시 52개
    <pkg>/include/.../latpulldown_motion_poses.hpp   랫풀다운 궤적과 의자 자리
"""
import os
import sys

import numpy as np

# --------------------------------------------------------------------------
# 관절 회전 부호. 전부 측정값이고 짐작이 아니다.
#
# 각 축에 +30도를 넣고 자식 관절이 어디로 가는지 재서 얻었다. 처음에 짐작으로
# 넣었을 때 고관절과 무릎이 둘 다 반대여서 다리가 앞으로 뻗은 자세가 나왔다.
# 몸은 +x를 보고(앞), y가 왼쪽, z가 위다.
#
#   고관절 굴곡(넓적다리 앞으로) = Hip_y   음수
#   무릎  굴곡(발이 뒤·위로)     = Knee_y  양수
#   발목 배굴(발끝 위로)         = Ankle_y 음수
#   몸통 전굴                    = Torso/Spine/Chest_y 양수
#   팔 앞으로(왼팔)              = Shoulder_z 음수
#   팔 들기(앞으로 돌린 뒤)      = Shoulder_y 음수
#   팔 옆으로 들기(T 에서 위로)  = Shoulder_x 양수   (T 자세 팔은 수평보다 16도 아래)
#   팔 뒤로                      = Shoulder_z 양수
#   팔꿈치를 위로 접기(T 에서)    = Elbow_x 양수
#   팔꿈치를 앞으로 접기(T 에서)  = Elbow_z 음수
#   어깨(견갑) 올림              = Thorax_x 양수
#   어깨(견갑) 뒤로 모음          = Thorax_z 양수
#
# 좌우는 x축과 z축의 부호가 반대다. 아래 build_pose()가 뒤집어 준다.
# --------------------------------------------------------------------------

# 마네킹을 놓을 자리. 정지 마네킹의 stand(0.6)보다 멀리 둔다 - 이 씬은 촉진이
# 아니라 관찰이 목적이라, 손목 카메라가 전신을 화각에 담을 거리가 필요하다.
# 0.6에서는 사람이 팔 바로 앞이라 프레임을 벗어난다.
#
PLACE_X, PLACE_Y = 1.0, 0.0

# 궤적을 몇 등분해 구울까. 관절 각도는 s에 선형이지만 발목과 루트 높이는
# 아니므로(아래 solve_flat_foot 참고) 표로 굽는다. 33이면 s 간격이 0.03이고,
# 그 사이 루트 높이 변화가 1mm 아래라 선형 보간으로 충분하다.
SAMPLES = 33

# 랫풀다운(2026-10-19). 트레이너는 움직이는 부위가 아니라 거의 안 움직이는 곳(허리 아치, 견갑)을 짚어
# 근활성을 끌어낸다 - 촉진 대상이 멈춰 있는 운동이다. 앉아서 몸통과 다리는 회 내내 그대로이고,
# 팔과 견갑만 움직인다. 그래서 다리를 자세마다 풀 필요가 없고(루트도 고정),
# 위/아래 두 자세를 성분별로 선형 보간한다.
#
# 다리: 고관절·무릎 90도, 발목 0 - 넓적다리가 바닥과 나란하고 정강이가 서 있다. 발을 바닥에 붙이면
#   엉덩이 아래가 의자 높이가 된다(LAT_SEAT).
# 몸통: 12+6+2 = 20도 뒤로 젖혀 허리 아치를 만든다(실제 랫풀다운에서 가슴을 바에 내밀며 드는 자세).
#   목은 시선이 앞을 보게 그만큼 되돌린다.
# 팔: 위 = 팔을 옆으로 59도 들어 바를 잡음, 아래 = 팔꿈치를 옆 아래로 내리고 바가 턱 아래 가슴 위쪽에 옴.
#   각도는 결과로 맞췄다(2026-10-19): 손 사이 폭 위 0.64m / 아래 0.59m, 아래에서 바가 몸 앞면보다
#   8cm 앞(바 높이 1.06m). 바는 그리지 않는다 - 폭 차이 5cm 는 손 안에 숨는다.
# 견갑: 위에서 올리고(Thorax_x +10) 앞으로, 아래에서 내리고(-8) 뒤로 모은다(+10) - 랫풀다운이
#   만드는 견갑 하강·후인이다. 촉진(견갑 큐)이 느껴야 하는 움직임이다.
LAT_COMMON = dict(hip=-90, knee=90, ankle=0, spread=12, rotate=0,
                  torso=-12, spine=-6, chest=-2, neck=12)
LAT_TOP = dict(sh_x=55, sh_z=-35, sh_y=0, el_x=10, el_z=0, th_x=10, th_z=-5)
LAT_BOTTOM = dict(sh_x=-35, sh_z=-40, sh_y=0, el_x=115, el_z=-35, th_x=-8, th_z=10)
# 한 회 [s]. 실제 랫풀다운은 당기기 1~2초, 놓기 2초 남짓이다.
LAT_PERIOD = 4.0

# 등 표면 접촉. 접촉 물성(condim/friction/solimp/solref)은 humanoid_static.xml
# 에서 그대로 가져왔고, 그 파일에 어떻게 측정했는지가 적혀 있다. 몸이 무엇을
# 하고 있든 같은 조직이므로 같은 값을 쓴다.
#
# 충돌 비트만 정지 마네킹과 다르다. MuJoCo는 (contype1 & conaffinity2) 또는
# (contype2 & conaffinity1)이 0이 아닐 때만 두 geom을 충돌시킨다. 2와 4로
# 갈라두면:
#
#   사람 vs 사람    2 & 4 = 0            -> 안 함
#   사람 vs 바닥    2 & 1 = 0, 1 & 4 = 0 -> 안 함
#   사람 vs 프로브  2 & 2 = 2            -> 함 (probe_stem/probe_ball이 2/2다)
#
# 정지 마네킹은 볼록 분해된 한 덩어리라 자기충돌이 없지만, 이 몸은 뼈별 메시
# 52개라 3/3으로 두면 넓적다리와 몸통, 팔과 옆구리가 운동 내내 서로 충돌한다.
# 그 자세는 매 스텝 qpos로 덮어쓰므로 접촉이 자세를 바꾸지도 못한다 - 순수한
# 낭비다. 바닥도 마찬가지고, 발 위치는 생성 단계(plant_feet)에서 이미 맞춰뒀다.
#
# 측정(2026-08-25, 물리만 1000스텝, 렌더링 제외):
#   3/3 자기충돌+바닥+프로브   1185ms   0.84x 실시간   접촉 28개  <- 실시간 미달
#   2/1 바닥+프로브             433ms   2.31x          접촉  9개
#   2/4 프로브만                 95ms  10.57x          접촉  0개  <- 선택
#
# 0.84x는 시뮬레이터가 벽시계를 못 따라간다는 뜻이고, 그러면 팔 제어 루프의
# 시간이 통째로 늘어져 키를 눌러도 팔이 안 움직이는 것처럼 보인다.
#
# solref만 humanoid_static.xml(-150 -25)과 다르다. MuJoCo 접촉 강성은 닿는 쪽
# 유효질량에 비례하는데, 그 값은 1kg 슬라이더로 잰 것이다. 판다 프로브 공은
# 스펀지 슬라이드 뒤의 0.18kg 몸이라 축 방향으로 그 질량만 보이고, 뼈별 볼록
# 껍질도 정지 마네킹 분해 조각보다 얇다. 0.18kg 공을 이 몸에 밀어본 결과
# (2026-10-07, 허리 높이, 운동 재생 포함):
#
#   solref        20N    60N    300N      운동 중 최대
#   -150  -25     관통   관통   관통      관통             <- 공이 몸을 뚫었다
#   -1000 -63     4mm    관통   관통      관통
#   -3000 -110    1mm    4mm    관통      5mm
#   -10000 -200   0mm    1mm    5mm       2mm              <- 선택
#
# 촉진 힘 루프의 직렬 탄성은 스펀지(k=1000)가 맡으므로 등이 딱딱해져도 20N 에
# 2cm 눌리는 건 그대로다. b = 2*sqrt(k)로 임계감쇠, dt=1ms에서 sqrt(k)=100rad/s라 안정.
CONTACT = dict(condim="3", friction=".3", contype="2", conaffinity="4",
               priority="2", solimp="0.9 0.9999 0.015", solref="-10000 -200")

_HERE = os.path.dirname(os.path.abspath(__file__))
_DESC = os.path.abspath(os.path.join(
    _HERE, '..', '..', 'icir_gen3_robot_description', 'icir_gen3_description', '7dof'))
_MODELS = os.path.join(_HERE, '..', 'models', 'smplx')
_LAT_HEADER = os.path.abspath(os.path.join(
    _HERE, '..', 'include', 'icir_tutorial_pinocchio', 'latpulldown_motion_poses.hpp'))

XML_OUT = os.path.join(_DESC, 'urdf', 'smplx_humanoid.xml')
MESH_OUT = os.path.join(_DESC, 'meshes', 'smplx_humanoid')
MESH_REF = '../meshes/smplx_humanoid'


def build_robot():
    """SMPLSim으로 SMPL-X 휴머노이드를 만들고 (모델경로, 메시디렉터리)를 준다."""
    import torch
    from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot

    cfg = {
        "model": "smplx",
        # 캡슐이 아니라 실제 체표면. 등을 카메라로 보고 프로브로 누르므로 필수다.
        "mesh": True,
        "sim": "mujoco",
        "upright_start": True,   # 선 자세로 시작, +x를 바라봄
        "box_body": False,
        "real_weight": True,
        "real_weight_porpotion_capsules": True,
        "real_weight_porpotion_boxes": True,
        "rel_joint_lm": False,
        "remove_toe": False,
        # 발을 박스로 갈아끼우지 않는다. 켜두면 발 박스가 정강이에서 떨어져 나와
        # 바닥에 따로 놓인다 - 실제로 그 상태로 렌더돼서 껐다.
        "replace_feet": False,
        "big_ankle": False,
        "freeze_hand": True,
        "ball_joint": False,
        "create_vel_sensors": False,
        "body_params": {}, "joint_params": {}, "geom_params": {}, "actuator_params": {},
    }
    robot = SMPL_Robot(cfg, data_dir=os.path.abspath(_MODELS))
    # 평균 체형. 정지 마네킹의 BETAS와 같은 전제(전부 0)라 두 몸이 같은 사람이다.
    robot.load_from_skeleton(betas=torch.zeros(1, 16), gender=[0], objs_info=None)
    return robot


def install_meshes(robot):
    """SMPLSim이 /tmp의 uuid 폴더에 뱉은 메시를 패키지 안으로 옮긴다.

    그 폴더는 atexit로 지워지고 XML의 mesh file도 그 임시 경로를 가리키므로,
    복사한 뒤 경로를 다시 써야 한다.
    """
    import glob
    import shutil

    src = os.path.join(robot.model_dirs[-1], "geom")
    shutil.rmtree(MESH_OUT, ignore_errors=True)
    shutil.copytree(src, MESH_OUT)
    for mesh in robot.tree.getroot().iter("mesh"):
        mesh.attrib["file"] = f'{MESH_REF}/{os.path.basename(mesh.attrib["file"])}'
    return len(glob.glob(os.path.join(MESH_OUT, "*.stl")))


def joint_address_map(model):
    import mujoco
    return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i): model.jnt_qposadr[i]
            for i in range(model.njnt)
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)}


def build_pose(model, adr, hip, knee, ankle, spread, rotate, torso, spine, chest, neck,
               sh_z, sh_x, sh_y, knee_r=None, ankle_r=None, el_x=0, el_z=0, th_x=0, th_z=0):
    """자세 파라미터를 qpos로 편다. 좌우 대칭이고 x/z축만 부호를 뒤집는다.

    무릎과 발목만 좌우를 따로 줄 수 있다. SMPL-X 기본 골격이 좌우 대칭이 아니라
    (R_Hip이 L_Hip보다 11mm 낮다), 같은 각도를 넣으면 굽힐수록 발 높이가
    벌어진다 - 깊이 쪼그린 자세에서 31mm였다. 오른쪽을 따로 풀어 양발을 다 바닥에
    붙인다.
    """
    q = np.zeros(model.nq)
    q[3] = 1.0                       # freejoint 쿼터니언 단위원소
    q[2] = 1.0                       # 임시 높이. 아래에서 바닥에 맞춘다
    per_side = {"L": (knee, ankle),
                "R": (knee if knee_r is None else knee_r,
                      ankle if ankle_r is None else ankle_r)}
    for side, sgn in (("L", +1), ("R", -1)):
        knee_s, ankle_s = per_side[side]
        q[adr[f"{side}_Hip_y"]] = np.deg2rad(hip)
        q[adr[f"{side}_Hip_x"]] = np.deg2rad(spread * sgn)
        # rotate는 양수가 바깥돌림(무릎이 발끝 쪽으로)이다. MJCF의 Hip_z는 그
        # 반대 방향이라 여기서 부호를 뒤집는다.
        q[adr[f"{side}_Hip_z"]] = np.deg2rad(-rotate * sgn)
        q[adr[f"{side}_Knee_y"]] = np.deg2rad(knee_s)
        q[adr[f"{side}_Ankle_y"]] = np.deg2rad(ankle_s)
        q[adr[f"{side}_Shoulder_z"]] = np.deg2rad(sh_z * sgn)
        q[adr[f"{side}_Shoulder_x"]] = np.deg2rad(sh_x * sgn)
        q[adr[f"{side}_Shoulder_y"]] = np.deg2rad(sh_y)
        q[adr[f"{side}_Elbow_x"]] = np.deg2rad(el_x * sgn)
        q[adr[f"{side}_Elbow_z"]] = np.deg2rad(el_z * sgn)
        q[adr[f"{side}_Thorax_x"]] = np.deg2rad(th_x * sgn)
        q[adr[f"{side}_Thorax_z"]] = np.deg2rad(th_z * sgn)
    q[adr["Torso_y"]] = np.deg2rad(torso)
    q[adr["Spine_y"]] = np.deg2rad(spine)
    q[adr["Chest_y"]] = np.deg2rad(chest)
    q[adr["Neck_y"]] = np.deg2rad(neck)
    return q


def foot_heights(model, data, side="L"):
    """한쪽 발의 뒤꿈치와 발끝 최저 z. 발이 두 body로 나뉘어 있어 따로 잰다.

    SMPLSim은 remove_toe=False에서 발을 <side>_Ankle(뒷발)과 <side>_Toe(앞발)로
    쪼갠다. Ankle 하나만 보고 앞뒤 기울기를 재려 했다가 지레가 짧아 발목을 40도
    돌려도 8~9mm밖에 안 변하는 것으로 잘못 읽었다.
    """
    import mujoco
    out = []
    for name in (f"{side}_Ankle", f"{side}_Toe"):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        lowest = np.inf
        for i in range(model.ngeom):
            if model.geom_bodyid[i] != body:
                continue
            mesh_id = model.geom_dataid[i]
            start = model.mesh_vertadr[mesh_id]
            pts = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]]
            rot = data.geom_xmat[i].reshape(3, 3).T
            lowest = min(lowest, (pts @ rot + data.geom_xpos[i])[:, 2].min())
        out.append(lowest)
    return out[0], out[1]        # (뒤꿈치, 발끝)


def _bisect(fn, lo, hi, iters=48):
    """fn의 부호가 바뀌는 지점. 구간에서 부호가 안 갈리면 멈춘다 - 조용히
    엉뚱한 값을 쓰는 것보다 낫다."""
    flo, fhi = fn(lo), fn(hi)
    if flo * fhi > 0:
        raise RuntimeError(f'해가 [{lo:.1f}, {hi:.1f}] 안에 없다: {flo:.4f} .. {fhi:.4f}')
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if flo * fn(mid) <= 0:
            hi = mid
        else:
            lo, flo = mid, fn(mid)
    return 0.5 * (lo + hi)


def plant_feet(model, data, params, adr):
    """발바닥이 바닥에 평평히 닿는 발목 각도를 푼다.

    왜 각도를 보간하면 안 되는가: 위 자세와 아래 자세의 발목을 선형으로 이으면
    중간에서 정강이 기울기와 안 맞아 뒤꿈치가 들리거나 발끝이 바닥을 파고든다.
    회 중간이 실제로 그렇게 보인다. 자세마다 풀어서 표로 굽는다.

    좌우를 따로 풀지 않는 이유는 골격을 대칭으로 맞춰뒀기 때문이다
    (symmetrize_sides 참고). 대칭 자세에 대칭 골격이면 결과도 대칭이다.
    """
    import mujoco

    def tilt(ankle_deg):
        data.qpos[:] = build_pose(model, adr, **{**params, "ankle": ankle_deg})
        mujoco.mj_forward(model, data)
        heel, toe = foot_heights(model, data, "L")
        return heel - toe            # 양수면 뒤꿈치가 들린 것

    # 대개는 구간 양 끝의 부호가 갈려 곧장 이분하면 된다. 이 함수는 다른 해
    # (벌림/바깥돌림/무릎)의 안쪽에서 수천 번 불리므로 그 빠른 길을 먼저 본다.
    try:
        return {**params, "ankle": _bisect(tilt, -80.0, 60.0)}
    except RuntimeError:
        pass

    # 1도 간격으로 훑어 부호가 바뀌는 구간을 찾고 거기서만 이분한다.
    #
    # 곧장 이분하지 않는 이유: 정강이가 많이 기운 자세에서는 발목을 끝까지 돌려도
    # 뒤꿈치가 안 내려와 구간 양 끝의 부호가 같다(발끝 body가 따로 있어 발바닥이
    # 한 평면이 아니다). 그때는 해가 없으니, 가장 평평해지는 각도로 대신한다 -
    # 회 중간 한두 칸에서 뒤꿈치가 몇 mm 뜨는 편이 굽기 자체가 실패하는 것보다 낫다.
    grid = np.arange(-80.0, 60.0 + 1e-9, 1.0)
    values = [tilt(a) for a in grid]
    for i in range(len(grid) - 1):
        if values[i] == 0.0 or values[i] * values[i + 1] < 0:
            return {**params, "ankle": _bisect(tilt, grid[i], grid[i + 1])}
    return {**params, "ankle": float(grid[int(np.argmin(np.abs(values)))])}


def body_vertices(model, data, names):
    """이름 붙은 body 들의 메시 정점(월드)."""
    import mujoco
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    pts = []
    for i in range(model.ngeom):
        if model.geom_bodyid[i] not in ids or model.geom_dataid[i] < 0:
            continue
        mid = model.geom_dataid[i]
        start = model.mesh_vertadr[mid]
        pts.append(model.mesh_vert[start:start + model.mesh_vertnum[mid]]
                   @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    return np.vstack(pts)


def bake_lat(model, data, adr, joints):
    """랫풀다운 궤적. 다리·몸통이 고정이라 루트도 한 번만 놓는다(골반이 PLACE_X, 발바닥이 바닥).

    의자 윗면 = 그 자세의 골반 메시 최저점(엉덩이). 돌려주는 seat 는 윗면 한가운데 (x, y, z) 다.
    """
    import mujoco
    # 발목만 푼다(무릎 90도에 발목 0 이면 뒤꿈치가 6mm 뜬다). 다리는 회 내내 그대로라 한 번이면 된다.
    legs = plant_feet(model, data, {**LAT_COMMON, **LAT_TOP}, adr)
    legs = {k: legs[k] for k in LAT_COMMON}
    track = []
    for s in np.linspace(0.0, 1.0, SAMPLES):
        arms = {k: LAT_TOP[k] + s * (LAT_BOTTOM[k] - LAT_TOP[k]) for k in LAT_TOP}
        q = build_pose(model, adr, **legs, **arms)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        q[0] += PLACE_X
        q[1] += PLACE_Y
        q[2] -= body_vertices(model, data, ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe"))[:, 2].min()
        track.append(q)
    q0 = track[0]
    assert all(np.allclose(q[:7], q0[:7]) for q in track), '랫풀다운 루트가 회 중에 움직인다'
    data.qpos[:] = q0
    mujoco.mj_forward(model, data)
    butt = body_vertices(model, data, ("Pelvis",))
    knee = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_Knee")]
    # 의자는 엉덩이 뒤끝에서 무릎 조금 앞까지. 앞쪽은 실제 기구의 무릎 패드 자리다.
    seat_x = 0.5 * (butt[:, 0].min() + knee[0])
    seat = np.array([seat_x, PLACE_Y, butt[:, 2].min()])
    return (np.array([[q[adr[n]] for n in joints] for q in track]),
            np.array([q[:7] for q in track]), seat)


def check_lat(model, data, adr, joints, track, roots, seat):
    """랫풀다운 검산: 발 접지, 손이 몸(머리·가슴)을 뚫지 않음, 의자에 앉아 있음."""
    import mujoco
    worst_body = np.inf
    for row, root in zip(track, roots):
        data.qpos[:7] = root
        for name, value in zip(joints, row):
            data.qpos[adr[name]] = value
        mujoco.mj_forward(model, data)
        hands = body_vertices(model, data, ("L_Wrist", "R_Wrist", "L_Index1", "R_Index1")
                              if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_Index1") >= 0
                              else ("L_Wrist", "R_Wrist"))
        core = body_vertices(model, data, ("Head", "Neck", "Chest", "Spine"))
        # 손 정점에서 몸통 정점까지 최소 거리. 두 점구름이라 정확한 관통 판정은 아니지만, 2cm 아래면 겹친 것으로 본다.
        step = max(1, len(core) // 1500)
        gap = np.min(np.linalg.norm(hands[::4, None, :] - core[None, ::step, :], axis=2))
        worst_body = min(worst_body, gap)
        for side in ("L", "R"):
            heel, toe = foot_heights(model, data, side)
            assert abs(heel) < 3e-3 and abs(toe) < 3e-3, f'랫풀다운 발이 바닥에서 벗어난다: {heel:+.4f} {toe:+.4f}'
    assert worst_body > 0.02, f'랫풀다운 손이 몸에 닿는다: 최소 {worst_body * 1000:.0f}mm'
    print(f'랫풀다운  손-몸 최소 거리 {worst_body * 1000:.0f}mm, 의자 윗면 {np.round(seat, 3).tolist()}')


def symmetrize_sides(root):
    """오른쪽 body 위치를 왼쪽의 거울상으로 맞춘다.

    SMPL-X 기본 골격은 좌우가 정확히 대칭이 아니다 - 실제 사람이 그렇기 때문에
    템플릿도 그렇다. R_Hip이 L_Hip보다 11mm 낮고 5mm 뒤에 있다. 그 차이가 다리를
    굽힐수록 커져서, 좌우에 같은 각도를 넣어도 깊이 쪼그린 자세에서 발 높이가 29mm
    벌어진다. 한쪽 발이 공중에 뜬다.

    자세 쪽에서 고치려 해봤지만 안 된다. 오른 무릎을 어느 각도로 돌려도 오른발이
    왼발보다 아래로 내려오지 않는다 - 자세가 아니라 골격의 문제라서 그렇다.

    그래서 골격에서 고친다. 대칭 자세가 대칭 결과를 내야 발을 바닥에 붙이는 일이
    좌우 한 번의 풀이로 끝나고, 나중에 다른 종목을 넣어도 같은 문제가 안 생긴다.
    몸의 좌우 차 자체는 이 연구에서 다루는 대상이 아니다.

    척추와 머리는 중심선이라 건드리지 않는다. 옮기는 것은 body 프레임뿐이고
    메시는 프레임을 따라가므로 다리 안에서는 틈이 생기지 않는다.
    """
    left = {b.get("name"): b for b in root.find("worldbody").iter("body")
            if (b.get("name") or "").startswith("L_")}
    moved = 0
    for body in root.find("worldbody").iter("body"):
        name = body.get("name") or ""
        if not name.startswith("R_"):
            continue
        twin = left.get("L_" + name[2:])
        if twin is None:
            continue
        x, y, z = (float(v) for v in twin.get("pos").split())
        body.attrib["pos"] = f"{x:.6f} {-y:.6f} {z:.6f}"
        moved += 1
    return moved


def rewrite_for_scene(root):
    """SMPLSim의 독립 실행용 MJCF를 씬이 include할 수 있는 형태로 바꾼다."""
    from lxml import etree

    symmetrize_sides(root)

    # 액추에이터를 통째로 뺀다. 이 몸은 토크로 세우는 게 아니라 매 스텝 qpos를
    # 써넣어 움직인다. 남겨두면 팔 관절과 섞여, 힘 신호 플러그인이 '액추에이터가
    # 달린 관절'로 팔을 골라내는 방법도 못 쓰게 된다.
    for tag in ("actuator", "sensor", "size", "compiler"):
        node = root.find(tag)
        if node is not None:
            root.remove(node)

    # 바닥과 조명은 씬이 이미 갖고 있다. 두 벌이면 z-fighting과 이중 조명이 된다.
    world = root.find("worldbody")
    for child in list(world):
        if child.tag in ("light", "geom"):
            world.remove(child)

    # 최상위 <default>를 그대로 두면 씬 전체의 geom 기본값을 덮어쓴다
    # (SMPLSim은 contype=7을 깔아둔다 - 팔까지 그 값이 된다). 이름 있는 클래스로
    # 감싸서 이 몸에만 적용되게 한다.
    old_default = root.find("default")
    root.remove(old_default)
    new_default = etree.SubElement(root, "default")
    cls = etree.SubElement(new_default, "default", {"class": "smplx_body"})
    for child in old_default:
        cls.append(child)

    geom_default = cls.find("geom")
    if geom_default is None:
        geom_default = etree.SubElement(cls, "geom")
    geom_default.attrib.pop("contype", None)
    geom_default.attrib.pop("conaffinity", None)
    geom_default.attrib.update(CONTACT)
    geom_default.attrib["material"] = "smplx_skin"

    # 몸 geom을 전부 그 클래스에 넣고, 개별로 박혀 있던 마스크를 지운다
    # (개별 값이 클래스보다 우선이라 안 지우면 클래스가 무시된다).
    for geom in world.iter("geom"):
        geom.attrib["class"] = "smplx_body"
        for key in ("contype", "conaffinity", "rgba"):
            geom.attrib.pop(key, None)

    asset = root.find("asset")
    etree.SubElement(asset, "material",
                     {"name": "smplx_skin", "rgba": "0.76 0.63 0.55 1"})

    root.attrib["model"] = "smplx_humanoid"
    return root


def bake_default_pose(root, q_top):
    """루트를 첫 자세 위치에 둔다. freejoint의 qpos0가 곧 루트 body의 pos/quat이다.

    SMPLSim이 뱉는 기본값은 골반이 z=0.012라 몸이 바닥에 깔려 있다. 플러그인이
    매 스텝 자세를 덮어쓰지만 MuJoCo가 첫 스텝의 순기구학을 콜백보다 먼저 돌기
    때문에, 첫 한 틱만 그 자세로 접촉이 30개쯤 잡힌다. 시작부터 제자리에 세워두면
    그 한 틱도 멀쩡하다.

    관절 각도는 굳히지 않는다. hinge의 ref는 '회전의 원점'이라 ref에 목표 각도를
    박으면 같은 qpos가 회전 0을 뜻하게 되어, 플러그인이 쓰는 절대 각도가 통째로
    상쇄된다 - 실제로 그렇게 해서 팔이 T-포즈로 돌아갔다. 첫 틱의 관절 각도는
    1ms만 T-포즈이고 뷰어 한 프레임에도 못 미친다.
    """
    pelvis = root.find("worldbody").find("body")
    pelvis.attrib["pos"] = " ".join(f"{v:.6f}" for v in q_top[0:3])
    pelvis.attrib["quat"] = " ".join(f"{v:.6f}" for v in q_top[3:7])


HEADER_TEMPLATE = '''// 자동 생성 - utility/make_smplx_humanoid.py. 직접 고치지 말 것.
//
// {title} 한 회의 궤적이다. person_motion_plugin이 시간에서 표 위치를 뽑아
// mjData의 qpos에 써넣는다.
//
// 관절을 이름으로 적어두는 이유는 MJCF에 관절이 늘거나 순서가 바뀌어도 조용히
// 어긋나지 않게 하려는 것이다 - 이름이 안 맞으면 플러그인이 시작 시점에 거부한다.
#ifndef ICIR_TUTORIAL_PINOCCHIO__{guard}_MOTION_POSES_HPP_
#define ICIR_TUTORIAL_PINOCCHIO__{guard}_MOTION_POSES_HPP_

#include <array>
#include <string_view>

namespace icir_tutorial_pinocchio
{{

// 한 회에 걸리는 시간 [s].
inline constexpr double kMotionPeriod = {period};

// 표 칸 수. 0번이 시작 자세(팔 든 자세), 마지막이 반대 끝(바를 당긴 자세)이다.
inline constexpr int kMotionSamples = {samples};
{extra}
inline constexpr int kMotionJointCount = {n_joint};

inline constexpr std::array<std::string_view, kMotionJointCount> kMotionJoints{{{{
{joint_names}
}}}};

// [칸][관절] 각도 [rad].
inline constexpr std::array<std::array<double, kMotionJointCount>, kMotionSamples>
kMotionTrack{{{{
{track}
}}}};

// [칸] freejoint (x y z qw qx qy qz).
inline constexpr std::array<std::array<double, 7>, kMotionSamples> kMotionRoot{{{{
{roots}
}}}};

}}  // namespace icir_tutorial_pinocchio

#endif  // ICIR_TUTORIAL_PINOCCHIO__{guard}_MOTION_POSES_HPP_
'''


def write_header(joints, track, roots, path=_LAT_HEADER, prefix='LatPulldown', title='랫풀다운',
                 period=LAT_PERIOD, extra=''):
    names = ",\n".join(f'  "{n}"' for n in joints)
    # 행 문자열은 .format을 거치지 않으므로 중괄호를 이중으로 쓰면 안 된다.
    rows = "\n".join(
        "  {" + ", ".join(f"{v:+.6f}" for v in row) + "}," for row in track)
    root_rows = "\n".join(
        "  {" + ", ".join(f"{v:+.6f}" for v in row) + "}," for row in roots)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = HEADER_TEMPLATE.format(
        period=f"{period:.1f}", samples=len(track), n_joint=len(joints),
        joint_names=names, track=rows, roots=root_rows, title=title, extra=extra,
        guard=prefix.upper())
    with open(path, "w") as handle:
        handle.write(text.replace('kMotion', f'k{prefix}'))


def main():
    import mujoco
    from lxml import etree

    robot = build_robot()
    n_mesh = install_meshes(robot)
    rewrite_for_scene(robot.tree.getroot())
    os.makedirs(os.path.dirname(XML_OUT), exist_ok=True)
    robot.tree.write(XML_OUT, pretty_print=True)

    # 자세를 재려면 로드가 되어야 한다. 씬용으로 고친 XML 그대로 확인한다.
    model = mujoco.MjModel.from_xml_path(XML_OUT)
    data = mujoco.MjData(model)
    adr = joint_address_map(model)

    joints = [n for n in sorted(adr) if adr[n] >= 7]
    lat_track, lat_roots, seat = bake_lat(model, data, adr, joints)
    # 기본 자세를 팔 든 자세로 굳혀서 다시 쓴다(첫 틱 접촉 방지, bake_default_pose 참고).
    q_top = np.zeros(model.nq)
    q_top[:7] = lat_roots[0]
    for name, value in zip(joints, lat_track[0]):
        q_top[adr[name]] = value
    bake_default_pose(robot.tree.getroot(), q_top)
    robot.tree.write(XML_OUT, pretty_print=True)
    model = mujoco.MjModel.from_xml_path(XML_OUT)
    data = mujoco.MjData(model)
    check_lat(model, data, adr, joints, lat_track, lat_roots, seat)
    write_header(joints, lat_track, lat_roots,
                 extra='\n// 의자 윗면 한가운데 (x y z), 바닥 z=0 기준. 플러그인이 root_offset 을 더해 씬의 의자(mocap)를 옮긴다.\n'
                       'inline constexpr std::array<double, 3> kMotionSeat{{'
                       + ', '.join(f'{v:+.6f}' for v in seat) + '}};\n')

    print(f'height   {robot.height:.3f} m')
    print(f'bodies {model.nbody}  joints {model.njnt}  nq {model.nq}  meshes {n_mesh}')
    print(f'\nwrote {XML_OUT}')
    print(f'wrote {MESH_OUT}/*.stl ({n_mesh})')
    print(f'wrote {_LAT_HEADER} (주기 {LAT_PERIOD:.0f}s)')


if __name__ == '__main__':
    sys.exit(main())
