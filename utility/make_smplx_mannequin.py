#!/usr/bin/env python3
"""Bake a static SMPL-X mannequin into an STL that MuJoCo can load.

The SMPL-X body model is parametric - it turns (shape, pose) numbers into a
mesh. We only ever need one frozen pose, so the whole model evaluation happens
here, offline, and the simulator only ever sees the resulting STL. That is
deliberate: it keeps torch/smplx out of the ROS runtime entirely, so the numpy
version fight that broke cv_bridge once cannot happen again.

Everything below is plain numpy on purpose - no smplx, no torch, no trimesh.
The forward pass (shape blend -> pose blend -> linear blend skinning) is short
enough to spell out, and the zero-pose self-check at the bottom of run() proves
it reproduces the model's own template exactly.

Usage (no venv needed, system python is fine):
    python3 make_smplx_mannequin.py                  # standing
    python3 make_smplx_mannequin.py --posture prone  # lying face down

Each posture writes its own set of files, so both scenes can exist at once and
the launch file picks between them with posture:=stand|prone. The standing
posture keeps the unsuffixed names it always had; prone appends "_prone".

Outputs (all gitignored - derived from a licensed model):
    <desc_pkg>/7dof/meshes/smplx_mannequin[_prone].stl
    <desc_pkg>/7dof/meshes/smplx_collision[_prone]/*.stl
    <desc_pkg>/7dof/urdf/smplx_collision_{assets,geoms}[_prone].xml
    <pkg>/models/smplx/mannequin_groundtruth[_prone].json
"""
import hashlib
import json
import os

import numpy as np

# --- tunables -------------------------------------------------------------
# Body shape. All zeros is the mean SMPL-X body; each entry is a standard
# deviation along one shape component, so small values go a long way.
BETAS = np.zeros(10)

# "대자" star pose. The SMPL-X template is already a T-pose (arm span 1.72m
# equals its height), so the arms need no rotation at all - only the legs get
# spread. Rotating a hip about the model's front axis swings that leg sideways.
LEG_SPREAD_RAD = np.deg2rad(20.0)

# Where the mannequin stands in the MuJoCo world. It faces +x, which puts its
# back toward the arm at the origin. The height is not set here - run() drops
# the body so its lowest vertex lands exactly on the floor at z=0.
#
# 0.6 is the value the scene is actually built around - the arm pedestal comment
# in GEN3_URDF_V12.xml picks its 0.65 m height together with the mannequin here.
STAND_X = 0.6
STAND_Y = 0.0

# Prone: lying face down, head toward +y, so the spine runs alongside the arm
# the way a body on a massage table would. The legs point toward -y, away from
# the arm base at the origin; laying the body along x instead would run the legs
# straight through the base.
#
# 0.52 keeps the spine at 49-55% of full extension - far enough from straight
# that admittance control can still sense force along the pressing axis - and
# clears the pedestal cylinder by 189 mm.
PRONE_X = 0.52
# Offset so the mid-back (spine2, roughly where a probe would start) lands near
# y=0, straight out in front of the arm rather than off to one side.
PRONE_Y = -0.25

# Global orientation that turns the standing pose into the prone one, as an
# axis-angle vector in SMPL-X's own frame (row 0 of the pose array).
#
# In the MuJoCo frame the wanted rotation is Rz(90) @ Ry(90): Ry tips the body
# face down with the head toward +x, Rz swings the head around to +y.
# Conjugating that by the axis remap in to_mujoco_frame() gives the 120-degree
# turn about (1,1,-1)/sqrt(3) below. check_prone_orientation() re-checks it.
PRONE_GLOBAL_ORIENT = np.deg2rad(120.0) / np.sqrt(3.0) * np.array([1.0, 1.0, -1.0])

# How far each arm swings down from the T-pose toward the body's feet, for the
# prone posture only. Standing keeps the T-pose arms. Left as a T the arms span
# 1.72 m and one hand passes within 140 mm of the arm base.
#
# 70 rather than 90 degrees: fully down presses the upper arms into the flanks,
# and the convex decomposition then bridges arm to torso and fills in the very
# groove the probe is aiming for.
ARM_DOWN_RAD = np.deg2rad(70.0)

# SMPL-X joint indices used below (the model has 55; these are the ones we
# either pose or report as ground truth).
J_PELVIS, J_LHIP, J_RHIP = 0, 1, 2
J_SPINE1, J_SPINE2, J_SPINE3 = 3, 6, 9
J_NECK, J_HEAD = 12, 15
J_LSHOULDER, J_RSHOULDER = 16, 17
# Reported as ground truth: the 22 body joints of SMPL-X, in index order. The
# names are the ones pose_error.JOINT_NAMES uses, and the tail (jaw, eyes,
# fingers) is left out - it carries nothing about exercise posture and the
# fingers are what the estimator misses most.
GROUND_TRUTH_JOINTS = {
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
# --------------------------------------------------------------------------

# Convex decomposition settings for the collision geometry. MuJoCo collides a mesh
# by its convex hull, and a body is far too non-convex for that, so the surface is
# split into convex pieces. What these numbers actually buy, measured against the
# spine groove - the concave feature the gripper has to reach into:
#
#   threshold  resolution  pieces   groove filled in (mean/max)
#   0.05       (default)       13   11.8 / 27.2 mm
#   0.01       4000            59    8.0 / 16.1 mm
#   0.005      4000           259    4.7 / 12.7 mm
#   0.005      8000           368    2.1 /  7.2 mm   <- chosen
#   0.002      8000          1788    1.7 /  5.6 mm
#
# The last row costs 5x the pieces and 3x the runtime for 0.4mm, so this sits at
# the knee of the curve. "Filled in" means the collision surface bulges out past
# the skin, which makes the gripper stop early - the error that matters here.
COACD_KWARGS = dict(threshold=0.005, resolution=8000, preprocess_resolution=100)

# Arm geometry, for the reachability report at the end of run(). Read off
# GEN3_URDF_V12.xml: the arm stands on a 0.65 m pedestal and Shoulder_Link is
# 0.80643 m above the world origin.
#
# ARM_REACH_M is the largest shoulder-to-probe-ball distance over 40000 samples
# of the joint ranges, not the datasheet 0.891 m - that one is quoted from the
# robot's own base and excludes the probe.
#
# run() reports percent of extension rather than metres because past ~95% the
# arm is nearly straight and can neither generate nor sense force along its own
# axis, which is what admittance control needs.
ARM_BASE_Z = 0.80643
ARM_REACH_M = 1.082
# 받침대 원기둥 반지름. GEN3_URDF_V12.xml의 arm_pedestal geom에서 읽었다.
# 베드가 이걸 파고들지 않게 자르는 데만 쓴다.
ARM_PEDESTAL_RADIUS = 0.09

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, '..', 'models', 'smplx', 'SMPLX_NEUTRAL.npz')
_MESH_DIR = os.path.normpath(os.path.join(
    _HERE, '..', '..', 'icir_gen3_robot_description', 'icir_gen3_description',
    '7dof', 'meshes'))
_URDF_DIR = os.path.normpath(os.path.join(_MESH_DIR, '..', 'urdf'))
_SMPLX_DIR = os.path.join(_HERE, '..', 'models', 'smplx')
# 실제 배치값. 여기 값이 곧 지금 씬에 구워져 있는 값이다 - 이유는 파일 자체의
# _comment 참고.
PLACEMENT_PATH = os.path.join(_HERE, '..', 'config', 'mannequin_placement.json')


def paths_for(posture):
    """Every output path for one posture.

    The standing posture keeps the unsuffixed names it has always had, so
    humanoid_static.xml and the ground-truth readers keep working untouched.

    collision_subdir is separate because the generated MJCF references the
    pieces by a path relative to the urdf directory, not by absolute path.
    """
    suffix = '' if posture == 'stand' else f'_{posture}'
    return {
        'stl': os.path.join(_MESH_DIR, f'smplx_mannequin{suffix}.stl'),
        'collision_dir': os.path.join(_MESH_DIR, f'smplx_collision{suffix}'),
        'collision_subdir': f'smplx_collision{suffix}',
        'asset_inc': os.path.join(_URDF_DIR, f'smplx_collision_assets{suffix}.xml'),
        'geom_inc': os.path.join(_URDF_DIR, f'smplx_collision_geoms{suffix}.xml'),
        'bed_inc': os.path.join(_URDF_DIR, f'smplx_bed{suffix}.xml'),
        'json': os.path.join(_SMPLX_DIR, f'mannequin_groundtruth{suffix}.json'),
        # Per posture, because the cache file holds exactly one decomposition -
        # a shared file would make every posture switch pay for CoACD again.
        'cache': os.path.join(_SMPLX_DIR, f'collision_cache{suffix}.npz'),
    }


def rodrigues(axis_angle):
    """Axis-angle vectors (N,3) -> rotation matrices (N,3,3)."""
    theta = np.linalg.norm(axis_angle, axis=1, keepdims=True)
    # A zero rotation would divide by zero; the sin/cos terms below vanish
    # there anyway, so any placeholder axis works.
    safe = np.where(theta < 1e-8, 1.0, theta)
    axis = axis_angle / safe
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    t = theta[:, :, None]
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def smplx_forward(model, betas, pose):
    """Evaluate SMPL-X: (shape, pose) -> posed vertices and joint positions.

    pose is (55,3) axis-angle, one row per joint, row 0 being global orientation.
    """
    v_template = model['v_template']
    shapedirs = model['shapedirs'][:, :, :len(betas)]
    posedirs = model['posedirs']
    J_regressor = model['J_regressor']
    weights = model['weights']
    parents = model['kintree_table'][0].astype(np.int64).copy()
    parents[0] = -1

    # 1. Shape: displace the template along the shape components.
    v_shaped = v_template + shapedirs @ betas
    J = J_regressor @ v_shaped

    # 2. Pose blend shapes: corrective displacements that fix skinning
    #    artifacts (creases at bent joints). Driven by how far each non-root
    #    joint's rotation deviates from identity.
    rot = rodrigues(pose)
    pose_feature = (rot[1:] - np.eye(3)).reshape(-1)
    v_posed = v_shaped + posedirs @ pose_feature

    # 3. Walk the kinematic tree, composing each joint's local transform onto
    #    its parent's to get world transforms.
    rel_J = J.copy()
    rel_J[1:] -= J[parents[1:]]
    local = np.zeros((len(J), 4, 4))
    local[:, :3, :3] = rot
    local[:, :3, 3] = rel_J
    local[:, 3, 3] = 1.0
    chain = [local[0]]
    for i in range(1, len(J)):
        chain.append(chain[parents[i]] @ local[i])
    G = np.stack(chain)
    posed_J = G[:, :3, 3].copy()

    # 4. Subtract each joint's rest position so the transforms describe motion
    #    away from the template rather than absolute placement.
    G[:, :3, 3] -= np.einsum('kij,kj->ki', G[:, :3, :3], J)

    # 5. Linear blend skinning: every vertex follows a weighted mix of joints.
    T = np.einsum('vk,kij->vij', weights, G)
    v_homo = np.concatenate([v_posed, np.ones((len(v_posed), 1))], axis=1)
    verts = np.einsum('vij,vj->vi', T, v_homo)[:, :3]
    return verts, posed_J


def to_mujoco_frame(points):
    """SMPL-X (x=left, y=up, z=front) -> MuJoCo (x=front, y=left, z=up).

    A cyclic axis swap, so it is a pure rotation - no mirroring, which would
    silently flip the body's left and right.
    """
    return points[:, [2, 0, 1]]


def write_binary_stl(path, verts, faces):
    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(lengths < 1e-20, 1.0, lengths)

    record = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    data = np.zeros(len(faces), dtype=record)
    data['n'] = normals
    data['v'] = tris

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'SMPL-X static mannequin, generated by make_smplx_mannequin.py'.ljust(80, b'\0'))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(data.tobytes())


def convex_pieces(verts, faces, betas, pose, cache_path):
    """Split the body into convex pieces for collision, caching the result.

    The decomposition depends only on the body's shape and pose, never on where it
    stands - --x/--y just translate the result. Caching on that means repositioning
    the mannequin stays instant instead of costing another minute of CoACD.
    """
    key = hashlib.sha256(betas.tobytes() + pose.tobytes()
                         + repr(sorted(COACD_KWARGS.items())).encode()).hexdigest()
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached['key']) == key:
            n = int(cached['n'])
            print(f'collision: reusing cached decomposition ({n} pieces)')
            return [(cached[f'v{i}'], cached[f'f{i}']) for i in range(n)]

    import coacd
    coacd.set_log_level('error')
    print(f'collision: running CoACD {COACD_KWARGS} - takes about a minute...')
    parts = coacd.run_coacd(
        coacd.Mesh(verts.astype(np.float64), faces.astype(np.int32)), **COACD_KWARGS)
    parts = [(np.asarray(v), np.asarray(f)) for v, f in parts]

    store = {'key': key, 'n': len(parts)}
    for i, (v, f) in enumerate(parts):
        store[f'v{i}'], store[f'f{i}'] = v, f
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **store)
    print(f'collision: {len(parts)} pieces')
    return parts


def write_collision(parts, offset, paths):
    """Write one STL per convex piece plus the two MJCF fragments that reference them.

    The piece count changes with the decomposition settings, so the XML that lists
    them is generated rather than hand-maintained; humanoid_static.xml includes
    these two files and stays readable.

    Mesh and geom names are the same for every posture - the postures live in
    separate scene files and are never loaded together.
    """
    collision_dir = paths['collision_dir']
    if os.path.isdir(collision_dir):
        for stale in os.listdir(collision_dir):
            if stale.endswith('.stl'):
                os.remove(os.path.join(collision_dir, stale))
    os.makedirs(collision_dir, exist_ok=True)

    assets, geoms = [], []
    for i, (v, f) in enumerate(parts):
        name = f'smplx_col_{i:04d}'
        write_binary_stl(os.path.join(collision_dir, f'{name}.stl'), v + offset, f)
        assets.append(f'  <mesh name="{name}" '
                      f'file="../meshes/{paths["collision_subdir"]}/{name}.stl"/>')
        geoms.append(f'    <geom name="{name}" type="mesh" mesh="{name}" class="smplx_collision"/>')

    banner = ('<!-- GENERATED by icir_tutorial_pinocchio/utility/make_smplx_mannequin.py.\n'
              '     Do not edit; re-run the script instead. Not in git (derived from the\n'
              '     licensed SMPL-X model), so a fresh clone must run the script once. -->')
    for path, body in ((paths['asset_inc'], assets), (paths['geom_inc'], geoms)):
        with open(path, 'w') as fh:
            fh.write(f'{banner}\n<mujocoinclude>\n' + '\n'.join(body) + '\n</mujocoinclude>\n')


def posture_defaults(posture):
    """Per-posture placement and pose, before any command-line override.

    Read from config/mannequin_placement.json when it is there, so the values
    actually in use live somewhere that gets committed. The constants above are
    the fallback and must agree with the file.

    Prone drops the leg spread to zero - lying down the spread widens the body
    past the strip the probe sweeps.

    Returns (x, y, leg spread rad, arm down rad).
    """
    if posture == 'prone':
        fallback = (PRONE_X, PRONE_Y, 0.0, ARM_DOWN_RAD)
    else:
        fallback = (STAND_X, STAND_Y, LEG_SPREAD_RAD, 0.0)

    try:
        with open(PLACEMENT_PATH) as fh:
            entry = json.load(fh)[posture]
    except (OSError, ValueError, KeyError):
        # 파일이 없거나 깨졌다고 메시 생성을 막지는 않는다. 어떤 값으로 구웠는지는
        # run()이 항상 찍는다.
        return fallback

    return (float(entry.get('x', fallback[0])),
            float(entry.get('y', fallback[1])),
            np.deg2rad(float(entry.get('leg_spread_deg',
                                       np.rad2deg(fallback[2])))),
            np.deg2rad(float(entry.get('arm_down_deg',
                                       np.rad2deg(fallback[3])))))


def bed_height_for(posture):
    """마사지 베드 상판 높이 [m]. 없으면 0(바닥)."""
    try:
        with open(PLACEMENT_PATH) as fh:
            return float(json.load(fh)[posture].get('bed_height', 0.0))
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def write_bed(path, verts, height):
    """몸 아래에 깔 베드 상자를 MJCF 조각으로 쓴다.

    치수는 손으로 안 적고 실제 정점 범위에서 뽑는다 - 마네킹을 옮기면 베드가
    따라간다.

    시각 전용(contype/conaffinity 0)이다. 충돌을 켜면 프로브가 베드에 닿는 순간
    그 힘이 외력 추정에 실려 어드미턴스가 등을 누르는 것으로 착각한다.
    팔이 베드를 뚫는 게 문제되면 프로브 비트(2)만 무는 마스크를 준다.
    """
    margin = 0.08
    lo, hi = verts.min(axis=0), verts.max(axis=0)

    # 로봇 쪽 모서리는 받침대 기둥(반지름 0.09)을 파고들지 않는 선까지만 온다.
    x_min = max(lo[0] - margin, ARM_PEDESTAL_RADIUS + 0.01)
    x_max = hi[0] + margin
    half = [(x_max - x_min) / 2, (hi[1] - lo[1]) / 2 + margin, height / 2]
    center = [(x_max + x_min) / 2, (hi[1] + lo[1]) / 2, height / 2]

    banner = ('<!-- GENERATED by icir_tutorial_pinocchio/utility/make_smplx_mannequin.py.\n'
              '     Do not edit; re-run the script instead. Sized from the actual body\n'
              '     extent, so it always covers the mannequin lying on it. -->')
    with open(path, 'w') as fh:
        fh.write(f'{banner}\n<mujocoinclude>\n'
                 f'    <geom name="massage_bed" type="box"\n'
                 f'          size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"\n'
                 f'          pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}"\n'
                 f'          rgba="0.30 0.34 0.42 1" contype="0" conaffinity="0" group="2"/>\n'
                 f'</mujocoinclude>\n')
    return half, center


def check_prone_orientation(global_orient):
    """Confirm PRONE_GLOBAL_ORIENT really lands face down with the head at +y.

    A wrong constant shows up as a mannequin subtly on its side, which is easy
    to miss in the viewer and wrecks only the palpation trajectory.
    """
    R = rodrigues(global_orient.reshape(1, 3))[0]
    # Column vectors of the SMPL-X frame: x=left, y=up, z=front.
    smplx_axes = np.array([[0.0, 1.0, 0.0],    # up: toward the head
                           [0.0, 0.0, 1.0]])   # front: the way the face points
    head, face = to_mujoco_frame((R @ smplx_axes.T).T)
    assert np.allclose(head, [0, 1, 0], atol=1e-9), f'head axis {head}, wanted +y'
    assert np.allclose(face, [0, 0, -1], atol=1e-9), f'face axis {face}, wanted -z'


def run(posture='stand', stand_x=None, stand_y=None, leg_spread_rad=None,
        arm_down_rad=None):
    paths = paths_for(posture)
    default_x, default_y, default_spread, default_arm = posture_defaults(posture)
    stand_x = default_x if stand_x is None else stand_x
    stand_y = default_y if stand_y is None else stand_y
    leg_spread_rad = default_spread if leg_spread_rad is None else leg_spread_rad
    arm_down_rad = default_arm if arm_down_rad is None else arm_down_rad

    model = np.load(MODEL_PATH, allow_pickle=True)
    faces = model['f'].astype(np.int64)

    # Self-check: with no shape and no pose the forward pass must return the
    # model's own template. If this drifts, the skinning below is wrong and
    # every number downstream is quietly wrong with it.
    rest, _ = smplx_forward(model, np.zeros(10), np.zeros((55, 3)))
    rest_err = np.abs(rest - model['v_template']).max()
    # The model ships as float32, so roundoff alone reaches ~1.5e-7 on these
    # coordinates. The tolerance sits above that but still far below the
    # millimetre-scale error any real skinning mistake would produce.
    assert rest_err < 1e-6, f'zero-pose check failed, max error {rest_err:.3e}'
    print(f'zero-pose self-check ok (max error {rest_err:.2e}, float32 roundoff)')

    # Spread the legs outward. Which sign swings a leg away from the midline
    # depends on which side that hip sits on, so read it off the model instead
    # of hardcoding a guess.
    J_rest = model['J_regressor'] @ (model['v_template'] + model['shapedirs'][:, :, :10] @ BETAS)
    pose = np.zeros((55, 3))
    for hip in (J_LHIP, J_RHIP):
        pose[hip, 2] = np.sign(J_rest[hip, 0]) * leg_spread_rad

    # Swing the arms down to the sides. Same axis as the hips, opposite sign.
    #
    # Skipped entirely at zero rather than written as a no-op: -sign * 0.0 stores
    # -0.0, a different byte pattern from the 0.0 already there. The pose is the
    # collision cache key, so that alone made the standing posture miss its cache
    # and re-run the non-deterministic CoACD on every call.
    if arm_down_rad:
        for shoulder in (J_LSHOULDER, J_RSHOULDER):
            pose[shoulder, 2] = -np.sign(J_rest[shoulder, 0]) * arm_down_rad

    if posture == 'prone':
        check_prone_orientation(PRONE_GLOBAL_ORIENT)
        pose[0] = PRONE_GLOBAL_ORIENT

    verts, joints = smplx_forward(model, BETAS, pose)
    verts, joints = to_mujoco_frame(verts), to_mujoco_frame(joints)

    # Drop the body so its lowest point rests on the floor, then lift it onto the
    # bed if this posture has one - that puts the back near shoulder height.
    bed_height = bed_height_for(posture)
    stand_z = -verts[:, 2].min() + bed_height
    offset = np.array([stand_x, stand_y, stand_z])
    verts += offset
    joints += offset

    write_binary_stl(paths['stl'], verts, faces)
    # Decompose in the pre-offset frame the cache is keyed on, then translate the
    # pieces by the same offset the visual mesh got, so the two stay registered.
    parts = convex_pieces(verts - offset, faces, BETAS, pose, paths['cache'])
    write_collision(parts, offset, paths)

    bed_half = bed_center = None
    if bed_height > 0.0:
        bed_half, bed_center = write_bed(paths['bed_inc'], verts, bed_height)

    ground_truth = {
        'posture': posture,
        'betas': BETAS.tolist(),
        'pose_axis_angle': pose.tolist(),
        'leg_spread_deg': float(np.rad2deg(leg_spread_rad)),
        'arm_down_deg': float(np.rad2deg(arm_down_rad)),
        'world_offset': offset.tolist(),
        'frame': 'mujoco world (x=front, y=left, z=up), metres',
        'axis_remap_from_smplx': '(x,y,z)_smplx -> (z,x,y)_mujoco',
        'joints': {name: joints[idx].tolist()
                   for name, idx in GROUND_TRUTH_JOINTS.items()},
    }
    os.makedirs(os.path.dirname(paths['json']), exist_ok=True)
    with open(paths['json'], 'w') as f:
        json.dump(ground_truth, f, indent=2)

    print(f'posture  {posture}')
    if bed_half is not None:
        print(f'bed      상판 z={bed_height:.3f}  '
              f'{2 * bed_half[0]:.2f} x {2 * bed_half[1]:.2f} m  '
              f'중심 x={bed_center[0]:+.3f} y={bed_center[1]:+.3f}')
    print(f'vertices {len(verts)}, faces {len(faces)}')
    print(f'height   {verts[:, 2].max():.3f} m (lowest point at z={verts[:, 2].min():.3f})')
    print(f'extent   x {verts[:, 0].min():+.3f}..{verts[:, 0].max():+.3f}  '
          f'y {verts[:, 1].min():+.3f}..{verts[:, 1].max():+.3f}')
    # Straight-line distance from the arm base - an upper bound, not a guarantee:
    # joint limits and obstacles can still block a point this says is in range.
    print(f'spine (mujoco world), from the shoulder at z={ARM_BASE_Z:.3f}, '
          f'as percent of the {ARM_REACH_M:.3f} m extension:')
    for name in ('pelvis', 'spine1', 'spine2', 'spine3', 'neck'):
        x, y, z = ground_truth['joints'][name]
        reach = float(np.linalg.norm([x, y, z - ARM_BASE_Z]))
        pct = reach / ARM_REACH_M * 100.0
        # 95% is where the arm is straight enough to stop sensing force along
        # its own axis; past 100% it simply cannot get there.
        flag = ('  OUT OF REACH' if pct > 100.0 else
                '  too straight to control force' if pct > 95.0 else '')
        print(f'  {name:7s} x={x:+.3f} y={y:+.3f} z={z:+.3f}   '
              f'd={reach:.3f} ({pct:.0f}%){flag}')
    print(f'\nwrote {paths["stl"]}')
    print(f'wrote {paths["json"]}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The placement flags default to None rather than to the standing numbers so
    # that leaving them off means "whatever this posture wants"; passing one
    # still overrides it.
    parser.add_argument('--posture', default='stand', choices=('stand', 'prone'),
                        help='standing, or lying face down with the head toward +y')
    parser.add_argument('--x', type=float, default=None,
                        help='distance in front of the arm base (metres)')
    parser.add_argument('--y', type=float, default=None,
                        help='sideways offset (metres)')
    parser.add_argument('--leg-spread', type=float, default=None,
                        help='how far each leg swings out from the midline (degrees)')
    parser.add_argument('--arm-down', type=float, default=None,
                        help='how far each arm swings down from the T-pose (degrees)')
    args = parser.parse_args()
    spread = None if args.leg_spread is None else np.deg2rad(args.leg_spread)
    arm_down = None if args.arm_down is None else np.deg2rad(args.arm_down)
    run(args.posture, args.x, args.y, spread, arm_down)
