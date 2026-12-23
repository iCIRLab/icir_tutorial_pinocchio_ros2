#!/usr/bin/env python3
"""/mujoco_ros/force_signals를 사람이 읽을 수 있는 한 줄로 보여준다.

왜 필요한가: 이 토픽은 Float64MultiArray 34개짜리라 ros2 topic echo로는
어느 숫자가 무슨 값인지 눈으로 셀 수 없다. 마우스로 프로브를 마네킹에
붙이면서 "지금 닿았나"를 실시간으로 보려면 디코딩이 필요하다.

블록 위치는 하드코딩하지 않고 메시지의 layout.dim에서 읽는다. 플러그인이
블록을 추가하거나 순서를 바꿔도 이 스크립트는 따라간다 - 오프셋을 양쪽에
중복으로 적어두면 언젠가 한쪽만 고쳐져서 조용히 엉뚱한 숫자를 보게 된다.

접촉 판정: 프로브 힘 센서는 MASSAGE_PROBE와 부모(Bracelet_Link) 사이에
전달되는 힘이라, 아무것도 안 닿아도 프로브 자중만큼은 항상 읽힌다
(0.085kg x 9.81 = 0.834N). 그래서 크기가 그 값에서 벗어나는 정도로 접촉을
판정한다. 자중 자체를 빼서 0으로 만들지는 않는다 - 센서는 site 프레임이고
중력은 월드 프레임이라 뺄셈에 손목 자세가 필요한데, 이 토픽만으로는 알 수
없기 때문이다. 판정에는 크기만으로 충분하다.

쓰는 법:
    ros2 run icir_tutorial_pinocchio force_monitor.py
    ros2 run icir_tutorial_pinocchio force_monitor.py --once   # 한 줄만
"""

import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray

# MJCF의 프로브 질량(geom 밀도에서 나온 값)에 중력을 곱한 것. 접촉이 없을 때
# 힘 센서가 읽는 크기이며, 접촉 판정의 기준선이다.
PROBE_WEIGHT_N = 0.085 * 9.81

# 기준선에서 이만큼 벗어나면 접촉으로 본다. 정지 마찰/수치 잔떨림이 만드는
# 흔들림보다는 크고, 목표 접촉력 5N보다는 훨씬 작게 잡았다.
CONTACT_THRESHOLD_N = 0.15


def decode(msg):
    """layout.dim을 따라 블록 이름 -> 값 리스트로 자른다."""
    blocks = {}
    offset = msg.layout.data_offset
    for dim in msg.layout.dim:
        blocks[dim.label] = list(msg.data[offset:offset + dim.size])
        offset += dim.size
    return blocks


def format_line(blocks):
    ft = blocks.get("probe_ft_site")
    constraint = blocks.get("qfrc_constraint")
    if ft is None or constraint is None:
        return "force_signals에 probe_ft_site / qfrc_constraint 블록이 없습니다."

    magnitude = sum(component * component for component in ft[:3]) ** 0.5
    excess = magnitude - PROBE_WEIGHT_N

    if abs(excess) > CONTACT_THRESHOLD_N:
        status = f"\033[1;32m접촉!\033[0m  초과 {excess:+6.2f}N"
    else:
        status = "접촉 없음        "

    force = " ".join(f"{v:+6.2f}" for v in ft[:3])
    friction = " ".join(f"{v:+5.2f}" for v in constraint)
    return f"{status} |힘| {magnitude:5.2f}N  힘xyz[{force}]  마찰[{friction}]"


def format_estimate_line(blocks):
    """토크 잔차 추정값과 그 정답을 나란히 보여준다.

    정답은 MuJoCo의 qfrc_constraint + qfrc_passive다. 둘의 차이가 곧
    URDF(Pinocchio)와 MJCF(MuJoCo) 모델 불일치의 크기이므로, 이 줄의
    최대오차가 잔차를 제어에 쓸 수 있는지를 결정한다.
    """
    wrench = blocks.get("tip_wrench")
    if wrench is None:
        return "force_estimate에 tip_wrench 블록이 없습니다."

    # 파이프라인을 순서대로 보여준다. 어느 단계에서 0이 되는지 보이지 않으면
    # 원인을 매번 되물어야 한다.
    #   잔차(관절) -> 손끝힘 -> 바이어스 -> 데드밴드
    #
    # 손끝힘의 절대값은 접촉 세기가 아니다. 모델 불일치와 정지 마찰이 상수
    # 오프셋으로 얹혀 있어서 안 닿아도 몇 N이 나온다. 그걸 지우는 게 영점
    # 재보정이고, 접촉 판단은 아래 '보정후' 값으로 한다.
    residual = blocks.get("residual") or []
    reference = blocks.get("reference") or []
    residual_norm = max((abs(v) for v in residual), default=0.0)
    tip = sum(v * v for v in wrench[:3]) ** 0.5
    line = f"잔차 {residual_norm:5.2f}"
    # 정답(qfrc_constraint) 대비 오차. 추정이 얼마나 낮게 나오는지가 이 줄에서
    # 바로 보여야 "접촉이 약한 것"과 "추정이 깎인 것"을 구분할 수 있다.
    if len(reference) == len(residual) and residual:
        reference_norm = max((abs(v) for v in reference), default=0.0)
        line += f"/{reference_norm:5.2f}(정답)"
    line += f" N·m -> 손끝힘 {tip:5.2f}N"

    admittance = blocks.get("admittance")
    if admittance is None:
        return line

    # 어드미턴스가 단계마다 무엇을 보는지. 어디서 0이 되는지가 보여야
    # "반응이 없다"의 원인을 짚을 수 있다.
    enabled, calibrated = admittance[0] > 0.5, admittance[1] > 0.5
    compensated = sum(v * v for v in admittance[2:5]) ** 0.5
    passed = sum(v * v for v in admittance[5:8]) ** 0.5
    speed_mm = admittance[8] * 1000.0

    if not enabled:
        return line + "   [어드미턴스 꺼짐]"
    if not calibrated:
        return line + "   [바이어스 보정 대기]"

    normal = admittance[9] if len(admittance) >= 11 else None
    target = admittance[10] if len(admittance) >= 11 else 0.0
    tilt = admittance[11] if len(admittance) >= 12 else None
    tracking = target > 0.0

    if passed > 0.0:
        verdict = f"\033[1;32m밀림 {speed_mm:5.1f}mm/s\033[0m"
    elif tracking:
        # 힘 추종 중에 데드밴드에 걸린 것은 실패가 아니라 목표에 도달해
        # 오차가 문턱 아래로 들어왔다는 뜻이다. 순응 모드일 때와 의미가 정반대라
        # 같은 빨간 글씨로 보여주면 성공을 실패로 읽게 된다.
        verdict = "\033[1;32m목표 유지\033[0m"
    else:
        verdict = "\033[1;31m데드밴드에 잘림\033[0m"
    line += f"   보정후 {compensated:5.2f}N -> 통과 {passed:5.2f}N   {verdict}"

    # 힘 추종이 붙은 뒤로는 크기보다 "법선 힘이 목표에 붙었는가"가 판정 기준이다.
    if normal is not None:
        if tracking:
            err = normal - target
            colour = "\033[1;32m" if abs(err) < 1.0 else "\033[1;33m"
            line += f"   법선 {colour}{normal:6.2f}\033[0m/{target:5.2f}N (오차 {err:+6.2f})"
        else:
            line += f"   법선 {normal:6.2f}N [목표 0]"

    # 누름 방향이 알려진 -x에서 얼마나 틀어졌는지. 접촉 중에 0이면 방향 정렬이
    # 안 돌고 있다는 뜻이고, 그러면 접선력이 그대로 남는다.
    if tilt is not None:
        line += f" 기울{tilt:4.1f}°"

    # 쓸어내리기로 명령한 접선 이동 누적. 접선 방향으로는 이 값만큼만 움직이는
    # 것이 정상이고, 프로브가 그보다 옆으로 흘렀다면 화면으로 보인다.
    if len(admittance) >= 14 and admittance[13] > 0.5:
        line += f" \033[1;36m쓸기 {admittance[12] * 1000.0:5.1f}mm\033[0m"
    return line


class ForceMonitor(Node):
    def __init__(self, once):
        super().__init__("force_monitor")
        self._once = once
        self._seen = False
        self._estimate_line = "잔차 대기 중 (시뮬 노드가 아직 발행 전)"
        self.create_subscription(
            Float64MultiArray, "/mujoco_ros/force_signals",
            self._on_signals, qos_profile_sensor_data)
        self.create_subscription(
            Float64MultiArray, "/icir/force_estimate",
            self._on_estimate, qos_profile_sensor_data)

    def _on_estimate(self, msg):
        self._estimate_line = format_estimate_line(decode(msg))

    def _on_signals(self, msg):
        line = format_line(decode(msg))
        self._seen = True
        if self._once:
            print(line)
            print(self._estimate_line)
            raise SystemExit(0)
        # 두 줄을 제자리에서 덮어쓴다. 스크롤이 흐르면 변화를 눈으로 못 쫓는다.
        sys.stdout.write(f"\r\033[K{line}\n\033[K{self._estimate_line}\033[1A")
        sys.stdout.flush()

    @property
    def seen(self):
        return self._seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="한 줄만 출력하고 끝낸다")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = ForceMonitor(args.once)
    if not args.once:
        print("프로브 힘 감시 중 (Ctrl-C로 종료). 기준선 = 프로브 자중 "
              f"{PROBE_WEIGHT_N:.2f}N")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if not args.once:
            print("\n")
        if not node.seen:
            print("/mujoco_ros/force_signals 에서 아무것도 못 받았습니다. "
                  "시뮬레이션이 떠 있는지 확인하세요.", file=sys.stderr)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
