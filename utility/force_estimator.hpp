/**
 * 관절 토크 잔차로 손끝 외력을 추정한다.
 *
 * 원리: 외력과 수동력이 걸린 강체 동역학은
 *
 *     M(q)*qddot + nle(q,qdot) = tau + tau_passive + tau_ext,   tau_ext = J^T * F_ext
 *
 * 이므로 tau_ext = M*qddot + nle - tau - tau_passive 로 뒤집을 수 있다. 여기서
 * tau는 실제로 적용된 관절 토크, qddot은 그 결과로 나온 가속도다.
 *
 * tau_passive를 따로 받는 이유: 관절 damping은 Pinocchio의 nle에 안 들어간다
 * (URDF의 <dynamics> 태그를 파싱은 해도 RNEA가 그 값을 쓰지 않는다). 그래서
 * 빼주지 않으면 damping이 통째로 가짜 외력으로 잔차에 실린다. 접촉과 무관한
 * 이미 아는 항이므로 빼는 것이 옳다.
 *
 * 왜 모멘텀 관측기가 아닌가: 실물에서는 qddot을 못 재서 De Luca 관측기가
 * 필요하지만 시뮬레이터는 qddot을 정확히 안다. qddot을 안에서 만들지 않고
 * 밖에서 받는 이유가 이것이다 - 실물로 갈 때 그 자리에 관측기를 꽂는다.
 *
 * 부호 규약: 반환값은 "로봇이 외부로부터 받는" 관절 토크다. 아무것도 안
 * 닿았고 모델이 정확하면 0이 된다.
 *
 * 모델 불일치 주의: M과 nle은 Pinocchio(URDF), tau/qddot은 MuJoCo(MJCF) 것이라
 * 두 모델이 다른 만큼 가짜 외력이 잔차에 실린다. 보정은 호출부의 몫이고, 크기는
 * MuJoCo의 qfrc_constraint + qfrc_passive와 비교해 잰다(그 합이 잔차의 정답).
 */
#ifndef ICIR_TUTORIAL_PINOCCHIO_FORCE_ESTIMATOR_HPP
#define ICIR_TUTORIAL_PINOCCHIO_FORCE_ESTIMATOR_HPP

#include <cmath>

#include <Eigen/Dense>

namespace icir_tutorial_pinocchio
{

/**
 * 관절 공간 외력 토크 tau_ext = M*qddot + nle - tau - tau_passive.
 *
 * @param mass_matrix       M(q), nv x nv
 * @param nonlinear_effects nle(q,qdot) = 코리올리 + 중력, nv
 * @param joint_acceleration qddot, nv (시뮬에서는 MuJoCo의 qacc)
 * @param applied_torque    실제로 적용된 관절 토크 tau, nv
 *                          (시뮬에서는 MuJoCo의 qfrc_actuator - 명령값 ctrl이
 *                           아니다. ctrl은 다음 스텝에 들어갈 값이라 qacc와
 *                           한 틱 어긋난다)
 * @param passive_torque    관절 damping 등 이미 아는 수동력, nv. 시뮬에서는
 *                          MuJoCo의 qfrc_passive, 실물에서는 동정한 -D*qdot.
 */
inline Eigen::VectorXd jointExternalTorque(
  const Eigen::MatrixXd & mass_matrix,
  const Eigen::VectorXd & nonlinear_effects,
  const Eigen::VectorXd & joint_acceleration,
  const Eigen::VectorXd & applied_torque,
  const Eigen::VectorXd & passive_torque)
{
  return mass_matrix * joint_acceleration + nonlinear_effects - applied_torque - passive_torque;
}

/**
 * 관절 토크를 손끝 wrench로 옮긴다: tau_ext = J^T * F  =>  F = (J^T)^+ * tau_ext.
 *
 * 감쇠 유사역행렬을 쓴다. 특이자세에서 J^T가 랭크를 잃으면 순수 유사역행렬은
 * 추정 힘을 발산시키는데, 접촉 제어 중에 그러면 어드미턴스가 팔을 튕겨낸다.
 * 기존 ee_task_control이 쓰는 damped least-squares와 같은 형태이며 damping도
 * 같은 자리의 값을 기본으로 둔다.
 *
 * @param jacobian 손끝 프레임 자코비안 J, 6 x nv. 반환되는 wrench는 이
 *                 자코비안이 표현된 프레임에 실린다(LOCAL을 주면 LOCAL 힘).
 * @param joint_external_torque tau_ext, nv
 * @param damping  감쇠 계수. 0이면 감쇠 없는 유사역행렬.
 */
inline Eigen::VectorXd tipWrench(
  const Eigen::MatrixXd & jacobian,
  const Eigen::VectorXd & joint_external_torque,
  double damping = 1e-3)
{
  const Eigen::MatrixXd jacobian_transpose = jacobian.transpose();
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
    jacobian_transpose, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Eigen::VectorXd sigma = svd.singularValues();
  const Eigen::VectorXd sigma_inv =
    sigma.array() / (sigma.array().square() + damping);
  return svd.matrixV() * sigma_inv.asDiagonal() * svd.matrixU().transpose() *
         joint_external_torque;
}

/**
 * 데드밴드: 크기가 limit 이하면 0으로 죽인다.
 *
 * iCIRLab icir_phri_panda_husky의 noise_elimination(panda_husky_hqp.cpp:1786)을
 * 그대로 가져왔다. 이름과 경계 조건(abs(x) > limit)까지 같고, 저쪽도 1.0N을 쓴다.
 *
 * 왜 필요한가: 잔차에는 정지 마찰이 섞이는데, 정지 마찰은 -F에서 +F 사이
 * 어떤 값이든 가질 수 있어 원리적으로 접촉과 구분할 수 없다. 빼는 게 아니라
 * "이 크기 이하는 신뢰하지 않는다"로 잘라내는 수밖에 없다.
 *
 * 대가: limit 이하의 힘은 측정할 수 없다. 목표 접촉력 20N에 limit 1N이면
 * 분해능의 5%를 버리는 셈이다. 마찰 자체는 영점 재보정으로 지우므로(아래
 * 주석) 이 문턱은 그 뒤에 남는 잔여분을 막는 가드 역할이다.
 */
inline double noise_elimination(double value, double limit)
{
  return std::abs(value) > limit ? value : 0.0;
}

/*
 * 폐기된 단계: 관절별 마찰 데드밴드 (deadbandPerJoint).
 *
 * 손끝으로 옮기기 전에 각 관절 잔차를 그 관절의 frictionloss와 비교해 자르는
 * 단계가 있었다. 전제는 "마찰은 자기 한계를 못 넘고 접촉은 넘는다"였고,
 * 근거로 삼은 추정치는 5N 접촉(당시 목표)이 A2에 2.6, A4에 1.11 N.m를
 * 만든다는 것이었다.
 *
 * 실측이 그 전제를 뒤집었다. 프로브를 마네킹 등에 8.4N으로 눌렀을 때 MuJoCo의
 * qfrc_constraint(잔차의 정답)는 [-0.24 -1.91 -1.01 +0.29 0 -0.01 0] N.m로,
 * 최대 성분인 A2의 1.91조차 그 관절의 마찰 한계 아래였다. 추정치가 4배 이상
 * 낙관적이었던 것이다. 추정기가 완벽했어도 이 단계가 신호를 전부 0으로 만든다
 * (실제로 손끝힘 0.00N이 나와 어드미턴스가 죽어 있었다).
 *
 * 대신 정지 마찰을 그 자세에서의 상수 오프셋으로 보고 접촉 직전 영점
 * 재보정으로 지운다(sim 노드의 'z' 키). tipWrench가 선형이라 관절에서 빼든
 * 손끝에서 빼든 결과가 같으므로, 바이어스는 손끝 단계 한 곳에서만 뺀다.
 *
 * 되살리려면 문턱을 frictionloss가 아니라 무접촉 잔차 실측값에서 뽑아야 한다.
 */

}  // namespace icir_tutorial_pinocchio

#endif  // ICIR_TUTORIAL_PINOCCHIO_FORCE_ESTIMATOR_HPP
