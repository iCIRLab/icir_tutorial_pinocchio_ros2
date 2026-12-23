#include <pinocchio/fwd.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp> 

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Core>
#include <unsupported/Eigen/MatrixFunctions>

using namespace Eigen;

inline void SE3ToVector(const pinocchio::SE3 & M, Eigen::VectorXd & vec)
{
    assert(vec.size()==12);
    vec.head<3>() = M.translation();
    typedef Eigen::Matrix<double,9,1> Vector9;
    vec.tail<9>() = Eigen::Map<const Vector9>(&M.rotation()(0), 9);
}  

inline void vectorToSE3(Eigen::VectorXd & vec, pinocchio::SE3 & M)
{
    assert(vec.size()==12);
    M.translation( vec.head<3>() );
    typedef Eigen::Matrix<double,3,3> Matrix3;
    M.rotation( Eigen::Map<const Matrix3>(&vec(3), 3, 3) );
}

inline void errorInSE3 (const pinocchio::SE3 & M,
                        const pinocchio::SE3 & Mdes,
                        pinocchio::Motion & error)
{
    pinocchio::SE3 M_err = M.inverse() * Mdes;
    error.linear() = M_err.translation();
    error.angular() = pinocchio::log3(M_err.rotation());
}

inline double cubic(double time,      // Current time
                    double time_0,    // Start time
                    double time_f,    // End time
                    double x_0,       // Start state
                    double x_f,       // End state
                    double x_dot_0,   // Start state dot
                    double x_dot_f    // End state dot
                    )
{
    double x_t;

    if (time < time_0)
    {
        x_t = x_0;
    }
    else if (time > time_f)
    {
        x_t = x_f;
    }
    else
    {
        double elapsed_time = time - time_0;
        double total_time = time_f - time_0;
        double total_time2 = total_time * total_time;  
        double total_time3 = total_time2 * total_time; 
        double total_x = x_f - x_0;

        x_t = x_0 + x_dot_0 * elapsed_time
            + (3 * total_x / total_time2 - 2 * x_dot_0 / total_time - x_dot_f / total_time) * elapsed_time * elapsed_time
            + (-2 * total_x / total_time3 +
               (x_dot_0 + x_dot_f) / total_time2) *
                  elapsed_time * elapsed_time * elapsed_time;      
    }

    return x_t;
}

inline Eigen::VectorXd SE3Cubic(double m_time,           // Current time
                                double m_stime,          // Start time
                                double m_duration,       // duration
                                pinocchio::SE3 m_init,   // Start state
                                pinocchio::SE3 m_goal    // End state                      
                                )
{
    Eigen::VectorXd pos_sample(12);
    pos_sample.setZero();

    pinocchio::SE3 m_cubic;
    Eigen::Vector3d cubic_tra;

    Eigen::Matrix3d rot_diff = (m_init.rotation().transpose() * m_goal.rotation()).log();

    typedef Eigen::Matrix<double, 9, 1> Vector9;
    if (m_time < m_stime) {
        pos_sample.head<3>() = m_init.translation();
        pos_sample.tail<9>() = Eigen::Map<const Vector9>(&m_init.rotation()(0), 9);
        return pos_sample;
    }
    // duration <= 0 을 여기서 같이 걸러야 한다. 아래 else는 pow(m_duration, 2)로
    // 나누므로 duration 0이면 a2/a3가 inf가 되고, 그때 (m_time - m_stime)도 0이라
    // inf * 0 = NaN이 나온다. 그리고 '>'만 쓰면 duration 0인 진입 틱은
    // m_time == m_stime 이라 이 반환에 걸리지 않아 정확히 그 경로로 떨어진다.
    //
    // 실제로 ctrl_mode_ == 21(어드미턴스 유지)이 진입할 때 duration을 0으로 두는데,
    // 그 한 틱의 NaN이 토크로 나가 MuJoCo의 "Nan, Inf or huge value in CTRL"
    // 경고를 매번 만들고 있었다. 촉진 시퀀스에서는 그 다음 틱에 관절값이 오염된
    // 채로 자세를 읽어 목표 전체가 NaN이 됐다(2026-08-03).
    else if (m_duration <= 0.0 || m_time >= m_stime + m_duration) {
        pos_sample.head<3>() = m_goal.translation();
        pos_sample.tail<9>() = Eigen::Map<const Vector9>(&m_goal.rotation()(0), 9);
        return pos_sample;
    }
    else {
        double a0, a1, a2, a3;
        double tau = cubic(m_time, m_stime, m_stime + m_duration, 0, 1, 0, 0);

        for (int i = 0; i < 3; i++) {
            a0 = m_init.translation()(i);
            a1 = 0.0; 
            a2 = 3.0 / pow(m_duration, 2) * (m_goal.translation()(i) - m_init.translation()(i));
            a3 = -1.0 * 2.0 / pow(m_duration, 3) * (m_goal.translation()(i) - m_init.translation()(i));

            cubic_tra(i) = a0 + a1 * (m_time - m_stime) + a2 * pow(m_time - m_stime, 2) + a3 * pow(m_time - m_stime, 3);
        }

        m_cubic.rotation() = m_init.rotation() * (rot_diff * tau).exp();
        m_cubic.translation() = cubic_tra;
      
        pos_sample.head<3>() = m_cubic.translation();
        pos_sample.tail<9>() = Eigen::Map<const Vector9>(&m_cubic.rotation()(0), 9);      

        return pos_sample;
    }
}