import numpy as np
from week01_python_math_sim.hardware import Motor, Sensor, JointLimits, RobotJoint
from week01_python_math_sim.kinematics import FK_2d, IK_2d
from week01_python_math_sim.pid import PIDController, PIDGains
from week01_python_math_sim.simulator import PlanarArmSimulator

def main():
    l1 = 1.5
    l2 = 1.0
    dt = 0.02

    joint_1 = RobotJoint(
        name="shoulder",
        motor=Motor("shoulder motor", max_speed=4.0),
        sensor=Sensor("shoulder sensor", noise_std=0.01),
        limits=JointLimits(-np.pi * 0.75, np.pi * 0.75),
        initial_angle=0.0
    )
    joint_2 = RobotJoint(
        name="elbow",
        motor=Motor("elbow motor", max_speed=4.0),
        sensor=Sensor("elbow sensor", noise_std=0.01),
        limits=JointLimits(-np.pi * 0.9, np.pi * 0.9),
        initial_angle=0.0
    )

    pid_1 = PIDController(
        gains=PIDGains(5, 0.1, 0.4),
        max_integral=2.0
    )

    pid_2 = PIDController(
        gains=PIDGains(5.0, 0.1, 0.4),
        max_integral=2.0
    )

    sim = PlanarArmSimulator(
        joint_1=joint_1,
        joint_2=joint_2,
        pid_1=pid_1,
        pid_2=pid_2,
        l1=l1,
        l2=l2,
        FK_fn=FK_2d,
        IK_fn=IK_2d,
        dt=dt
    )
    sim.run()

if __name__ == "__main__":
    main()