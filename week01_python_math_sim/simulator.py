import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from collections import deque
from week01_python_math_sim.pid import PIDGains
import numpy as np
from math import pi

class PlanarArmSimulator:
    def __init__(
        self,
        joint_1,
        joint_2,
        pid_1,
        pid_2,
        l1: float,
        l2: float,
        FK_fn,
        IK_fn,
        dt: float = 0.02,
        seed: int = 42
    ) -> None:
        self.joint_1 = joint_1
        self.joint_2 = joint_2
        self.pid_1 = pid_1
        self.pid_2 = pid_2
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.elbow_down = True
        self.FK_fn = FK_fn
        self.IK_fn = IK_fn
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)

        self.measured_1 = self.joint_1.angle
        self.measured_2 = self.joint_2.angle
        _, self.p2_init = self.FK_fn(self.measured_1, self.measured_2, self.l1, self.l2)
        self.target = np.array(self.p2_init, dtype=float)
        self.theta1_goal = self.measured_1
        self.theta2_goal = self.measured_2
        deque_len = 100
        self.trail_x = deque(maxlen=deque_len)
        self.trail_y = deque(maxlen=deque_len)
        self.time_step = 0.0
        self.time_hist = deque(maxlen=deque_len)

        self.j1_true_hist = deque(maxlen=deque_len)
        self.j1_meas_hist = deque(maxlen=deque_len)
        self.j1_goal_hist = deque(maxlen=deque_len)

        self.j2_true_hist = deque(maxlen=deque_len)
        self.j2_meas_hist = deque(maxlen=deque_len)
        self.j2_goal_hist = deque(maxlen=deque_len)

    def _angle_in_limits(self, angle: float, limits) -> bool:
        return limits.min_angle <= angle <= limits.max_angle

    def set_target(self, x: float, y: float):
        x, y = float(x), float(y)
        for config in (self.elbow_down, not self.elbow_down):
            try:
                t1, t2 = self.IK_fn(x, y, self.l1, self.l2, config)
            except ValueError:
                raise ValueError("Out of reach")
            
            if self._angle_in_limits(t1, self.joint_1.limits) and self._angle_in_limits(t2, self.joint_2.limits):
                self.target = np.array([x, y], dtype=float)
                self.theta1_goal, self.theta2_goal = t1, t2
                self.elbow_down = config
                return
        
        raise ValueError("Violates joint limits")

    def step_physics(self):
        cmd_1 = self.pid_1.update(self.theta1_goal, self.measured_1, self.dt)
        cmd_2 = self.pid_2.update(self.theta2_goal, self.measured_2, self.dt)

        self.measured_1 = self.joint_1.step(cmd_1, self.dt, self.rng)
        self.measured_2 = self.joint_2.step(cmd_2, self.dt, self.rng)

        p1_true, p2_true = self.FK_fn(self.joint_1.angle, self.joint_2.angle, self.l1, self.l2)
        p1_meas, p2_meas = self.FK_fn(self.measured_1, self.measured_2, self.l1, self.l2)
        
        self.trail_x.append(p2_true[0])
        self.trail_y.append(p2_true[1])
        self.time_step += self.dt
        self.time_hist.append(self.time_step)

        self.j1_true_hist.append(self.joint_1.angle)
        self.j1_meas_hist.append(self.measured_1)
        self.j1_goal_hist.append(self.theta1_goal)

        self.j2_true_hist.append(self.joint_2.angle)
        self.j2_meas_hist.append(self.measured_2)
        self.j2_goal_hist.append(self.theta2_goal)

        return (p1_true, p2_true), (p1_meas, p2_meas)

    def run(self):
        fig = plt.figure(figsize=(13, 6.8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], bottom=0.30, hspace=0.35, wspace=0.25)

        ax_arm = fig.add_subplot(gs[:, 0])
        ax_j1 = fig.add_subplot(gs[0, 1])
        ax_j2 = fig.add_subplot(gs[1, 1])

        limit = (self.l1 + self.l2) * 1.15
        ax_arm.set_xlim(-limit, limit)
        ax_arm.set_ylim(-limit, limit)
        ax_arm.set_aspect("equal")
        ax_arm.grid(True, alpha=0.3)
        ax_arm.set_title("2D Planar Arm Kinematics + PID (Click to Set Target)")

        (true_arm_line,) = ax_arm.plot([], [], "-o", lw=3, markersize=6, alpha=1.0, label="True Arm")
        (measured_arm_line,) = ax_arm.plot([], [], "--o", lw=3, markersize=6, alpha=0.5, label="Measured Arm")
        (trail_line,) = ax_arm.plot([], [], ":", lw=1.5, c="red", alpha=0.7)
        (target_pt,) = ax_arm.plot([], [], "rx", markersize=10, mew=2)

        t1 = np.linspace(self.joint_1.limits.min_angle, self.joint_1.limits.max_angle)
        t2 = np.linspace(self.joint_2.limits.min_angle, self.joint_2.limits.max_angle)
        T1, T2 = np.meshgrid(t1, t2)
        xs = self.l1 * np.cos(T1) + self.l2 * np.cos(T1 + T2)
        ys = self.l1 * np.sin(T1) + self.l2 * np.sin(T1 + T2)
        ax_arm.scatter(
            xs.ravel(), ys.ravel(),
            s=4, c="tab:green", alpha=0.3, edgecolors="none",
            zorder=0, label="Workspace"
        )
        ax_arm.legend(loc="upper right")

        window = self.trail_x.maxlen * self.dt
        for plot_ax, title in ((ax_j1, "Joint 1 (Shoulder)"), (ax_j2, "Joint 2 (Elbow)")):
            plot_ax.set_title(title)
            plot_ax.set_ylabel("Angle (rad)")
            plot_ax.set_ylim(-pi * 1.05, pi * 1.05)
            plot_ax.set_xlim(-window, 0.0)
            plot_ax.grid(True, alpha=0.3)
        ax_j2.set_xlabel("Relative Time (s)")

        (j1_true_line,) = ax_j1.plot([], [], label="True", lw=2)
        (j1_meas_line,) = ax_j1.plot([], [], "--", label="Measured", alpha=0.7)
        (j1_goal_line,) = ax_j1.plot([], [], ":", label="Target", color="red", lw=2)
        ax_j1.legend(loc="upper right", fontsize="small")

        (j2_true_line,) = ax_j2.plot([], [], label="True", lw=2)
        (j2_meas_line,) = ax_j2.plot([], [], "--", label="Measured", alpha=0.7)
        (j2_goal_line,) = ax_j2.plot([], [], ":", label="Target", color="red", lw=2)
        ax_j2.legend(loc="upper right", fontsize="small")

        ax_kp = fig.add_axes([0.18, 0.17, 0.64, 0.03])
        ax_ki = fig.add_axes([0.18, 0.12, 0.64, 0.03])
        ax_kd = fig.add_axes([0.18, 0.07, 0.64, 0.03])

        init_gains = (self.pid_1.gains.Kp, self.pid_1.gains.Ki, self.pid_1.gains.Kd)
        slider_kp = Slider(ax_kp, "Kp", 0.0, 10.0, valinit=init_gains[0], valstep=0.05)
        slider_ki = Slider(ax_ki, "Ki", 0.0, 2.0, valinit=init_gains[1], valstep=0.02)
        slider_kd = Slider(ax_kd, "Kd", 0.0, 1.5, valinit=init_gains[2], valstep=0.01)

        def on_gains_change(_val) -> None:
            for pid in (self.pid_1, self.pid_2):
                pid.gains.Kp = float(slider_kp.val)
                pid.gains.Ki = float(slider_ki.val)
                pid.gains.Kd = float(slider_kd.val)
                pid._integral = 0.0

        slider_kp.on_changed(on_gains_change)
        slider_ki.on_changed(on_gains_change)
        slider_kd.on_changed(on_gains_change)

        ax_reset = fig.add_axes([0.84, 0.015, 0.12, 0.035])
        reset_button = Button(ax_reset, "Reset PID")

        def on_reset(_event) -> None:
            self.pid_1.gains = PIDGains(*init_gains)
            self.pid_1.reset()
            self.pid_2.gains = PIDGains(*init_gains)
            self.pid_2.reset()
            self.trail_x.clear()
            self.trail_y.clear()

            slider_kp.eventson = False
            slider_ki.eventson = False
            slider_kd.eventson = False
            slider_kp.reset()
            slider_ki.reset()
            slider_kd.reset()
            slider_kp.eventson = True
            slider_ki.eventson = True
            slider_kd.eventson = True

        reset_button.on_clicked(on_reset)

        def on_click(event) -> None:
            if event.inaxes == ax_arm and event.xdata is not None and event.ydata is not None:
                try:
                    self.set_target(event.xdata, event.ydata)
                    target_pt.set_data([self.target[0]], [self.target[1]])
                except ValueError as message:
                    print(message)

        fig.canvas.mpl_connect("button_press_event", on_click)
        
        def update(_frame):
            (p1_true, p2_true), (p1_meas, p2_meas) = self.step_physics()
            true_arm_line.set_data([0.0, p1_true[0], p2_true[0]], [0.0, p1_true[1], p2_true[1]])
            measured_arm_line.set_data([0.0, p1_meas[0], p2_meas[0]], [0.0, p1_meas[1], p2_meas[1]])
            
            if self.trail_x and self.trail_y:
                trail_line.set_data(self.trail_x, self.trail_y)

            if self.time_hist:
                t_now = self.time_hist[-1]
                t_rel = [t - t_now for t in self.time_hist]
                j1_true_line.set_data(t_rel, self.j1_true_hist)
                j1_meas_line.set_data(t_rel, self.j1_meas_hist)
                j1_goal_line.set_data(t_rel, self.j1_goal_hist)

                j2_true_line.set_data(t_rel, self.j2_true_hist)
                j2_meas_line.set_data(t_rel, self.j2_meas_hist)
                j2_goal_line.set_data(t_rel, self.j2_goal_hist)
            
            return (
                true_arm_line, measured_arm_line, trail_line, target_pt,
                j1_true_line, j1_meas_line, j1_goal_line,
                j2_true_line, j2_meas_line, j2_goal_line,
            )

        # Keep a reference to anim so garbage collection doesn't stop the timer
        self._anim = FuncAnimation(fig, update, interval=int(self.dt * 1000), blit=True, cache_frame_data=False)
        self._widgets = (slider_kp, slider_ki, slider_kd, reset_button)
        plt.show()