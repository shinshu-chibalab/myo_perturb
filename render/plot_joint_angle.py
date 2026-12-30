import os
import numpy as np
import matplotlib.pyplot as plt


def plot_joint_angle(model_name, sim_steps, joint_name, logs, opt_name=None):
    """
    指定された1つの関節について、
    シミュレーション時間に対する関節角度を描画する。

    Parameters
    ----------
    model_name : str
        モデル名

    sim_steps : int
        シミュレーションstep数

    joint_name : str
        描画する関節名
        例:
            "pelvis_tilt"
            "ankle_angle_r"
            "ankle_angle_l"

    logs : dict
        {
            "dt": timestep,
            "pelvis_tilt": [...],
            "ankle_angle_r": [...],
            "ankle_angle_l": [...]
        }

    opt_name : str
        最適化名
    """

    dt = logs["dt"]

    angle_log = np.asarray(logs[joint_name], dtype=float)

    time = np.arange(len(angle_log)) * dt

    # 保存先
    save_dir = os.path.join("results", model_name, "plot_joint_angle")

    os.makedirs(save_dir, exist_ok=True)

    # ファイル名
    if opt_name is None:
        filename = f"{joint_name}.png"
    else:
        filename = f"{opt_name}_{joint_name}.png"

    save_path = os.path.join(save_dir, filename)

    # ==========================
    # plot
    # ==========================

    plt.figure(figsize=(10, 6))

    plt.plot(time, angle_log, linewidth=1.5)

    plt.axhline(y=0.0, linestyle="--", linewidth=1.0)

    plt.xlabel("Time [s]")

    plt.ylabel("Joint Angle [deg]")

    plt.title(joint_name)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(save_path, dpi=300)

    plt.close()

    print(f"[plot_joint_angle] saved: {save_path}")