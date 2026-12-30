import numpy as np
import pandas as pd
import os
import imageio.v2 as imageio
import mujoco

from mujoco import MjModel, MjData, mj_step, mj_forward
from render.plot_muscle_length import plot_muscle_length
from render.plot_joint_angle import plot_joint_angle
from utils.com_cost import com_cost
from utils.metabolism import Wang2012
from utils.cop_margin_cost import signed_cop_bos_margin


def render_video(model_path, x, muscles, controller, sim_steps, model_name, delay_time=0.0, noise_std=0.0, camera=None, opt_name=None, vector=None):

    if "myolegs26" in model_path:
        from utils.muscle_data_myolegs26 import get_parameter_array
    elif "myolegs32" in model_path:
        from utils.muscle_data_myolegs32 import get_parameter_array
    else:
        raise ValueError(f"Unsupported model_path: {model_path}. Expected 'myolegs26' or 'myolegs32'.")

    model = MjModel.from_xml_path(model_path)
    actuator_ids = [model.actuator(m).id for m in muscles]
    data = MjData(model)

    # ===== 関節限界センサの取得 =====
    limit_sensor_ids = []
    limit_sensor_names = []
    limit_sensor_adrs = []

    for sensor_id in range(model.nsensor):

        if model.sensor_type[sensor_id] != mujoco.mjtSensor.mjSENS_JOINTLIMITFRC:
            continue

        sensor_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id)

        limit_sensor_ids.append(sensor_id)
        limit_sensor_names.append(sensor_name)
        limit_sensor_adrs.append(model.sensor_adr[sensor_id])

    limit_sensor_ids = np.asarray(limit_sensor_ids, dtype=int)
    limit_sensor_adrs = np.asarray(limit_sensor_adrs, dtype=int)

    # ===== 各種IDの取得 =====
    com_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "com_marker")
    cop_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cop_marker")
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")
    hip_flexion_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_flexion_r")
    hip_flexion_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_flexion_l")
    flex_extension_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "flex_extension")
    ankle_angle_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_r")
    ankle_angle_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_l")
    knee_angle_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")
    knee_angle_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_l")
    platform_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "platform_slide")

    platform_dof = model.jnt_dofadr[platform_joint_id]
    platform_qadr = model.jnt_qposadr[platform_joint_id]

    # ===== BOSを構成するsiteの取得 =====
    bos_site_names = ["l_heel_btm", "r_heel_btm", "r_toe_btm", "l_toe_btm"]
    bos_site_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in bos_site_names], dtype=int)

    # ===== 筋パラメータの取得 =====
    muscle_mass = get_parameter_array(list(muscles.keys()), "muscle_mass")
    l_opt = get_parameter_array(list(muscles.keys()), "l_opt")
    l_t = get_parameter_array(list(muscles.keys()), "l_t")
    slow_twitch_ratio = get_parameter_array(list(muscles.keys()), "slow_twitch_ratio")
    

    # ===== 関節角度アドレス =====
    hip_flexion_r_qadr = model.jnt_qposadr[hip_flexion_r_id]
    hip_flexion_l_qadr = model.jnt_qposadr[hip_flexion_l_id]
    flex_extension_qadr = model.jnt_qposadr[flex_extension_id]
    ankle_angle_r_qadr = model.jnt_qposadr[ankle_angle_r_id]
    ankle_angle_l_qadr = model.jnt_qposadr[ankle_angle_l_id]
    knee_angle_r_qadr = model.jnt_qposadr[knee_angle_r_id]
    knee_angle_l_qadr = model.jnt_qposadr[knee_angle_l_id]

    joint_qadrs = {
        "hip_flexion_r": hip_flexion_r_qadr,
        "hip_flexion_l": hip_flexion_l_qadr,
        "flex_extension": flex_extension_qadr,
        "ankle_angle_r": ankle_angle_r_qadr,
        "ankle_angle_l": ankle_angle_l_qadr,
        "knee_angle_r": knee_angle_r_qadr,
        "knee_angle_l": knee_angle_l_qadr,
    }

    # ===== 制御パラメータ =====
    n_muscles = len(muscles)
    zero = np.zeros(n_muscles)

    Kp = x.get("Kp", zero)
    l0 = x.get("l0", zero)
    Kd = x.get("Kd", zero)
    v0 = x.get("v0", zero)
    Kf = x.get("Kf", zero)
    f0 = x.get("f0", zero)
    ff = x.get("ff", zero)

    # ===== シミュレーション初期化 =====
    data.qpos[:] = model.qpos0.copy()
    data.qvel[:] = 0
    data.qacc[:] = 0

    mj_forward(model, data)

    com_init_height = float(data.subtree_com[1, 2])

    dt = model.opt.timestep
    delay_steps = max(0, int(delay_time / dt))
    buffer_size = delay_steps + 1

    # ===== 神経伝達遅延用バッファ =====
    length_buffer = np.zeros((buffer_size, n_muscles))
    velocity_buffer = np.zeros((buffer_size, n_muscles))
    force_buffer = np.zeros((buffer_size, n_muscles))

    # ===== レンダリング設定 =====
    renderer = mujoco.Renderer(model, height=400, width=400)
    frames = []

    fps = 30
    frame_interval = 1.0 / fps
    next_frame_time = 0.0

    plot_names = list(muscles.keys())

    # ===== 筋ログ =====
    log_len = {name: [] for name in plot_names}
    log_target = {name: [] for name in plot_names}
    log_velocity = {name: [] for name in plot_names}
    log_u = {name: [] for name in plot_names}
    log_act = {name: [] for name in plot_names}
    log_force = {name: [] for name in plot_names}

    # ===== 関節角度ログ =====
    joint_angle_logs = {"dt": dt, **{name: [] for name in joint_qadrs}}

    # ===== 評価用ログ =====
    time_log = np.zeros(sim_steps)
    com_log = np.zeros((sim_steps, 3))
    head_com_log = np.zeros((sim_steps, 3))
    cop_log = np.full((sim_steps, 3), np.nan)
    margin_log = np.full(sim_steps, np.nan)
    total_Fz_log = np.zeros(sim_steps)

    limit_joints_log = np.zeros(sim_steps)
    limit_torque_log = np.zeros((sim_steps, len(limit_sensor_ids)))

    Edot_log = np.zeros(sim_steps)
    energy_log = np.zeros(sim_steps)

    fallen_log = np.zeros(sim_steps, dtype=bool)
    fall_cost_log = np.zeros(sim_steps)

    platform_pos_log = np.zeros(sim_steps)
    platform_vel_log = np.zeros(sim_steps)
    platform_vel_cmd_log = np.zeros(sim_steps)
    perturb_log = np.zeros(sim_steps, dtype=bool)

    total_Edot = 0.0
    fall_cost = 0.0
    fallen = False

    # ===== 外乱条件 =====
    perturb_duration = 0.4
    accel_duration = perturb_duration / 2.0

    perturb_step = int(perturb_duration / dt)

    # ランダム時刻の場合
    perturb_start_step = np.random.randint(1000, 2000)

    # 固定時刻の場合
    # perturb_start_step = 1500
    perturb_end_step = perturb_start_step + perturb_step

    perturb_acc = 1.0

    print(f"Perturb start time: {perturb_start_step * dt:.3f} s")
    print(f"Perturb end time: {perturb_end_step * dt:.3f} s")
    print(f"Perturb direction: {vector}")
    print(f"Delay time: {delay_time:.3f} s")

    # ===== tendon IDの取得 =====
    tendon_ids = np.empty(len(actuator_ids), dtype=int)

    for i, aid in enumerate(actuator_ids):

        if model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_TENDON:
            raise ValueError(f"Actuator '{model.actuator(aid).name}' is not a tendon-transmission actuator.")

        tendon_ids[i] = model.actuator_trnid[aid, 0]

    # ==========================================
    # シミュレーションループ
    # ==========================================
    for step in range(sim_steps):

        buf_idx = step % buffer_size

        # ===== 筋の状態量 =====
        l = data.actuator_length[actuator_ids]
        v = data.actuator_velocity[actuator_ids]
        f = data.actuator_force[actuator_ids]

        length_buffer[buf_idx] = l
        velocity_buffer[buf_idx] = v
        force_buffer[buf_idx] = f

        # ===== 神経伝達遅延 =====
        if step >= delay_steps:

            delayed_idx = (step - delay_steps) % buffer_size

            l_delayed = length_buffer[delayed_idx]
            v_delayed = velocity_buffer[delayed_idx]
            f_delayed = force_buffer[delayed_idx]

            u = controller(Kp, l0, l_delayed, Kd, v0, v_delayed, Kf, f0, f_delayed, ff)

        else:
            u = ff.copy()

        # ===== ノイズ =====
        if noise_std > 0.0:
            u += np.random.normal(0.0, noise_std * np.abs(u), size=u.shape)

        np.clip(u, 0.0, 1.0, out=u)

        # ===== 制御入力 =====
        data.ctrl[:] = 0.0
        data.ctrl[actuator_ids] = u

        # ===== 床面移動外乱 =====
        if perturb_start_step <= step < perturb_end_step:

            perturb_time = (step - perturb_start_step) * dt

            if perturb_time < accel_duration:
                # 前半0.2秒：加速
                platform_v = perturb_acc * perturb_time
            else:
                # 後半0.2秒：減速
                platform_v = perturb_acc * (perturb_duration - perturb_time)

            if vector == "back":
                data.qvel[platform_dof] = platform_v
            elif vector == "front":
                data.qvel[platform_dof] = -platform_v
            else:
                data.qvel[platform_dof] = 0.0

        else:
            data.qvel[platform_dof] = 0.0

        platform_vel_cmd_log[step] = data.qvel[platform_dof]

        # ===== 物理シミュレーション =====
        mj_step(model, data)

        # ===== CoMの取得 =====
        com = data.subtree_com[1].copy()
        head_com = data.xipos[head_id].copy()

        com_log[step] = com
        head_com_log[step] = head_com

        # ===== 関節限界の拘束モーメント =====
        limit_torque = data.sensordata[limit_sensor_adrs]

        # 閾値処理前の拘束モーメント
        limit_torque_log[step] = limit_torque

        # 10 N・mを超えた部分を評価
        tau_eff = np.maximum(np.abs(limit_torque) - 10.0, 0.0)
        limit_joints_log[step] = np.sum(tau_eff)

        # ===== 転倒判定 =====
        if float(com[2]) < 0.90 * com_init_height and not fallen:
            fall_cost = float(sim_steps - step)
            fallen = True

        # ===== 筋活性度 =====
        a = data.act[actuator_ids]

        # ===== 代謝エネルギー =====
        Edot = Wang2012(u, a, l, v, f, muscle_mass, l_opt, l_t, slow_twitch_ratio)

        total_Edot += Edot
        Edot_log[step] = Edot
        energy_log[step] = total_Edot * dt

        # ===== CoMマーカーの更新 =====
        if com_geom_id >= 0:
            model.geom_pos[com_geom_id] = com

        # ===== CoPの計算 =====
        contacts = []
        total_Fz = 0.0
        weighted_pos = np.zeros(3)

        for i in range(data.ncon):

            con = data.contact[i]
            g1, g2 = con.geom1, con.geom2

            name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1)
            name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2)

            contacts.append((name1, name2))

            pos = con.pos.copy()
            force = np.zeros(6)

            mujoco.mj_contactForce(model, data, i, force)

            # 接触座標系の法線方向力
            fz = force[0]

            if fz > 0:
                weighted_pos += pos * abs(fz)
                total_Fz += abs(fz)

        if total_Fz > 0:

            cop = weighted_pos / total_Fz
            cop[2] = 0.0

            if cop_geom_id >= 0:
                model.geom_pos[cop_geom_id] = cop
                model.geom_rgba[cop_geom_id] = np.array([0, 1, 0, 1])

            # CoPマージン
            if np.all(bos_site_ids >= 0):
                margin_log[step] = signed_cop_bos_margin(cop, data.site_xpos[bos_site_ids])

        else:

            cop = np.array([np.nan, np.nan, np.nan])

            if cop_geom_id >= 0:
                model.geom_rgba[cop_geom_id] = np.array([1, 0, 0, 1])

        # ===== 筋の色付け =====
        for tid, ui in zip(tendon_ids, u):
            model.tendon_rgba[tid] = np.array([float(ui), 0.0, float(1.0 - ui), 1.0])

        # ===== レンダリング（30 fps） =====
        if data.time + 1e-9 >= next_frame_time:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render())
            next_frame_time += frame_interval

        # ===== 全筋のログ保存 =====
        for i, name in enumerate(plot_names):
            log_len[name].append(l[i])
            log_target[name].append(l0[i])
            log_velocity[name].append(v[i])
            log_u[name].append(u[i])
            log_act[name].append(a[i])
            log_force[name].append(f[i])

        # ===== 関節角度のログ保存 =====
        for joint_name, qadr in joint_qadrs.items():
            joint_angle_logs[joint_name].append(np.rad2deg(data.qpos[qadr]))

        # ===== その他のログ保存 =====
        time_log[step] = data.time
        cop_log[step] = cop
        total_Fz_log[step] = total_Fz
        fallen_log[step] = fallen
        fall_cost_log[step] = fall_cost
        platform_pos_log[step] = data.qpos[platform_qadr]
        platform_vel_log[step] = data.qvel[platform_dof]
        perturb_log[step] = perturb_start_step <= step < perturb_end_step

    # ==========================================
    # シミュレーション終了
    # ==========================================

    # ===== 評価結果の出力 =====
    evaluation_logs = {
        "total_Edot": total_Edot,
        "total_energy": total_Edot * dt,
        "com_length": com_cost(com_log),
        "head_com_length": com_cost(head_com_log),
        "fall_cost": fall_cost,
        "fallen": fallen,
        "sim_steps": sim_steps,
        "limit_joints": limit_joints_log,
        "cop_margin": margin_log[500:],
    }

    print("\n========== Evaluation Results ==========")

    for key, value in evaluation_logs.items():
        print(f"{key}: {value}")

    print(f"Total joint limit cost: {np.sum(limit_joints_log):.6f}")
    print("========================================\n")

    # ===== ファイル名の設定 =====
    file_name = f"{model_name}_{opt_name}_{vector}_{camera}"

    # ==========================================
    # CSV保存
    # ==========================================

    csv_logs = {
        # ステップ・時刻
        "step": np.arange(sim_steps),
        "time": time_log,
        "time_start": np.arange(sim_steps) * dt,

        # 全身CoM
        "com_x": com_log[:, 0],
        "com_y": com_log[:, 1],
        "com_z": com_log[:, 2],

        # 頭部CoM
        "head_com_x": head_com_log[:, 0],
        "head_com_y": head_com_log[:, 1],
        "head_com_z": head_com_log[:, 2],

        # CoP
        "cop_x": cop_log[:, 0],
        "cop_y": cop_log[:, 1],
        "cop_z": cop_log[:, 2],

        # 接触法線方向力・CoPマージン
        "total_Fz": total_Fz_log,
        "cop_margin": margin_log,

        # 代謝エネルギー
        "Edot": Edot_log,
        "energy": energy_log,

        # 関節限界ペナルティ
        "limit_joints_cost": limit_joints_log,

        # 転倒
        "fallen": fallen_log,
        "fall_cost": fall_cost_log,

        # 外乱
        "perturb": perturb_log,
        "platform_pos": platform_pos_log,
        "platform_vel": platform_vel_log,
        "platform_vel_cmd": platform_vel_cmd_log,

        # 実験条件
        "perturb_direction": np.full(sim_steps, str(vector)),
        "perturb_start_time": np.full(sim_steps, perturb_start_step * dt),
        "perturb_end_time": np.full(sim_steps, perturb_end_step * dt),
        "perturb_acc": np.full(sim_steps, perturb_acc),
        "delay_time": np.full(sim_steps, delay_time),
        "noise_std": np.full(sim_steps, noise_std),
    }

    # ===== 関節角度をCSVに追加 =====
    for joint_name, values in joint_angle_logs.items():

        if joint_name == "dt":
            continue

        csv_logs[f"{joint_name}_angle"] = values

    # ===== 関節限界の拘束モーメントをCSVに追加 =====
    for i, sensor_id in enumerate(limit_sensor_ids):

        joint_id = model.sensor_objid[sensor_id]
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)

        csv_logs[f"{joint_name}_limit_torque"] = limit_torque_log[:, i]

    # ===== 全筋のログをCSVに追加 =====
    for name in plot_names:
        csv_logs[f"{name}_length"] = log_len[name]
        csv_logs[f"{name}_target"] = log_target[name]
        csv_logs[f"{name}_velocity"] = log_velocity[name]
        csv_logs[f"{name}_u"] = log_u[name]
        csv_logs[f"{name}_act"] = log_act[name]
        csv_logs[f"{name}_force"] = log_force[name]

    # ===== ログの長さを確認 =====
    for key, values in csv_logs.items():

        if len(values) != sim_steps:
            raise ValueError(f"Invalid log length: {key}, length={len(values)}, expected={sim_steps}")

    # ===== DataFrameの作成 =====
    df = pd.DataFrame(csv_logs)

    # ===== CSVファイルの保存 =====
    csv_dir = os.path.join("results", model_name, "logs")
    os.makedirs(csv_dir, exist_ok=True)

    csv_path = os.path.join(csv_dir, f"{file_name}_log.csv")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"[CSV] wrote {csv_path}")
    print(f"[CSV] Rows: {df.shape[0]}")
    print(f"[CSV] Columns: {df.shape[1]}")

    # ==========================================
    # 動画保存
    # ==========================================

    video_dir = os.path.join("results", model_name, "videos")
    os.makedirs(video_dir, exist_ok=True)

    video_path = os.path.join(video_dir, f"{file_name}.mp4")

    with imageio.get_writer(video_path, fps=fps, codec="libx264", pixelformat="yuv420p") as writer:
        for frame in frames:
            writer.append_data(frame)

    renderer.close()

    print(f"[render_video] wrote {video_path} ({len(frames)} frames)")

    # ==========================================
    # グラフ描画
    # ==========================================

    logs = [log_len, log_target, log_u, log_act, log_velocity]
    labels = ["Length", "Target Length", "Excitation(u)", "Activation(a)", "Velocity"]

    plot_name = f"{opt_name}_{vector}_{camera}"

    # 筋活動グラフ
    plot_muscle_length(model_name, sim_steps, plot_names, logs, labels, plot_name)

    # 関節角度グラフ
    for joint_name in joint_qadrs:
        plot_joint_angle(model_name, sim_steps, joint_name, joint_angle_logs, plot_name)