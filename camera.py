import mujoco
import mujoco.viewer

# model = mujoco.MjModel.from_xml_path("myo_sim/gait10dof18musc/gait10dof18musc_cvt5.xml")
# model = mujoco.MjModel.from_xml_path("myo_sim/gait2354/gait2354_simbody_cvt3.xml")
# model = mujoco.MjModel.from_xml_path("myo_sim/torso/myotorso_abdomen.xml")
model = mujoco.MjModel.from_xml_path("myo_sim\models\leg\myolegs32_xz.xml")
data = mujoco.MjData(model)

# キーフレーム初期化
data.qpos[:] = model.qpos0
data.qvel[:] = 0
data.qacc[:] = 0

ankle_angle_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_r")
ankle_angle_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_l")
data.qpos[ankle_angle_r_id] = 0.349
data.qpos[ankle_angle_l_id] = 0.349

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
