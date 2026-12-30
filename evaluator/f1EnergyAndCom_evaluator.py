import numpy as np
from utils.com_cost import com_cost

def standing_evaluator(logs):
    total_Edot = logs["total_Edot"]
    sim_steps = logs["sim_steps"]
    com_log = logs["com_log"]
    head_com_log = logs["head_com_log"]
    fall_cost = logs["fall_cost"]
    limit_joints = logs["limit_joints"]
    cop_margin = logs["cop_margin"]

    # f1 = (1e1 * np.sum(limit_joints) + 1e-3 * (total_Edot)) / sim_steps + (fall_cost)
    f1 = (1e1 * np.sum(limit_joints) + 1e5 * com_cost(head_com_log)) / sim_steps + (fall_cost)
    # f1 = (np.sum(limit_joints) + 1e5 * com_cost(com_log)) / sim_steps + (fall_cost)
    # f1 = (1e5 * com_cost(head_com_log) + 1e3 * (fall_cost)) / sim_steps
    # f1 = (1e5 * com_cost(com_log) + 1e3 * (fall_cost)) / sim_steps
    # f1 = (1e-3 * (total_Edot) + 1e3 * (fall_cost)) / sim_steps
    # f1 = (1e5 * com_cost(com_log) + 1e-3 * (total_Edot) + 1e3 * (fall_cost)) / sim_steps

    # min_margin = np.nanmin(cop_margin)
    # f1 = (1e3 * np.exp(-1e1 * min_margin) + 1e3 * (fall_cost)) /sim_steps

    # min_margin = np.nanmin(cop_margin)
    # f1 = 1e2 * (0.1328 - min_margin) + (1e3 * (fall_cost)) /sim_steps

    return np.array([f1], dtype=float)