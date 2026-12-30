from dataclasses import dataclass
import numpy as np


# ==========================================================
# Muscle parameter class
# ==========================================================

from dataclasses import dataclass


# ==========================================================
# Muscle parameter class for MyoLeg26
# ==========================================================

@dataclass
class MuscleParameters:

    # maximum isometric force [N]
    #
    # MyoLeg26:
    #   actuator_gainprm[:, 2]
    f_max: float

    # MuJoCo optimal muscle length L0 [m]
    #
    # calculated from:
    #
    #   L0 = (length_max - length_min)
    #        / (r_max - r_min)
    #
    # where:
    #   r_min, r_max = actuator_gainprm[:, 0:2]
    #   length_min, length_max = actuator_lengthrange
    #
    # NOTE:
    # This is the MuJoCo muscle-model parameter L0.
    # It is not necessarily identical to the physiological
    # optimal_fiber_length used in OpenSim.
    l_opt: float

    # maximum contraction velocity [L0 / s]
    #
    # MyoLeg26:
    #   actuator_gainprm[:, 6]
    v_max: float

    # slow twitch fiber ratio [0-1]
    #
    # MyoLeg26 itself does not contain this parameter.
    # Values are supplied from external physiological /
    # OpenSim metabolic-model data.
    # cf. https://github.com/opensim-org/opensim-models/blob/master/Tutorials/Design_to_Reduce_Metabolic_Cost/Scripts/metabolicsSlowTwitchRatios_Gait2392.txt
    slow_twitch_ratio: float

    # muscle mass [kg]
    #
    # Used in the metabolic energy model.
    #
    # NOTE:
    # MyoLeg26 itself does not explicitly contain
    # physiological muscle mass.
    #
    # If estimated from:
    #
    #   muscle_mass = (f_max / specific_tension) * density * l_opt
    #   specific_tension = 0.25e6 [N/m^2]
    #   density = 1059.7 [kg/m^3]
    #
    # care is required because MuJoCo L0 is not necessarily
    # identical to physiological optimal fiber length.
    # cf. https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1Umberger2010MuscleMetabolicsProbe__MetabolicMuscleParameter.html
    muscle_mass: float

    # MuJoCo constant tendon-length equivalent LT [m]
    #
    # calculated from:
    #
    #   LT = length_min - r_min * L0
    #
    # MuJoCo normalized contractile-element length:
    #
    #   l_ce_norm = (l_MTU - LT) / L0
    #
    # NOTE:
    # This is NOT necessarily identical to the physiological
    # tendon_slack_length used in OpenSim.
    l_t: float


# ==========================================================
# MyoLeg26 muscle parameters
#
# IMPORTANT:
# right and left muscles are intentionally stored separately
# because future asymmetric parameter tuning may be required.
#
# NOTE:
# - f_max, l_opt, v_max, and l_t are based on the
#   MyoLeg26 MuJoCo muscle model.
# - slow_twitch_ratio is supplied externally.
# - muscle_mass is a parameter for the metabolic model
#   and should not automatically be interpreted as a
#   directly measured physiological muscle mass.
# ==========================================================


muscle_data = {

    # ======================================================
    # hamstrings
    # ======================================================

    "hamstrings_r": MuscleParameters(
        f_max=2472.79,
        l_opt=0.140023,
        v_max=10.0,
        slow_twitch_ratio=0.499,
        muscle_mass=1.467673794,
        l_t=0.328164,
    ),

    "hamstrings_l": MuscleParameters(
        f_max=2472.79,
        l_opt=0.140023,
        v_max=10.0,
        slow_twitch_ratio=0.499,
        muscle_mass=1.467673794,
        l_t=0.328164,
    ),


    # ======================================================
    # bifemsh
    # ======================================================

    "bifemsh_r": MuscleParameters(
        f_max=635.857,
        l_opt=0.074531,
        v_max=10.0,
        slow_twitch_ratio=0.529,
        muscle_mass=0.200881217,
        l_t=0.142689,
    ),

    "bifemsh_l": MuscleParameters(
        f_max=635.857,
        l_opt=0.074531,
        v_max=10.0,
        slow_twitch_ratio=0.529,
        muscle_mass=0.200881217,
        l_t=0.142689,
    ),


    # ======================================================
    # glutmax
    # ======================================================

    "glut_max_r": MuscleParameters(
        f_max=1394.27,
        l_opt=0.096556,
        v_max=10.0,
        slow_twitch_ratio=0.550,
        muscle_mass=0.570649019,
        l_t=0.150590,
    ),

    "glut_max_l": MuscleParameters(
        f_max=1394.27,
        l_opt=0.096556,
        v_max=10.0,
        slow_twitch_ratio=0.550,
        muscle_mass=0.570649019,
        l_t=0.150590,
    ),


    # ======================================================
    # iliopsoas
    # ======================================================

    "iliopsoas_r": MuscleParameters(
        f_max=2217.785,
        l_opt=0.061685,
        v_max=10.0,
        slow_twitch_ratio=0.500,
        muscle_mass=0.579885082,
        l_t=0.193556,
    ),

    "iliopsoas_l": MuscleParameters(
        f_max=2217.785,
        l_opt=0.061685,
        v_max=10.0,
        slow_twitch_ratio=0.500,
        muscle_mass=0.579885082,
        l_t=0.193556,
    ),


    # ======================================================
    # rectfem
    # ======================================================

    "rect_fem_r": MuscleParameters(
        f_max=835.977,
        l_opt=0.095239,
        v_max=10.0,
        slow_twitch_ratio=0.387,
        muscle_mass=0.337483140,
        l_t=0.353171,
    ),

    "rect_fem_l": MuscleParameters(
        f_max=835.977,
        l_opt=0.095239,
        v_max=10.0,
        slow_twitch_ratio=0.387,
        muscle_mass=0.337483140,
        l_t=0.353171,
    ),


    # ======================================================
    # vasti
    # ======================================================

    "vasti_r": MuscleParameters(
        f_max=4984.215,
        l_opt=0.059520,
        v_max=10.0,
        slow_twitch_ratio=0.484,
        muscle_mass=1.257484429,
        l_t=0.163548,
    ),

    "vasti_l": MuscleParameters(
        f_max=4984.215,
        l_opt=0.059520,
        v_max=10.0,
        slow_twitch_ratio=0.484,
        muscle_mass=1.257484429,
        l_t=0.163548,
    ),


    # ======================================================
    # gastroc
    # ======================================================

    "gastroc_r": MuscleParameters(
        f_max=2184.555,
        l_opt=0.142801,
        v_max=10.0,
        slow_twitch_ratio=0.546,
        muscle_mass=1.322321800,
        l_t=0.349982,
    ),

    "gastroc_l": MuscleParameters(
        f_max=2184.555,
        l_opt=0.142801,
        v_max=10.0,
        slow_twitch_ratio=0.546,
        muscle_mass=1.322321800,
        l_t=0.349982,
    ),


    # ======================================================
    # soleus
    # ======================================================

    "soleus_r": MuscleParameters(
        f_max=3732.43,
        l_opt=0.089441,
        v_max=10.0,
        slow_twitch_ratio=0.759,
        muscle_mass=1.415048233,
        l_t=0.222735,
    ),

    "soleus_l": MuscleParameters(
        f_max=3732.43,
        l_opt=0.089441,
        v_max=10.0,
        slow_twitch_ratio=0.759,
        muscle_mass=1.415048233,
        l_t=0.222735,
    ),


    # ======================================================
    # tibant
    # ======================================================

    "tib_ant_r": MuscleParameters(
        f_max=2814.985,
        l_opt=0.066898,
        v_max=10.0,
        slow_twitch_ratio=0.721,
        muscle_mass=0.798237534,
        l_t=0.252997,
    ),

    "tib_ant_l": MuscleParameters(
        f_max=2814.985,
        l_opt=0.066898,
        v_max=10.0,
        slow_twitch_ratio=0.721,
        muscle_mass=0.798237534,
        l_t=0.252997,
    ),


    # ======================================================
    # ercspn
    # ======================================================

    "ercspn_r": MuscleParameters(
        f_max=2478.915,
        l_opt=0.171960,
        v_max=10.0,
        slow_twitch_ratio=0.600,
        muscle_mass=1.806891178,
        l_t=-0.007620,
    ),

    "ercspn_l": MuscleParameters(
        f_max=2478.915,
        l_opt=0.171960,
        v_max=10.0,
        slow_twitch_ratio=0.600,
        muscle_mass=1.806891178,
        l_t=-0.007620,
    ),


    # ======================================================
    # intobl
    # ======================================================

    "intobl_r": MuscleParameters(
        f_max=973.4055,
        l_opt=0.149095,
        v_max=10.0,
        slow_twitch_ratio=0.560,
        muscle_mass=0.615176591,
        l_t=0.032028,
    ),

    "intobl_l": MuscleParameters(
        f_max=973.4055,
        l_opt=0.149095,
        v_max=10.0,
        slow_twitch_ratio=0.560,
        muscle_mass=0.615176591,
        l_t=0.032028,
    ),


    # ======================================================
    # extobl
    # ======================================================

    "extobl_r": MuscleParameters(
        f_max=849.607,
        l_opt=0.253588,
        v_max=10.0,
        slow_twitch_ratio=0.580,
        muscle_mass=0.913250053,
        l_t=0.041729,
    ),

    "extobl_l": MuscleParameters(
        f_max=849.607,
        l_opt=0.253588,
        v_max=10.0,
        slow_twitch_ratio=0.580,
        muscle_mass=0.913250053,
        l_t=0.041729,
    ),
}

# ==========================================================
# utility function
#
# convert dictionary-based parameters into NumPy arrays
# for vectorized computation
# ==========================================================

def get_parameter_array(muscle_names, parameter_name):

    return np.array([
        getattr(muscle_data[name], parameter_name)
        for name in muscle_names
    ])

def get_pairs():

    pairs = []

    for name in muscle_data.keys():

        if name.endswith("_r"):

            left_name = name[:-2] + "_l"

            if left_name in muscle_data:
                pairs.append((name, left_name))

    return pairs

def get_right_muscles():

    return [
        m
        for m in muscle_data.keys()
        if m.endswith("_r")
    ]
    
def get_left_muscles():

    return [
        m
        for m in muscle_data.keys()
        if m.endswith("_l")
    ]