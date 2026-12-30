import numpy as np
import inspect
from optim.cma_es import CMA_ES
from render.render import render_video
from controller.Standing_Controller import standing_controller
from evaluator.f1EnergyAndCom_evaluator import standing_evaluator
from x0_myolegs26 import *
from x0_myolegs32 import *

if __name__ == "__main__":

    # model_path = "myo_sim\models\leg\myolegs26_v1.xml"
    # model_path = "myo_sim\models\leg\myolegs32_v1.xml"
    # model_path = "myo_sim\models\leg\myolegs32_perturb.xml"
    model_path = "myo_sim\models\leg\myolegs32_perturb_xz.xml"
    # model_name = "myolegs26_standing_v11(cma-es)"
    model_name = "myolegs32_standing_v67(cma-es)"
    # model_name = "myolegs32_perturb_xz_v45_rps(cma-es)"
    # muscles = myolegs26_v0
    muscles = myolegs32_v19

    sim_steps = 3000
    sigma0 = 0.01
    popsize = 112
    maxiter = 10000
    delay_time = 0.10
    noise_std = 0.00
    n_jobs = 56
    symmetry = True

    controller = standing_controller
    evaluator = standing_evaluator

    optimizer = CMA_ES(
        model_path=model_path,
        muscles=muscles,
        controller=controller,
        evaluator=evaluator,
        sim_steps=sim_steps,
        model_name=model_name,
    )

    result = optimizer.optimize(
        sigma0=sigma0,
        maxiter=maxiter,
        popsize=popsize,
        delay_time=delay_time,
        noise_std=noise_std,
        n_jobs=n_jobs,
        symmetry=symmetry,
    )

    best_params = result["params"]
    best_fitness = result["fitness"]

    print(
        f"model_path: {model_path}\n"
        f"model_name: {model_name}\n"
        f"sim_steps:  {sim_steps}\n"
        f"sigma0:     {sigma0}\n"
        f"popsize:    {popsize}\n"
        f"maxiter:    {maxiter}\n"
        f"delay_time: {delay_time}\n"
        f"noise_std:  {noise_std}\n"
        f"n_jobs:     {n_jobs}\n"
        f"symmetry:   {symmetry}\n"
    )

    print("===== Controller source code =====")
    print(inspect.getsource(evaluator))
    print("==================================")

    cameras = ["front_view", "side_view"]

    for i, (params, fitness) in enumerate(zip(best_params, best_fitness), start=1):

        fit_text = "_".join(
            f"f{j+1}_{value}"
            for j, value in enumerate(fitness)
        )

        opt_name = f"{fit_text}_res{i}"

        for camera in cameras:
            # render_video(
            #     model_path=model_path,
            #     x=params,
            #     muscles=muscles,
            #     controller=controller,
            #     sim_steps=sim_steps,
            #     model_name=model_name,
            #     delay_time=delay_time,
            #     noise_std=noise_std,
            #     camera=camera,
            #     opt_name=opt_name,
            #     vector="front"
            # )

            # render_video(
            #     model_path=model_path,
            #     x=params,
            #     muscles=muscles,
            #     controller=controller,
            #     sim_steps=sim_steps,
            #     model_name=model_name,
            #     delay_time=delay_time,
            #     noise_std=noise_std,
            #     camera=camera,
            #     opt_name=opt_name,
            #     vector="back"
            # )

            render_video(
                model_path=model_path,
                x=params,
                muscles=muscles,
                controller=controller,
                sim_steps=sim_steps,
                model_name=model_name,
                delay_time=delay_time,
                noise_std=noise_std,
                camera=camera,
                opt_name=opt_name,
                vector="None"
            )

        print(f"\n[Solution {i}]")

        for j, value in enumerate(fitness, start=1):
            print(f"f{j}: {value}")

        print("l0:", params.get("l0"))
        print("Kp:", params.get("Kp"))
        print("Kd:", params.get("Kd"))
        print("ff:", params.get("ff"))