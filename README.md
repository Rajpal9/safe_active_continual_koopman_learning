<div align='center'>
<h2 align="center"> SACK: Safe Active Continual Koopman Learning for Uncertain Systems with Contractive Guarantees</h2>

<a href="mailto:chandanks@iisc.ac.in">Chandan Kumar Sah</a>,
<a href="mailto:rajpalsingh@iisc.ac.in">Rajpal Singh</a>,
<a href="mailto:kjishnu@iisc.ac.in">Jishnu Keshavan</a>

<h3 align="center"> DACAS Lab, Indian Institute of Science, Bangalore</h3>


[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv)](https://arxiv.org/abs/2605.09659)
[![Project Page](https://img.shields.io/badge/Project-Website-blue)](https://cks0314.github.io/ASACK_project_page/)
[![Videos](https://img.shields.io/badge/Videos-Demos-red?logo=youtube)](https://www.youtube.com/watch?v=_H0cUv_ueOc&t=13s)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
 

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/manip_corridor.gif" width="100%" alt="Manipulator moving through a safe corridor with 60% change in mass of all links"/>
      <p align="left"><strong>Manipulator within corridor:</strong> 60% change in mass of all links.</p>
    </td>
    <td align="center" width="50%">
      <img src="./assets/manip_no_corridor.gif" width="100%" alt="Manipulator trajectory without a corridor with 60% change in mass of all links"/>
      <p align="left"><strong>Manipulator without corridor:</strong> 60% change in mass of all links.</p>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/single_quad.gif" width="100%" alt="Planar quadrotor moving through an obstacle field with 30% change in mass and 5 m/s of wind"/>
      <p align="left"><strong>Single planar quadrotor:</strong> Obstacle field, 30% mass change, and 5 m/s wind.</p>
    </td>
    <td align="center" width="50%">
      <img src="./assets/two_quad_animation_unc.gif" width="100%" alt="Two planar quadrotors moving through an obstacle field with 20% change in mass and 3 m/s of wind"/>
      <p align="left"><strong>Two planar quadrotors:</strong> Obstacle field, 20% mass change, and 3 m/s wind.</p>
    </td>
  </tr>
</table>

</div>

## 📃 Abstract
Koopman operator theory provides a powerful framework for representing nonlinear dynamics through a linear operator acting on lifted observables, enabling the use of linear control techniques for nonlinear systems. However, Koopman models are typically learned from data and often degrade in performance under model uncertainty and distributional shifts between training and deployment. Although several works have explored online adaptation to address this issue, many rely on neural network-based updates that introduce significant computational overhead and lack formal safety guarantees, limiting their suitability for real-time and safety-critical robotic applications. In this work, we propose SACK, a unified framework for continual adaptive Koopman learning that enables safe and efficient online refinement of learned models during task execution. A Koopman model is first learned offline and subsequently refined online through a contractive adaptation law, which provides theoretical convergence guarantees under distributional shifts and model uncertainty. To improve data efficiency and accelerate model refinement, the adaptation mechanism is integrated with an active learning strategy that drives the system to collect informative data while accomplishing task objectives. The resulting control problem is formulated as a nonconvex optimization problem incorporating both active learning objectives and safety constraints. We further derive theoretical bounds on model approximation error and show how these bounds can be incorporated within a robust Model Predictive Control (MPC) framework to provide formal safety guarantees. To reduce conservatism in practice, we also introduce a conformal prediction-based tightening mechanism that calibrates safety margins online from observed residuals. Extensive simulation and experimental studies demonstrate efficacy of the proposed scheme.

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#motivation">Motivation</a></li>
    <li><a href="#key-contributions">Key contributions</a></li>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#repository-structure">Repository structure</a></li>
    <li><a href="#citation">Citation</a></li>
  </ol>
</details>

## Motivation

Robots deployed outside their training distribution must continually refine their dynamics models as operating conditions change. However, effective adaptation requires **informative closed-loop data**, while obtaining such data often requires exploratory actions that can be unsafe when the model is still inaccurate.

**SACK (Safe Active Continual Koopman Learning)** addresses this learning-safety tension by coupling three components within a single closed-loop framework: online Koopman adaptation, active information acquisition, and safety-aware control. The controller actively seeks trajectories that improve model identifiability, while accounting for the evolving model uncertainty to maintain safety during adaptation.

## Key contributions

- **Contractive continual Koopman learning:** A closed-form recursive update for the Koopman operator with exponential convergence under persistent excitation and bounded-error guarantees for time-varying dynamics.
- **Information-driven adaptation:** A D-optimal active-learning objective explicitly connected to the regressor Gramian governing adaptation convergence, allowing the controller to seek data that accelerate model refinement.
- **Safety during learning:** Model-error bounds are propagated into tightened CBF-MPC constraints for deterministic safety, with conformal residual calibration providing a less conservative data-driven alternative.
- **Extensive robotic validation:** Evaluation across 3R and 7-DoF manipulators, single and multi-agent quadrotors, and TurtleBot3 hardware under large parametric shifts, external disturbances, sim-to-real mismatch, and unmodeled hardware effects.

## Repository Structure

```text
safe_active_continual_koopman_learning/
├── active_learn/                      # Active learning, task, and feedback-control code
│   ├── active_ctrl.py
│   ├── active_lqr_ctrl.py
│   ├── ctrl_filter.py
│   ├── lqr.py
│   └──── task.py
│
│
├── acados_models/                     # Acados model configurations and generated solver code
│   └── test_postfix/
│
├── c_generated_code/                  # Generated C code for Acados MPC solvers
│   ├── koopman_active_cbf_1_{constraints,cost,model}/
│   ├── koopman_active_cbf_2_{constraints,cost,model}/
│   └── koopman_manip_cbf_joint_{constraints,cost,model}/
│
├── control_files/                     # MPC and safety-constrained control implementations
│   ├── bmpc_osqp_adapt.py
│   ├── koopman_active_mpc_acados.py
│   ├── koopman_mpc_acados.py
│   ├── koopman_mpc_acados_obs_avoid_cbf.py   
│   ├── mpc_utils.py
│   └── profiling_tools.py
│
├── core/                              # Koopman learning and adaptation methods
│   ├── adapt_net.py
│   ├── adapt_net_linear.py
│   ├── koopman_core.py
│   ├── koopman_core_linear.py
│   ├── koopman_edmd.py
│   └── util.py
│
├── datasets/                          # System input/state data and reference-path data
│   ├── manipulator_{input,state}_data.npy  # Datasets for Manipulators
│   ├── quad_{input,state}_data.npy         # Datasets for Planar Quad
│   ├── data_utils.py                       # Utilities for the datset
│   └── paths/                         # Paths for testing dynamic obstacle avoidance
│       ├── t_eval_dyn_obs.npy
│       ├── x_ref1_dyn_obs.npy
│       └── x_ref2_dyn_obs.npy
│
├── dynamics/                          # System dynamics, robot models, and trajectory generation
│   ├── robot_models/                  # robot model definitions
│   ├── TrajGen/                       # Utilities for Trajectory Generation
│   │   ├── trajGen.py
│   │   └── trajutils.py
│   ├── controller_2d.py
│   ├── data_gen_robot.py
│   ├── params_2d.py
│   ├── path_generator.py
│   ├── quadrotor_2d.py
│   ├── quadsim_2d.py
│   └── robot_selector.py
│
├── models/                            # Koopman model and operator definitions
│   ├── koop_model.py
│   └── koop_operator.py
│
├── paths/                             # Path planning, reference paths, and corridor utilities
│   ├── quad_paths/                    # Planar quadrotor reference trajectories
│   ├── manipulator_corridor.py
│   ├── metrics.py
│   ├── path_planner_2d.py
│   ├── paths.py
│   ├── rrt_planner.py
│   └── utils.py
│
├── results/                           # Experiment outputs, plots, and result 
│
├── saved_models/                      # Saved learned models and model-error data
│
├── visualization/                     # Plotting and animation utilities
│   ├── animation.py
│   └── plotting.py
│
├── acados_ocp.json                    # Acados optimal-control problem configuration
│
├── manip_*.ipynb                      # Manipulator experiments
│   ├── manip_base.ipynb               # Base Koopman-MPC with No adaptation
│   ├── manip_model_gen.ipynb          # Offline Koopman Model Generation
│   ├── manip_adap_active_edmd.ipynb   # Active Koopman  (AcK - Abraham et al 2019)
│   ├── manip_nak.ipynb                # Neural Adaptive Koopman (NAK - Singh et al 2025) 
│   └──manip_sack.ipynb               # Safe Active Continual Koopman (Proposed)
│
├── planar_quad_*.ipynb                     # Planar quadrotor experiments
│   ├── planar_quad_base.ipynb              # Base Koopman-MPC with No adaptation
│   ├── planar_quad_base_model_gen.ipynb    # Offline Koopman Model Generation
│   ├── planar_quad_adap_active_edmd.ipynb  # Active Koopman  (AcK - Abraham et al 2019)
│   ├── planar_quad_NAK.ipynb               # Neural Adaptive Koopman (NAK - Singh et al 2025) 
│   ├── planar_quad_sack.ipynb              # Safe Active Continual Koopman (Proposed) for Single Planar Quad
│   └── planar_quad_sack_two_quads.ipynb    # Safe Active Continual Koopman (Proposed) for Two Planar Quads
│
└── README.md
```

The tree lists representative source files and groups similarly named files and directories with brace notation for readability. Generated binaries, notebook checkpoints, and individual experiment artifacts are omitted.



## Citation

```bibtex
@article{sah2026asack,
  title={ASACK: Adaptive Safe Active Continual Koopman Learning for Uncertain Systems with Contractive Guarantees},
  author={Sah, Chandan Kumar and Singh, Rajpal and Keshavan, Jishnu},
  journal={arXiv preprint arXiv:2605.09659},
  year={2026}
}
