# safe_active_continual_koopman_learning

This is the code repository for the paper titled "**SACK: Safe Active Continual Koopman Learning for Uncertain Systems with Contractive Guarantees**". 

The original paper can be found at https:[//journals.sagepub.com/eprint/4CDXT9UJZYPBE6MJMIQ6/full](https://arxiv.org/abs/2605.09659). 


If you use the code in the academic context, please cite:
- [Singh R, Sah CK, Keshavan J. Adaptive Koopman embedding for robust control of nonlinear dynamical systems. The International Journal of Robotics Research. 2025;0(0). doi:10.1177/02783649251341907](https://arxiv.org/abs/2605.09659)

In this work, we propose SACK, a unified framework for continual adaptive Koopman learning that enables safe and efficient online refinement of learned models during task execution. A Koopman model is first learned offline and subsequently refined online through a contractive adaptation law, which provides theoretical convergence guarantees under distributional shifts and model uncertainty. To improve data efficiency and accelerate model refinement, the adaptation mechanism is integrated with an active learning strategy that drives the system to collect informative data while accomplishing task objectives. The resulting control problem is formulated as a nonconvex optimization problem incorporating both active learning objectives and safety constraints. We further derive theoretical bounds on model approximation error and show how these bounds can be incorporated within a robust Model Predictive Control (MPC) framework to provide formal safety guarantees. To reduce conservatism in practice, we also introduce a conformal prediction-based tightening mechanism that calibrates safety margins online from observed residuals. Extensive simulation and experimental studies demonstrate efficacy of the proposed scheme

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
│   ├── manip_sack.ipynb               # Safe Active Continual Koopman (Proposed)
│   └── manip_result_comp.ipynb        # Comparison
│
├── planar_quad_*.ipynb                     # Planar quadrotor experiments
│   ├── planar_quad_base.ipynb              # Base Koopman-MPC with No adaptation
│   ├── planar_quad_base_model_gen.ipynb    # Offline Koopman Model Generation
│   ├── planar_quad_adap_active_edmd.ipynb  # Active Koopman  (AcK - Abraham et al 2019)
│   ├── planar_quad_NAK.ipynb               # Neural Adaptive Koopman (NAK - Singh et al 2025) 
│   ├── planar_quad_sack.ipynb              # Safe Active Continual Koopman (Proposed) for Single Planar Quad
│   ├── planar_quad_sack_two_quads.ipynb    # Safe Active Continual Koopman (Proposed) for Two Planar Quads
│   └── planar_quad_result_comp.ipynb        # Comparison
│
└── README.md
```

The tree lists representative source files and groups similarly named files and directories with brace notation for readability. Generated binaries, notebook checkpoints, and individual experiment artifacts are omitted.
