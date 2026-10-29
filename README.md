# safe_active_continual_koopman_learning

This is the code repository for the paper titled "**SACK: Safe Active Continual Koopman Learning for Uncertain Systems with Contractive Guarantees**". 

The original paper can be found at https:[//journals.sagepub.com/eprint/4CDXT9UJZYPBE6MJMIQ6/full](https://arxiv.org/abs/2605.09659). 


If you use the code in the academic context, please cite:
- [Singh R, Sah CK, Keshavan J. Adaptive Koopman embedding for robust control of nonlinear dynamical systems. The International Journal of Robotics Research. 2025;0(0). doi:10.1177/02783649251341907](https://arxiv.org/abs/2605.09659)

In this work, we propose SACK, a unified framework for continual adaptive Koopman learning that enables safe and efficient online refinement of learned models during task execution. A Koopman model is first learned offline and subsequently refined online through a contractive adaptation law, which provides theoretical convergence guarantees under distributional shifts and model uncertainty. To improve data efficiency and accelerate model refinement, the adaptation mechanism is integrated with an active learning strategy that drives the system to collect informative data while accomplishing task objectives. The resulting control problem is formulated as a nonconvex optimization problem incorporating both active learning objectives and safety constraints. We further derive theoretical bounds on model approximation error and show how these bounds can be incorporated within a robust Model Predictive Control (MPC) framework to provide formal safety guarantees. To reduce conservatism in practice, we also introduce a conformal prediction-based tightening mechanism that calibrates safety margins online from observed residuals. Extensive simulation and experimental studies demonstrate efficacy of the proposed scheme
