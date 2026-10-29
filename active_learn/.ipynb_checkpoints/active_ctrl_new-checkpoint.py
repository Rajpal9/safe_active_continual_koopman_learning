import numpy as np
# from koopman_operator import KoopmanOperator

# from robot_3R import dynamics_3R, forward_map_3R

from active_learn.task import Task, Adjoint
import matplotlib.pyplot as plt
import scipy.linalg
from active_learn.lqr_copy import FiniteHorizonLQR
# from quatmath import euler2mat 
from models.koop_operator import KoopmanOperator

def active_learning_ctrl(H, parms, model_koop_dnn, x, ref_traj, Q_mpc, R_mpc, QN_mpc, A, B, C, inf_factor=1.0):
    dt = parms['dt']
    num_states = parms['state_dim']
    num_inputs = parms['ctrl_dim']
    N_lift = A.shape[0]
    
    control_reg = R_mpc
    inv_control_reg = np.linalg.inv(R_mpc)
    
    koopman_operator = KoopmanOperator(parms, model_koop_dnn, A, B, C)
    
    # OPTIMIZATION 1: Batch lift current state + reference trajectory
    states_to_lift = np.column_stack([x.reshape(-1,1), ref_traj])
    lifted_batch = koopman_operator.lifting_batch(states_to_lift)
    
    z = lifted_batch[:, 0]
    z_ref_traj = lifted_batch[:, 1:]
    
    adjoint = Adjoint(dt)
    task = Task(Q_mpc, R_mpc, QN_mpc, C)
    task.learn_weight = 100 * inf_factor
    
    # OPTIMIZATION 2: Precompute constant matrices
    R_inv_BT = inv_control_reg @ B.T
    
    f_dx = [A for _ in range(H)]
    f_du = [B for _ in range(H)]
    
    # LQR policy
    lqr_policy = FiniteHorizonLQR(A, B, C, task.Q, task.R, task.Qf, parms, H)
    lqr_policy.set_target_state(z_ref_traj)
    
    # Forward simulation
    z_traj_list, ctrl_traj_list = koopman_operator.simulate(z, H, policy=lqr_policy)
    
    z_traj = np.column_stack(z_traj_list)  # (N_lift, H+1)
    ctrl_traj = np.column_stack(ctrl_traj_list)  # (m, H-1)
    
    # OPTIMIZATION 3: Compute x_traj ONCE from z_traj
    x_traj = C @ z_traj  # (num_states, H+1) - do this ONCE!
    
    # Now use x_traj instead of repeatedly doing C @ z_traj
    # Compute errors ONCE
    errors = x_traj - ref_traj  # (num_states, H) - vectorized!
    
    # Cost gradients using pre-computed x_traj
    l_dx = [task.ldx_with_x(z_traj[:, i:i+1], ctrl_traj[:, i:i+1], 
                            ref_traj[:, i:i+1], x_traj[:, i:i+1]) 
            for i in range(H-1)]
    l_dx.append(task.ldx_with_x(z_traj[:, H-1:H], np.zeros((num_inputs, 1)), 
                                ref_traj[:, H-1:H], x_traj[:, H-1:H]))
    
    l_du = [task.ldu(z_traj[:, i:i+1], ctrl_traj[:, i:i+1]) 
            for i in range(H-1)]
    l_du.append(task.ldu(z_traj[:, H-1:H], np.zeros((num_inputs, 1))))
    
    # Get LQR linearization
    mu_dz = lqr_policy.get_linearization_from_trajectory()
    
    # Terminal condition - use pre-computed error
    rho_f = task.mdx(errors[:, -1:])  # No need for C @ z_traj - ref_traj
    
    # Backward adjoint pass
    rho = adjoint.simulate_adjoint(rho_f, l_dx, l_du, f_dx, f_du, mu_dz, H)
    
    # OPTIMIZATION 4: Vectorize control computation
    u_star = np.zeros((H, num_inputs))
    
    rho_array = np.column_stack(rho[:H-1])  # (N_lift, H-1)
    u_star[:H-1] = (-R_inv_BT @ rho_array + ctrl_traj).T  # (H-1, m)
    
    # OPTIMIZATION 5: Return pre-computed x_traj
    x_lqr = x_traj.T  # (H+1, num_states) - already computed!
    
    return u_star, x_lqr


