import numpy as np
from active_learn.task_new import Task, Adjoint
import matplotlib.pyplot as plt
import scipy.linalg
from active_learn.lqr_new import FiniteHorizonLQR
from models.koop_operator import KoopmanOperator

import time

def active_learning_ctrl(H, parms, model_koop_dnn, x, ref_traj, Q_mpc, R_mpc, QN_mpc, A, B, C, inf_factor=1.0):
    times = {}
    t_start = time.time()
    
    dt = parms['dt']
    num_states = parms['state_dim']
    num_inputs = parms['ctrl_dim']
    N_lift = A.shape[0]
    
    inv_control_reg = np.linalg.inv(R_mpc)
    koopman_operator = KoopmanOperator(parms, model_koop_dnn, A, B, C)
    
    # Batch lifting
    t0 = time.time()
    states_to_lift = np.column_stack([x.reshape(-1,1), ref_traj])
    lifted_batch = koopman_operator.lifting_batch(states_to_lift)
    z = lifted_batch[:, 0]
    z_ref_traj = lifted_batch[:, 1:]
    times['lifting'] = time.time() - t0
    
    adjoint = Adjoint(dt)
    task = Task(Q_mpc, R_mpc, QN_mpc, C)
    task.learn_weight = 100 * inf_factor
    
    R_inv_BT = inv_control_reg @ B.T
    f_dx = [A for _ in range(H)]
    f_du = [B for _ in range(H)]
    
    # LQR setup
    t0 = time.time()
    lqr_policy = FiniteHorizonLQR(A, B, C, task.Q, task.R, task.Qf, parms, H)
    lqr_policy.set_target_state(z_ref_traj)
    # CRITICAL: Precompute gains once before simulation
    lqr_policy.precompute_gains()
    times['lqr_setup'] = time.time() - t0
    
    # Forward simulation - now just uses cached gains
    t0 = time.time()
    z_traj_list, ctrl_traj_list = koopman_operator.simulate(z, H, policy=lqr_policy)
    times['simulation'] = time.time() - t0
    
    t0 = time.time()
    z_traj = np.column_stack(z_traj_list)
    ctrl_traj = np.column_stack(ctrl_traj_list)
    x_traj = C @ z_traj
    times['array_ops'] = time.time() - t0
    
    # Cost gradients
    t0 = time.time()
    z_for_cost = z_traj[:, :H-1]
    x_for_cost = x_traj[:, :H-1]
    ref_for_cost = ref_traj[:, :H-1]
    
    l_dx = task.ldx_batch(z_for_cost, x_for_cost, ctrl_traj, ref_for_cost)
    l_du = task.ldu_batch(ctrl_traj)
    l_dx.append(task.ldx(z_traj[:, H-1:H], np.zeros((num_inputs, 1)), ref_traj[:, H-1:H]))
    l_du.append(task.ldu(z_traj[:, H-1:H], np.zeros((num_inputs, 1))))
    times['cost_gradients'] = time.time() - t0
    
    # LQR linearization - now instant since gains are cached
    # Get LQR linearization
    t0 = time.time()
    mu_dz_base = lqr_policy.get_linearization_from_trajectory()  # H-1 elements
    # Pad to H elements for adjoint compatibility
    mu_dz = mu_dz_base + [mu_dz_base[-1]]  # Duplicate last element
    times['lqr_linearization'] = time.time() - t0
    
    # Adjoint
    t0 = time.time()
    error_terminal = x_traj[:, -1:] - ref_traj[:, -1:]
    rho_f = task.mdx(error_terminal)
    rho = adjoint.simulate_adjoint(rho_f, l_dx, l_du, f_dx, f_du, mu_dz, H)
    times['adjoint'] = time.time() - t0
    
    # Control computation
    t0 = time.time()
    u_star = np.zeros((H, num_inputs))
    rho_array = np.column_stack(rho[:H-1])
    u_star[:H-1] = (-R_inv_BT @ rho_array + ctrl_traj).T
    x_lqr = x_traj.T
    times['control_update'] = time.time() - t0
    
    times['total'] = time.time() - t_start
    
    return u_star, x_lqr, times