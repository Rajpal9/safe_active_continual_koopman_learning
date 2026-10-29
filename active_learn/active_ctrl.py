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
    #we wont have lifted states trajectory, instead just z
    dt = parms['dt']
    num_states = parms['state_dim']
    num_inputs = parms['ctrl_dim']
    N_lift = A.shape[0]
    u_star = np.zeros((H, num_inputs))

    control_reg = R_mpc ### control deviation from previous control inputs
    inv_control_reg = np.linalg.inv(R_mpc) ### precompute this 

    koopman_operator = KoopmanOperator(parms, model_koop_dnn, A, B, C)
    z = koopman_operator.lifting(x)
    adjoint = Adjoint(dt)

    task = Task(Q_mpc, R_mpc, QN_mpc, C)
    task.learn_weight = 100*inf_factor
    
    f_dx = [A for  i in range(H)]
    f_du = [B for  i in range(H)]

    z_ref_traj = np.zeros((N_lift,H))
    for i in range(H):
        z_ref_traj[:,i] = koopman_operator.lifting(ref_traj[:,i])

    lqr_policy = FiniteHorizonLQR(A, B, C, task.Q, task.R, task.Qf, parms, H) # instantiate a lqr controller
    lqr_policy.set_target_state(z_ref_traj) ## set target state to koopman observable state #need to change this

    ### forward sim the koopman dynamical system (here fdx, fdu is just Kx, Ku in a list)
    z_traj_list, ctrl_traj_list = koopman_operator.simulate(z, H, policy=lqr_policy) #trajectory is z predicted by the koopman model  
      
    z_traj = np.column_stack(z_traj_list)
    ctrl_traj = np.column_stack(ctrl_traj_list)

    l_dx = [task.ldx(z.reshape(-1,1), u.reshape(-1,1), x_r.reshape(-1,1)) for z, u, x_r in zip(z_traj.T, ctrl_traj.T, ref_traj.T)] #this would change as we donnt have lifted state trajectory
    l_du = [task.ldu(z.reshape(-1,1), u.reshape(-1,1)) for z, u in zip(z_traj.T, ctrl_traj.T)] #this would change as we donnt have lifted state trajectory                                                     

    mu_dz = lqr_policy.get_linearization_from_trajectory() #basically list of K #z_traj may not be needed

    rho_f = task.mdx(C @ z_traj[:,-1].reshape(-1,1)-ref_traj[:,-1].reshape(-1,1)) ### get terminal condition for adjoint
    rho = adjoint.simulate_adjoint(rho_f, l_dx, l_du, f_dx, f_du, mu_dz, H)

    # u_star = -np.dot(inv_control_reg, f_du[0].T.dot(rho[0])) + ctrl_traj_list[0].reshape(-1,1)
    z_lqr = np.zeros((H+1, N_lift))
    x_lqr = np.zeros((H+1, num_states))
    z_lqr[0,:] = z.reshape(-1,)
    x_lqr[0,:] = x.reshape(-1,)

    for i in range(H-1):
        u_star[i,:] = -np.dot(inv_control_reg, f_du[i].T.dot(rho[i])).reshape(-1,) + ctrl_traj_list[i]
        z_lqr[i+1,:] = np.matmul(z_lqr[i,:], A.T) + np.matmul(u_star[i,:], B.T)
        x_lqr[i+1,:] = np.matmul(z_lqr[i+1,:], C.T)

    return u_star, x_lqr

