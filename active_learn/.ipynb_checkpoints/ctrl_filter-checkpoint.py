import numpy as np
import scipy.io
from control_files.nmpc_osqp_adapt import NonlinearMPCController

from dynamics.robot_selector import robot_selector
from dynamics.data_gen_robot import data_gen_robot_multi
from models.koop_model import lift

def constrained_ctrl_filter(controller_nmpc, u_lqr, x_lqr, z0):

    # OSQP solver setting

    controller_nmpc.solve_to_convergence(x_lqr, u_lqr, z0, controller_nmpc.z_init, controller_nmpc.u_init, max_iter = 1, eps = 1e-3)
    controller_nmpc.update_initial_guess_()
    u = controller_nmpc.cur_u[0,:]

    return u




