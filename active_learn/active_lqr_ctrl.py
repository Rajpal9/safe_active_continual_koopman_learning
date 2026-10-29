import numpy as np
import matplotlib.pyplot as plt
from task import Task, Adjoint
import lqr

class active_u_LQR(object):

    def __init__(self, parms, koopman_model):
        self.parms = parms
        self.koopman = koopman_model


    def active_ctrl(self, x, x_d):
        """
        This function computes the active control command for a single timestep based on current and desired state
        """
        horizon = self.parms["horizon"]
        dt = self.parms["dt"]
        task = Task() ### this creates the task #need to decide where to keep it
        adjoint = Adjoint(dt)

        z = koopman_operator.transform_state(x)
        err[t] = np.linalg.norm(x - x_d)

        A, B = koopman_operator.get_linearization() ### grab the linear matrices
        lqr_policy = FiniteHorizonLQR(A, B, task.Q, task.R, task.Qf, horizon=horizon) # instantiate a lqr controller
        lqr_policy.set_target_state(task.target_expanded_state) ## set target state to koopman observable state
        lqr_policy.sat_val = sat_val ### set the saturation value 

        ### forward sim the koopman dynamical system (here fdx, fdu is just Kx, Ku in a list)
        trajectory, fdx, fdu, action_schedule = koopman_operator.simulate(z, horizon, policy=lqr_policy)                                                          
        ldx, ldu = task.get_linearization_from_trajectory(trajectory, action_schedule)
        mudx = lqr_policy.get_linearization_from_trajectory(trajectory)

        rhof = task.mdx(trajectory[-1]) ### get terminal condition for adjoint
        rho = adjoint.simulate_adjoint(rhof, ldx, ldu, fdx, fdu, mudx, horizon)

        ustar = -np.dot(inv_control_reg, fdu[0].T.dot(rho[0])) + lqr_policy(z)

