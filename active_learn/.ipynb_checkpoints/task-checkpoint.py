import numpy as np
import matplotlib.pyplot as plt
# from koopman_operator import psix, psiu, NUM_OBS_, NUM_STATE_OBS_, NUM_ACTION_OBS_


class Adjoint(object):

    def __init__(self, sampling_time):
        self.sampling_time = sampling_time

    def rhodt(self, rho, ldx, ldu, fdx, fdu, mudx):
        return - ((fdx + fdu @ mudx).T @ rho.reshape(-1,1)) - (ldx.reshape(-1,1) + (mudx.T @ ldu.reshape(-1,1)))

    def simulate_adjoint(self, rhof, ldx, ldu, fdx, fdu, mudx, H):

        rho = [None] * H
        rho[H-1] = rhof
        for i in reversed(range(1, H)):
            rhodt = self.rhodt(rho[i], ldx[i-1], ldu[i-1], fdx[i-1], fdu[i-1], mudx[i])
            rho[i-1] = rho[i] - rhodt * self.sampling_time
        return rho


class Task(object):

    
    def __init__(self, Q, R, Qf, C):

        self.Q = Q
        self.Qf = Qf
        self.R = R
        self.C = C
        self.final_cost = 0

        self.learn_weight = 100.0
        self.eps = 1e-5

    # def l(self, state, action):
    #     error = state - self.target_expanded_state
    #     error_q = np.dot(self.Q, error)
    #     action_r = np.dot(self.R, action)
    #     return np.dot(error, error_q) + np.dot(action, action_r) + self.inf_weight / (np.dot(state, state)+self.eps)

    # def get_stab_cost(self, state):
    #     return np.dot(state[3:9], state[3:9])

    # def information_gain(self, state):
    #     return np.dot(state, state)

    def ldx(self, lift_state, action, ref):
        error = self.C @ lift_state - ref
        d_err = lift_state
        t1 = self.learn_weight * 2.0 * d_err/ ((lift_state.T @ lift_state) + self.eps)**2
        t2 = self.C.T @ np.dot(self.Q, error)
        return self.C.T @ np.dot(self.Q, error) - self.learn_weight * 2.0 * d_err/ ((lift_state.T @ lift_state) + self.eps)**2

    def ldx_with_x(self, lift_state, action, ref, x_state):
        """Version that takes pre-computed x = C @ lift_state"""
        error = x_state - ref
        d_err = lift_state
        t1 = self.learn_weight * 2.0 * d_err / ((lift_state.T @ lift_state) + self.eps)**2
        t2 = self.C.T @ np.dot(self.Q, error)
        return self.C.T @ np.dot(self.Q, error) - self.learn_weight * 2.0 * d_err / ((lift_state.T @ lift_state) + self.eps)**2

    def ldu(self, state, action):
        action_r = np.dot(self.R, action)
        return action_r

    # def m(self, state):
    #     error = state - self.target_expanded_state
    #     error_q = np.dot(self.Qf, error)
    #     return np.dot(error, error_q)*self.final_cost 

    def mdx(self, error_N):
        return  (self.C.T @ (self.Qf @ error_N.reshape(-1,1))) * self.final_cost

    def get_linearization_from_trajectory(self, z_traj, u_traj, x_ref):
        return [ self.ldx(lift_state, action, ref) for lift_state, action , ref in zip(z_traj.T, u_traj.T, x_ref.T)], [self.ldu(lift_state, action)  for lift_state, action in zip(z_traj.T, u_traj.T)]

    # def trajectory_cost(self, trajectory, actions):
    #     total_cost = 0.0
    #     for state, action in zip(trajectory, actions):
    #         total_cost += self.l(state, action)

    #     return total_cost + self.m(trajectory[-1])
