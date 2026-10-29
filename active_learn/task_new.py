import numpy as np
import matplotlib.pyplot as plt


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

    def ldx(self, lift_state, action, ref):
        error = self.C @ lift_state - ref
        d_err = lift_state
        t1 = self.learn_weight * 2.0 * d_err/ ((lift_state.T @ lift_state) + self.eps)**2
        t2 = self.C.T @ np.dot(self.Q, error)
        return self.C.T @ np.dot(self.Q, error) - self.learn_weight * 2.0 * d_err/ ((lift_state.T @ lift_state) + self.eps)**2

    def ldu(self, state, action):
        action_r = np.dot(self.R, action)
        return action_r

    def mdx(self, error_N):
        return  (self.C.T @ (self.Qf @ error_N.reshape(-1,1))) * self.final_cost

    # NEW: Vectorized versions
    def ldx_batch(self, z_traj, x_traj, ctrl_traj, ref_traj):
        """
        Vectorized computation of ldx for all time steps
        z_traj: (N_lift, T)
        x_traj: (num_states, T) - pre-computed C @ z_traj
        ctrl_traj: (m, T)
        ref_traj: (num_states, T)
        Returns: list of (N_lift, 1) arrays, length T
        """
        T = z_traj.shape[1]
        
        # Compute errors for all time steps at once
        errors = x_traj - ref_traj  # (num_states, T)
        
        # Compute Q @ errors for all time steps
        Q_errors = self.Q @ errors  # (num_states, T)
        
        # Compute tracking term: C^T @ Q @ errors for all steps
        tracking_term = self.C.T @ Q_errors  # (N_lift, T)
        
        # Compute information gain term for each time step
        # z^T @ z for each column
        z_squared_norms = np.sum(z_traj * z_traj, axis=0, keepdims=True)  # (1, T)
        
        # Information gain: -learn_weight * 2.0 * z / (z^T @ z + eps)^2
        info_gain_term = -self.learn_weight * 2.0 * z_traj / (z_squared_norms + self.eps)**2  # (N_lift, T)
        
        # Combine terms
        ldx_batch = tracking_term + info_gain_term  # (N_lift, T)
        
        # Convert to list of column vectors for compatibility with adjoint code
        return [ldx_batch[:, i:i+1] for i in range(T)]
    
    def ldu_batch(self, ctrl_traj):
        """
        Vectorized computation of ldu for all time steps
        ctrl_traj: (m, T)
        Returns: list of (m, 1) arrays, length T
        """
        T = ctrl_traj.shape[1]
        
        # R @ u for all time steps
        R_u = self.R @ ctrl_traj  # (m, T)
        
        # Convert to list of column vectors
        return [R_u[:, i:i+1] for i in range(T)]

    def get_linearization_from_trajectory(self, z_traj, u_traj, x_ref):
        return [ self.ldx(lift_state, action, ref) for lift_state, action , ref in zip(z_traj.T, u_traj.T, x_ref.T)], [self.ldu(lift_state, action)  for lift_state, action in zip(z_traj.T, u_traj.T)]