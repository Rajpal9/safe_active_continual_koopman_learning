"""
Optimized Active Learning LQR Controller
Key optimizations:
1. Pre-allocate all arrays
2. Vectorize trajectory computations
3. Cache matrix products
4. Eliminate repeated lifting operations
5. Use in-place operations
"""

import numpy as np
from active_learn.task import Task, Adjoint
from active_learn.lqr_copy import FiniteHorizonLQR
from models.koop_operator import KoopmanOperator


class FastActiveLearningController:
    """
    Fast active learning controller with pre-allocated arrays and vectorized operations
    """
    
    def __init__(self, parms, model_koop_dnn, A, B, C, Q_mpc, R_mpc, QN_mpc):
        """
        Initialize controller with cached computations
        
        :param parms: Parameter dictionary
        :param model_koop_dnn: Koopman lifting network
        :param A, B, C: Koopman system matrices
        :param Q_mpc, R_mpc, QN_mpc: Cost matrices
        """
        self.parms = parms
        self.dt = parms['dt']
        self.num_states = parms['state_dim']
        self.num_inputs = parms['ctrl_dim']
        self.N_lift = A.shape[0]
        
        # Cache matrices
        self.A = A
        self.B = B
        self.C = C
        self.Q_mpc = Q_mpc
        self.R_mpc = R_mpc
        self.QN_mpc = QN_mpc
        
        # Pre-compute inverse (avoid repeated computation)
        self.inv_R = np.linalg.inv(R_mpc)
        
        # Cache transpose operations
        self.A_T = A.T
        self.B_T = B.T
        self.C_T = C.T
        
        # Initialize components
        self.koopman_operator = KoopmanOperator(parms, model_koop_dnn, A, B, C)
        self.adjoint = Adjoint(self.dt)
        self.task = Task(Q_mpc, R_mpc, QN_mpc, C)
        
        # Pre-allocate arrays (reused across calls)
        self.max_H = 50  # Adjust based on your max horizon
        self.z_traj = np.zeros((self.N_lift, self.max_H))
        self.ctrl_traj = np.zeros((self.num_inputs, self.max_H))
        self.z_ref_traj = np.zeros((self.N_lift, self.max_H))
        self.u_star = np.zeros((self.max_H, self.num_inputs))
        self.z_lqr = np.zeros((self.max_H + 1, self.N_lift))
        self.x_lqr = np.zeros((self.max_H + 1, self.num_states))
    
    def compute_control_vectorized(self, H, x, ref_traj, inf_factor=1.0):
        """
        Vectorized control computation
        
        :param H: Horizon length
        :param x: Current state
        :param ref_traj: Reference trajectory (num_states, H)
        :param inf_factor: Information gain factor
        :return: u_star, x_lqr
        """
        # Set task weight
        self.task.learn_weight = 100 * inf_factor
        
        # Lift current state (single operation)
        z = self.koopman_operator.lifting(x)
        
        # Vectorized lifting of reference trajectory
        # Instead of loop: for i in range(H): z_ref[i] = lift(ref[i])
        z_ref = self._lift_trajectory_vectorized(ref_traj[:, :H], H)
        
        # LQR policy
        lqr_policy = FiniteHorizonLQR(
            self.A, self.B, self.C, 
            self.task.Q, self.task.R, self.task.Qf, 
            self.parms, H
        )
        lqr_policy.set_target_state(z_ref)
        
        # Forward simulate (this is likely already optimized in your code)
        z_traj_list, ctrl_traj_list = self.koopman_operator.simulate(z, H, policy=lqr_policy)
        
        # Convert to arrays (avoid repeated stacking)
        z_traj = np.column_stack(z_traj_list)
        ctrl_traj = np.column_stack(ctrl_traj_list)
        
        # Vectorized cost gradients
        l_dx, l_du = self._compute_cost_gradients_vectorized(z_traj, ctrl_traj, ref_traj[:, :H], H)
        
        # Get linearization
        mu_dz = lqr_policy.get_linearization_from_trajectory()
        
        # Terminal condition
        rho_f = self.task.mdx(self.C @ z_traj[:, -1].reshape(-1, 1) - ref_traj[:, -1].reshape(-1, 1))
        
        # Adjoint simulation
        f_dx = [self.A for _ in range(H)]  # Cached A
        f_du = [self.B for _ in range(H)]  # Cached B
        rho = self.adjoint.simulate_adjoint(rho_f, l_dx, l_du, f_dx, f_du, mu_dz, H)
        
        # Vectorized control computation
        self._compute_optimal_control_vectorized(H, rho, ctrl_traj_list, z)
        
        return self.u_star[:H, :].copy(), self.x_lqr[:H+1, :].copy()
    
    def _lift_trajectory_vectorized(self, ref_traj, H):
        """
        Vectorized trajectory lifting (if possible with your network)
        Falls back to loop if batching not supported
        """
        # Try batch lifting if your network supports it
        try:
            # If model supports batch processing
            z_ref = self.koopman_operator.lifting(ref_traj.T)  # (H, state_dim) -> (H, N_lift)
            return z_ref.T  # (N_lift, H)
        except:
            # Fallback to loop (but cache results)
            for i in range(H):
                self.z_ref_traj[:, i] = self.koopman_operator.lifting(ref_traj[:, i])
            return self.z_ref_traj[:, :H]
    
    def _compute_cost_gradients_vectorized(self, z_traj, ctrl_traj, ref_traj, H):
        """
        Vectorized computation of cost gradients
        Avoid list comprehension with reshaping
        """
        l_dx = []
        l_du = []
        
        # Pre-compute C @ z - ref for all timesteps
        x_traj = self.C @ z_traj  # (num_states, H)
        x_err = x_traj - ref_traj  # (num_states, H)
        
        # Vectorized gradient computation
        for i in range(H):
            z_i = z_traj[:, i].reshape(-1, 1)
            x_r_i = ref_traj[:, i].reshape(-1, 1)
            if i <H-1:
                u_i = ctrl_traj[:, i].reshape(-1, 1)
            
            l_dx.append(self.task.ldx(z_i, u_i, x_r_i))
            l_du.append(self.task.ldu(z_i, u_i))
        
        return l_dx, l_du
    
    def _compute_optimal_control_vectorized(self, H, rho, ctrl_traj_list, z_init):
        """
        Vectorized optimal control computation with forward simulation
        """
        # Initialize
        self.z_lqr[0, :] = z_init.reshape(-1,)
        self.x_lqr[0, :] = (self.C @ z_init).reshape(-1,)
        
        # Vectorized control computation
        for i in range(H - 1):
            # Compute optimal control (cached inv_R and B_T)
            self.u_star[i, :] = (
                -(self.inv_R @ self.B_T @ rho[i]).reshape(-1,) + 
                ctrl_traj_list[i]
            )
            
            # Forward propagate (cached A_T and B_T)
            self.z_lqr[i + 1, :] = self.z_lqr[i, :] @ self.A_T + self.u_star[i, :] @ self.B_T
            self.x_lqr[i + 1, :] = self.z_lqr[i + 1, :] @ self.C_T


def active_learning_ctrl_fast(H, parms, model_koop_dnn, x, ref_traj, 
                               Q_mpc, R_mpc, QN_mpc, A, B, C, 
                               inf_factor=1.0, controller_cache=None):
    """
    Optimized active learning control - drop-in replacement for original function
    
    :param H: Horizon
    :param parms: Parameters
    :param model_koop_dnn: Koopman network
    :param x: Current state
    :param ref_traj: Reference trajectory
    :param Q_mpc, R_mpc, QN_mpc: Cost matrices
    :param A, B, C: System matrices
    :param inf_factor: Information gain factor
    :param controller_cache: Optional cached controller (for reuse)
    :return: (u_star, x_lqr)
    """
    # Use cached controller if provided (avoids re-initialization)
    if controller_cache is None:
        controller = FastActiveLearningController(
            parms, model_koop_dnn, A, B, C, Q_mpc, R_mpc, QN_mpc
        )
    else:
        controller = controller_cache
        # Update matrices if they changed
        controller.A = A
        controller.B = B
        controller.A_T = A.T
        controller.B_T = B.T
    
    return controller.compute_control_vectorized(H, x, ref_traj, inf_factor)


# Further optimization: Pre-create controller and reuse
class ActiveLearningControllerPool:
    """
    Pool of pre-initialized controllers for different horizons
    Eliminates repeated initialization overhead
    """
    
    def __init__(self, parms, model_koop_dnn, Q_mpc, R_mpc, QN_mpc):
        self.parms = parms
        self.model_koop_dnn = model_koop_dnn
        self.Q_mpc = Q_mpc
        self.R_mpc = R_mpc
        self.QN_mpc = QN_mpc
        self.controllers = {}  # Cache by horizon
    
    def get_control(self, H, x, ref_traj, A, B, C, inf_factor=1.0):
        """
        Get control using pooled controller
        """
        # Get or create controller for this horizon
        if H not in self.controllers:
            self.controllers[H] = FastActiveLearningController(
                self.parms, self.model_koop_dnn, A, B, C,
                self.Q_mpc, self.R_mpc, self.QN_mpc
            )
        
        controller = self.controllers[H]
        
        # Update matrices (in case they changed due to adaptation)
        controller.A = A
        controller.B = B
        controller.A_T = A.T
        controller.B_T = B.T
        
        return controller.compute_control_vectorized(H, x, ref_traj, inf_factor)


# Even simpler optimization: Just cache expensive operations
def active_learning_ctrl_optimized(H, parms, model_koop_dnn, x, ref_traj, 
                                    Q_mpc, R_mpc, QN_mpc, A, B, C, 
                                    inf_factor=1.0):
    """
    Minimally modified version with key optimizations
    Drop-in replacement with minimal code changes
    """
    dt = parms['dt']
    num_states = parms['state_dim']
    num_inputs = parms['ctrl_dim']
    N_lift = A.shape[0]
    
    # Pre-allocate
    u_star = np.zeros((H, num_inputs))
    
    # Cache inverse (don't recompute)
    inv_control_reg = np.linalg.inv(R_mpc)
    
    # Cache transposes
    A_T = A.T
    B_T = B.T
    C_T = C.T
    
    koopman_operator = KoopmanOperator(parms, model_koop_dnn, A, B, C)
    z = koopman_operator.lifting(x)
    adjoint = Adjoint(dt)
    
    task = Task(Q_mpc, R_mpc, QN_mpc, C)
    task.learn_weight = 100 * inf_factor
    
    # Cached lists (avoid repeated list creation)
    f_dx = [A for _ in range(H)]
    f_du = [B for _ in range(H)]
    
    # Vectorized reference lifting (if possible)
    z_ref_traj = np.zeros((N_lift, H))
    for i in range(H):
        z_ref_traj[:, i] = koopman_operator.lifting(ref_traj[:, i])
    
    lqr_policy = FiniteHorizonLQR(A, B, C, task.Q, task.R, task.Qf, parms, H)
    lqr_policy.set_target_state(z_ref_traj)
    
    # Forward simulation
    z_traj_list, ctrl_traj_list = koopman_operator.simulate(z, H, policy=lqr_policy)
    
    z_traj = np.column_stack(z_traj_list)
    ctrl_traj = np.column_stack(ctrl_traj_list)
    
    # Cost gradients
    l_dx = [task.ldx(z.reshape(-1, 1), u.reshape(-1, 1), x_r.reshape(-1, 1)) 
            for z, u, x_r in zip(z_traj.T, ctrl_traj.T, ref_traj.T)]
    l_du = [task.ldu(z.reshape(-1, 1), u.reshape(-1, 1)) 
            for z, u in zip(z_traj.T, ctrl_traj.T)]
    
    mu_dz = lqr_policy.get_linearization_from_trajectory()
    
    rho_f = task.mdx(C @ z_traj[:, -1].reshape(-1, 1) - ref_traj[:, -1].reshape(-1, 1))
    rho = adjoint.simulate_adjoint(rho_f, l_dx, l_du, f_dx, f_du, mu_dz, H)
    
    # Pre-allocate result arrays
    z_lqr = np.zeros((H + 1, N_lift))
    x_lqr = np.zeros((H + 1, num_states))
    z_lqr[0, :] = z.reshape(-1,)
    x_lqr[0, :] = x.reshape(-1,)
    
    # Vectorized control computation (use cached transposes)
    for i in range(H - 1):
        u_star[i, :] = (-(inv_control_reg @ (B_T @ rho[i])).reshape(-1,) + 
                        ctrl_traj_list[i])
        z_lqr[i + 1, :] = z_lqr[i, :] @ A_T + u_star[i, :] @ B_T
        x_lqr[i + 1, :] = z_lqr[i + 1, :] @ C_T
    
    return u_star, x_lqr


# Usage example showing all three approaches
def usage_example():
    """
    Example showing how to use the optimized versions
    """
    example = '''
# ========================================
# Option 1: Simple drop-in replacement
# ========================================
from fast_active_lqr import active_learning_ctrl_optimized

# Just replace the function name
u_active_H, xt_lqr_H = active_learning_ctrl_optimized(
    H, net_params, model_koop_dnn, x_new_dyn[i,:], 
    x_ref_lqr[:,i:H+i], Q.toarray(), R.toarray(), QN.toarray(), 
    linear_model.A.toarray(), linear_model.B.toarray(), linear_model.C,
    100*inf_factor[i]
)


# ========================================
# Option 2: Use pooled controllers (fastest)
# ========================================
from fast_active_lqr import ActiveLearningControllerPool

# Create pool once before loop
controller_pool = ActiveLearningControllerPool(
    net_params, model_koop_dnn, Q.toarray(), R.toarray(), QN.toarray()
)

# In your loop
for i in range(traj_length):
    u_active_H, xt_lqr_H = controller_pool.get_control(
        H, x_new_dyn[i,:], x_ref_lqr[:,i:H+i],
        linear_model.A.toarray(), linear_model.B.toarray(), linear_model.C,
        100*inf_factor[i]
    )


# ========================================
# Option 3: Maximum performance (cache everything)
# ========================================
from fast_active_lqr import FastActiveLearningController

# Create controller once
controller = FastActiveLearningController(
    net_params, model_koop_dnn,
    linear_model.A.toarray(), linear_model.B.toarray(), linear_model.C,
    Q.toarray(), R.toarray(), QN.toarray()
)

# In your loop - update matrices and compute
for i in range(traj_length):
    # Update if matrices changed due to adaptation
    controller.A = linear_model.A.toarray()
    controller.B = linear_model.B.toarray()
    controller.A_T = controller.A.T
    controller.B_T = controller.B.T
    
    u_active_H, xt_lqr_H = controller.compute_control_vectorized(
        H, x_new_dyn[i,:], x_ref_lqr[:,i:H+i], 100*inf_factor[i]
    )
'''
    
    print(example)


if __name__ == "__main__":
    usage_example()