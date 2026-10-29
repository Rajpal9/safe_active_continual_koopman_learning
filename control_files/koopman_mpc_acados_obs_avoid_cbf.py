import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import time
import math


class KoopmanMPCAcadosCBF():
    """
    Koopman MPC with CBF constraints - CORRECTED to match working version.
    Uses LINEAR_LS cost like the reference, NOT EXTERNAL cost.
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, obstacles=None):
        
        self.A = A
        self.B = B
        self.C = C
        self.num_states = num_states
        self.x_min = x_min
        self.x_max = x_max
        self.u_min = u_min
        self.u_max = u_max
        self.z_init = z_init  # a vector
        self.Tf = Tf
        self.Q = Q
        self.QN = QN
        self.R = R
        self.N_horizon = N_horizon
        
        # CBF obstacles
        self.obstacles = obstacles if obstacles is not None else []
        
        # Diagnostics
        self.solve_times = []
        self.cbf_violations = []
        
        print(f"Initialized MPC with {len(self.obstacles)} circular obstacles")

    def get_Koopman_model(self):
        """
        Creates a lifted Koopman system model - MATCHES WORKING VERSION EXACTLY
        """
        A_casadi = ca.MX(np.real(self.A))
        B_casadi = ca.MX(np.real(self.B))
        
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]

        print("nz shape:", nz, flush=True)
        print("nu shape:", nu, flush=True)

        # Symbolic variables
        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        
        # Parameters for adaptive dynamics (same as working version)
        np_params = nz * (nz + nu)
        del_K = ca.MX.sym('del_K', np_params)
        
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        # Dynamics (same as working version)
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        # CBF CONSTRAINTS (ONLY ADDITION)
        # Physical state from lifted state
        x = self.C @ z
        
        # Planar quadrotor position: (y, z) = (x[0], x[1])
        y_pos = x[0]
        z_pos = x[1]
        
        # Build CBF constraints for each obstacle
        h_expr_list = []
        
        for obs in self.obstacles:
            obs_y = obs['center'][0]
            obs_z = obs['center'][1]
            obs_r = obs['radius']
            safety_margin = obs.get('safety_margin', 0.0)
            
            d_safe = obs_r + safety_margin
            
            # Barrier function: h(x) = ||pos - obs||^2 - d_safe^2
            h = (y_pos - obs_y)**2 + (z_pos - obs_z)**2 - d_safe**2
            
            h_expr_list.append(h)
        
        # Stack CBF constraints if obstacles exist
        if len(h_expr_list) > 0:
            h_expr = ca.vertcat(*h_expr_list)
        else:
            h_expr = ca.MX.zeros(0, 1)
        # ====================================================================
        
        # Create Acados model (same as working version)
        model = AcadosModel()
        model.name = "koopman_cbf_model"
        model.x = z
        model.u = u
        model.p = del_K
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None
        
        # Add CBF constraint expression
        if len(h_expr_list) > 0:
            model.con_h_expr = h_expr
            model.con_h_expr_e = h_expr  # Terminal constraint

        return model

    def setup_mpc(self):
        """Setup MPC - MATCHES WORKING VERSION with CBF additions"""
        
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.num_states
        ny = nx + nu

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.cost_type_e = 'LINEAR_LS'

        ocp.cost.W = np.block([[self.Q, np.zeros((nx, nu))], 
                               [np.zeros((nu, nx)), self.R]]) 
        ocp.cost.W_e = self.QN
        ocp.cost.Vx = np.vstack([self.C, np.zeros((nu, nz))])
        ocp.cost.Vu = np.vstack([np.zeros((nx, nu)), np.eye(nu)])
        ocp.cost.Vx_e = self.C
        ocp.cost.yref = np.zeros(ny)
        ocp.cost.yref_e = np.zeros(nx)
        ocp.cost.W_0 = ocp.cost.W
        ocp.cost.Vx_0 = ocp.cost.Vx
        ocp.cost.Vu_0 = ocp.cost.Vu
        # ====================================================================
        
        # Initial condition
        ocp.constraints.x0 = self.z_init

        # Input constraints (same as working version)
        if (self.u_min is not None) and (self.u_max is not None):
            ocp.constraints.lbu = self.u_min
            ocp.constraints.ubu = self.u_max
            ocp.constraints.idxbu = np.arange(nu)

        # State constraints (same as working version)
        Lx = np.vstack([self.C, -self.C])
        lh = np.hstack([self.x_min, -self.x_max])
        uh = np.hstack([self.x_max, -self.x_min])

        ocp.constraints.C = Lx
        ocp.constraints.D = np.zeros((2*nx, nu))
        ocp.constraints.lg = lh
        ocp.constraints.ug = uh

        # ====================================================================
        # CBF CONSTRAINT BOUNDS
        # ====================================================================
        n_obstacles = len(self.obstacles)
        if n_obstacles > 0:
            ocp.constraints.lh = np.zeros(n_obstacles)      # h >= 0
            ocp.constraints.uh = np.full(n_obstacles, 1e6)  # no upper bound
            
            # Terminal CBF constraints
            ocp.constraints.lh_e = np.zeros(n_obstacles)
            ocp.constraints.uh_e = np.full(n_obstacles, 1e6)
            
            print(f"✓ Added {n_obstacles} CBF constraints")
        else:
            print("⚠ No obstacles provided, running without CBF constraints")
        # ====================================================================

        # Solver options (same as working version)
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'DISCRETE'

        # Parameter initialization (same as working version)
        ocp.parameter_values = np.zeros(int(nz*(nz+nu)), dtype=float)

        end_time = time.time()
        print(f"MPC setup time: {end_time - start_time:.3f}s")

        solver = AcadosOcpSolver(ocp)
        
        return solver, ocp

    def check_cbf_satisfaction(self, x_current):
        """Check if current state satisfies CBF constraints."""
        if len(self.obstacles) == 0:
            return True, float('inf'), []
        
        y_pos = x_current[0]
        z_pos = x_current[1]
        
        min_h = float('inf')
        violations = []
        
        for i, obs in enumerate(self.obstacles):
            obs_center = obs['center']
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            
            dist_sq = (y_pos - obs_center[0])**2 + (z_pos - obs_center[1])**2
            h = dist_sq - d_safe**2
            
            min_h = min(min_h, h)
            
            if h < 0:
                violations.append((i, h))
        
        self.cbf_violations.append(min_h)
        
        is_safe = (min_h >= 0)
        return is_safe, min_h, violations

    def solve_with_fallback(self, solver, z_current, verbose=False):
        """Solve MPC with fallback."""
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)
        
        start_time = time.time()
        status = solver.solve()
        solve_time = time.time() - start_time
        
        self.solve_times.append(solve_time)
        
        if status == 0:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"✓ Solved in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"⚠ Max iterations (status 2)")
            return u_opt, status
        
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure (status 4) - possible CBF infeasibility")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                print(f"✗ Cannot recover control")
                return None, status
        
        else:
            print(f"✗ Solver failed with status {status}")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                return None, status

    def print_diagnostics(self):
        """Print diagnostics."""
        if len(self.solve_times) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("MPC + CBF DIAGNOSTICS")
        print("="*80)
        print(f"Total solves: {len(self.solve_times)}")
        print(f"Average solve time: {np.mean(self.solve_times):.4f}s")
        
        if len(self.cbf_violations) > 0:
            print(f"\nCBF Safety Status:")
            print(f"  Obstacles: {len(self.obstacles)}")
            print(f"  Min barrier value: {np.min(self.cbf_violations):.6f}")
            
            n_violations = sum(1 for h in self.cbf_violations if h < 0)
            print(f"  Violations (h < 0): {n_violations}")
            
            if n_violations > 0:
                print(f"  ✗ CBF violated {n_violations} times!")
            else:
                print(f"  ✓ All CBFs satisfied - collision-free")
        
        print("="*80 + "\n")



"""
Active Learning Koopman MPC with CBF Obstacle Avoidance
========================================================

Combines:
1. First-order information-theoretic cost for active learning
2. Gradient smoothing for smooth control
3. CBF constraints for guaranteed obstacle avoidance

This is the FULL integration: active learning + safety
"""


class KoopmanActiveMPCWithCBF():
    """
    Active learning MPC with CBF safety guarantees.
    
    Features:
    - First-order log-det approximation for information gain (2-5x speedup)
    - Gradient smoothing to reduce control noise
    - CBF constraints for obstacle avoidance
    - Compatible with existing active learning workflow
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 obstacles=None,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9):
        """
        Parameters:
        -----------
        A, B, C : np.ndarray
            Koopman model matrices
        num_states : int
            Number of physical states
        u_min, u_max : np.ndarray
            Control bounds
        x_min, x_max : np.ndarray
            State bounds
        z_init : np.ndarray
            Initial lifted state
        Tf : float
            Prediction horizon time
        Q, QN, R : np.ndarray
            Cost matrices
        N_horizon : int
            MPC horizon
        beta : float
            Information gain weight
        obstacles : list of dict, optional
            Obstacles: {'center': np.array([y, z]), 'radius': float, 'safety_margin': float}
        gramian_window_size : int, optional
            Window size for Gramian computation
        epsilon : float
            Gramian regularization
        gradient_smoothing : float
            EMA parameter for gradient smoothing (0.9 recommended)
        """
        
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)
        
        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu
        
        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)
        
        self.z_init = np.array(z_init, dtype=float)
        self.Tf = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q = np.array(Q, dtype=float)
        self.QN = np.array(QN, dtype=float)
        self.R = np.array(R, dtype=float)
        
        # Active learning parameters
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing = float(gradient_smoothing)
        
        # CBF parameters
        self.obstacles = obstacles if obstacles is not None else []
        
        # Diagnostic tracking
        self.solve_times = []
        self.solve_statuses = []
        self.cbf_violations = []
        
        # For gradient smoothing
        self.prev_gradients = None
        
        print(f"Initialized Active Learning MPC with CBF")
        print(f"  - Obstacles: {len(self.obstacles)}")
        print(f"  - Beta (info weight): {self.beta}")
        print(f"  - Gradient smoothing: {self.gradient_smoothing}")


    def get_Koopman_model(self):
        """Create Acados model with information cost AND CBF constraints."""
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)

        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        
        # Parameters: model adaptation
        np_params_model = nz * (nz + nu)
        del_K = ca.MX.sym('del_K', np_params_model)
        
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        # Parameters: information gradient
        nv = nz + nu
        info_grad = ca.MX.sym('info_grad', nv)
        
        # Reference trajectory
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        p = ca.vertcat(del_K, info_grad, x_ref_k)
        
        # Dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        # ====================================================================
        # CBF CONSTRAINTS
        # ====================================================================
        # Physical state
        x = self.C @ z
        
        # Position (planar quadrotor)
        y_pos = x[0]
        z_pos = x[1]
        
        # Build CBF for each obstacle
        h_expr_list = []
        
        for obs in self.obstacles:
            obs_y = obs['center'][0]
            obs_z = obs['center'][1]
            obs_r = obs['radius']
            safety_margin = obs.get('safety_margin', 0.0)
            
            d_safe = obs_r + safety_margin
            
            # Barrier function: h(x) = ||pos - obs||^2 - d_safe^2
            h = (y_pos - obs_y)**2 + (z_pos - obs_z)**2 - d_safe**2
            
            h_expr_list.append(h)
        
        # Stack CBF constraints
        if len(h_expr_list) > 0:
            h_expr = ca.vertcat(*h_expr_list)
        else:
            h_expr = ca.MX.zeros(0, 1)
        # ====================================================================
        
        model = AcadosModel()
        model.name = "koopman_active_cbf"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None
        
        # Add CBF constraints
        if len(h_expr_list) > 0:
            model.con_h_expr = h_expr
            model.con_h_expr_e = h_expr

        return model

    def setup_mpc(self):
        """Setup MPC with active learning cost and CBF constraints."""
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # ====================================================================
        # EXTERNAL COST (for active learning)
        # ====================================================================
        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        # Extract parameters
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        info_grad = p[np_params_model:np_params_model + nv]
        x_ref_k = p[np_params_model + nv:]
        
        # Physical state
        x = self.C @ z
        
        # Tracking cost
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        
        # Information cost (first-order approximation)
        v_k = ca.vertcat(z, u)
        info_cost = -self.beta * ca.dot(info_grad, v_k)
        
        stage_cost = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
        
        ocp.model.cost_expr_ext_cost = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost
        # ====================================================================

        # Constraints
        ocp.constraints.x0 = self.z_init
        ocp.constraints.lbu = self.u_min
        ocp.constraints.ubu = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        Lx = np.vstack([self.C, -self.C])
        lh = np.hstack([self.x_min, -self.x_max])
        uh = np.hstack([self.x_max, -self.x_min])

        ocp.constraints.C = Lx
        ocp.constraints.D = np.zeros((2*nx, nu))
        ocp.constraints.lg = lh
        ocp.constraints.ug = uh

        # ====================================================================
        # CBF CONSTRAINT BOUNDS
        # ====================================================================
        n_obstacles = len(self.obstacles)
        if n_obstacles > 0:
            ocp.constraints.lh = np.zeros(n_obstacles)
            ocp.constraints.uh = np.full(n_obstacles, 1e6)
            
            ocp.constraints.lh_e = np.zeros(n_obstacles)
            ocp.constraints.uh_e = np.full(n_obstacles, 1e6)
            
            print(f"✓ Added {n_obstacles} CBF constraints")
        else:
            print("⚠ No obstacles - running without CBF")
        # ====================================================================

        # Solver options
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        ocp.solver_options.qp_solver_iter_max = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol = 1e-4
        
        ocp.solver_options.levenberg_marquardt = 1e-2
        ocp.solver_options.print_level = 0
        
        # Parameter initialization
        np_params_model = nz * (nz + nu)
        info_grad_init = np.zeros(self.nv)
        x_ref_init = np.zeros(nx)
        
        ocp.parameter_values = np.concatenate([
            np.zeros(np_params_model),
            info_grad_init,
            x_ref_init
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp

    # ========================================================================
    # ACTIVE LEARNING METHODS (unchanged from your working version)
    # ========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        """Compute Gramian with sliding window."""
        n_total = V_combined.shape[1]
        
        if n_total <= window_size:
            V_window = V_combined
        else:
            V_window = V_combined[:, -window_size:]
        
        return V_window @ V_window.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        """Build combined data matrix for stage k."""
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        
        if k == 0 or Z_pred is None:
            return V_obs
        
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        """
        Compute first-order information gradient with smoothing.
        
        Returns:
        --------
        list of np.ndarray
            Gradient vectors for each stage
        """
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]
        
        if self.gramian_window_size is None:
            window_size = len(Z_obs)
        else:
            window_size = self.gramian_window_size
        
        G_list = []
        V_list = []
        
        for k in range(self.N_horizon):
            V_combined = self._build_combined_data_matrix(
                Z_obs, U_obs, Z_pred, U_pred, k
            )
            
            G_k = self._compute_gramian_sliding_window(V_combined, window_size)
            G_list.append(G_k)
            V_list.append(V_combined)
        
        # Compute gradients
        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_k_reg = G_k + self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
                
                cond = np.linalg.cond(G_k_inv)
                if cond > 1e10:
                    G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
                    G_k_inv = np.linalg.inv(G_k_reg)
                
            except np.linalg.LinAlgError:
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            gradient_raw = 2.0 * G_k_inv @ np.sum(V_k, axis=1)
            
            # Smoothing
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                alpha = self.gradient_smoothing
                gradient = alpha * self.prev_gradients[k] + (1 - alpha) * gradient_raw
            else:
                gradient = gradient_raw
            
            grad_list.append(gradient)
        
        self.prev_gradients = [g.copy() for g in grad_list]
        
        return grad_list

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """Update solver parameters with info gradients and model adaptation."""
        del_A_flat = del_A.flatten(order='F')
        del_B_flat = del_B.flatten(order='F')
        model_params = np.concatenate([del_A_flat, del_B_flat])
        
        # Handle reference
        if isinstance(x_ref_list, list):
            if len(x_ref_list) != self.N_horizon + 1:
                raise ValueError(f"x_ref_list must have length {self.N_horizon + 1}")
        else:
            x_ref_array = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_array.copy() for _ in range(self.N_horizon + 1)]
        
        # Set parameters for each stage
        for k in range(self.N_horizon):
            params_k = np.concatenate([
                model_params,
                info_grad_list[k],
                x_ref_list[k]
            ])
            solver.set(k, "p", params_k)
        
        # Terminal
        terminal_params = np.concatenate([
            model_params,
            np.zeros(self.nv),
            x_ref_list[self.N_horizon]
        ])
        solver.set(self.N_horizon, "p", terminal_params)

    # ========================================================================
    # CBF SAFETY CHECKING
    # ========================================================================

    def check_cbf_satisfaction(self, x_current):
        """Check if current state satisfies CBF constraints."""
        if len(self.obstacles) == 0:
            return True, float('inf'), []
        
        y_pos = x_current[0]
        z_pos = x_current[1]
        
        min_h = float('inf')
        violations = []
        
        for i, obs in enumerate(self.obstacles):
            obs_center = obs['center']
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            
            dist_sq = (y_pos - obs_center[0])**2 + (z_pos - obs_center[1])**2
            h = dist_sq - d_safe**2
            
            min_h = min(min_h, h)
            
            if h < 0:
                violations.append((i, h))
        
        self.cbf_violations.append(min_h)
        
        is_safe = (min_h >= 0)
        return is_safe, min_h, violations

    # ========================================================================
    # SOLVER METHODS
    # ========================================================================

    def solve_with_fallback(self, solver, z_current, x_current=None, verbose=False):
        """
        Solve with fallback and CBF checking.
        
        Parameters:
        -----------
        solver : AcadosOcpSolver
        z_current : np.ndarray
            Current lifted state
        x_current : np.ndarray, optional
            Current physical state (for CBF checking)
        verbose : bool
        
        Returns:
        --------
        u_opt : np.ndarray or None
        status : int
        """
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)
        
        # Check CBF before solving
        if x_current is not None and len(self.obstacles) > 0:
            is_safe, min_h, violations = self.check_cbf_satisfaction(x_current)
            if not is_safe and verbose:
                print(f"⚠ Current state violates CBF: h_min = {min_h:.6f}")
        
        start_time = time.time()
        status = solver.solve()
        solve_time = time.time() - start_time
        
        self.solve_times.append(solve_time)
        self.solve_statuses.append(status)
        
        if status == 0:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"✓ Solved in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"⚠ Max iterations (status 2)")
            return u_opt, status
        
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure (status 4) - CBF may be infeasible")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                return None, status
        
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                return None, status

    def extract_trajectory(self, solver):
        """Extract predicted trajectory."""
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        """Print comprehensive diagnostics."""
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("ACTIVE LEARNING MPC + CBF DIAGNOSTICS")
        print("="*80)
        
        print(f"\nSolver Performance:")
        print(f"  Total solves: {len(self.solve_statuses)}")
        print(f"  Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failures (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"  Other failures: {sum(s not in [0, 2, 4] for s in self.solve_statuses)}")
        
        print(f"\nTiming:")
        print(f"  Average: {np.mean(self.solve_times):.4f}s")
        print(f"  Max: {np.max(self.solve_times):.4f}s")
        print(f"  Min: {np.min(self.solve_times):.4f}s")
        if len(self.solve_times) > 1:
            print(f"  Median: {np.median(self.solve_times):.4f}s")
        
        if len(self.cbf_violations) > 0 and len(self.obstacles) > 0:
            print(f"\nCBF Safety:")
            print(f"  Obstacles: {len(self.obstacles)}")
            print(f"  Min barrier value: {np.min(self.cbf_violations):.6f}")
            print(f"  Mean barrier value: {np.mean(self.cbf_violations):.6f}")
            
            n_violations = sum(1 for h in self.cbf_violations if h < 0)
            print(f"  Violations (h < 0): {n_violations}")
            
            if n_violations > 0:
                print(f"  ✗ CBF violated {n_violations} times!")
                print(f"  ⚠ Collision may have occurred!")
            else:
                print(f"  ✓ All CBFs satisfied - collision-free")
        
        print("="*80 + "\n")


class KoopmanActiveMPCWithDynamicCBF():
    """
    Active learning MPC with CBF safety guarantees.

    Features:
    - First-order log-det approximation for information gain (2-5x speedup)
    - Gradient smoothing to reduce control noise
    - CBF constraints for obstacle avoidance
    - Compatible with existing active learning workflow

    Supports two kinds of obstacles:

    1. STATIC obstacles  — centres baked into the CasADi model at setup time.
       Pass via `obstacles=`.  Original behaviour, fully backwards-compatible.

    2. DYNAMIC obstacles — centres change every timestep, passed as acados
       runtime parameters so the compiled C code never needs rebuilding.
       Pass via `dynamic_obstacles=`.

       Each dynamic obstacle dict:
           {'radius': float, 'safety_margin': float}
       (no 'center' key at construction — that arrives at solve time)

    Parameter vector layout (per stage)
    ------------------------------------
    [ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx) | dyn_obs_y0, dyn_obs_z0, ... (2*n_dynamic) ]

    When n_dynamic == 0 the trailing block is absent and the vector is
    identical to the original — the existing notebook needs NO changes.

    New methods (only needed for the two-quadrotor simulation):
        update_dynamic_obstacles(solver, positions)

    instance_id : int or str, optional
        Give each controller a unique ID (e.g. 1, 2) so acados compiles to
        separate directories.  Without this, two controllers in the same
        session share model name "koopman_active_cbf" and the second
        setup_mpc() call overwrites the first solver's compiled binary,
        causing silent failures.  Single-agent use: leave as None.
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 obstacles=None,
                 dynamic_obstacles=None,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9,
                 instance_id=None):

        self.A  = np.array(A, dtype=float)
        self.B  = np.array(B, dtype=float)
        self.C  = np.array(C, dtype=float)
        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q,  dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R,  dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.obstacles         = obstacles         if obstacles         is not None else []
        self.dynamic_obstacles = dynamic_obstacles if dynamic_obstacles is not None else []
        self.n_dynamic         = len(self.dynamic_obstacles)

        # Unique model name — prevents acados cache collision when two instances
        # are created in the same session (solver2.setup_mpc() would overwrite
        # solver1's compiled C code if they share the same name).
        # Single-agent use: instance_id=None keeps original name for cache reuse.
        if instance_id is not None:
            self.model_name = f"koopman_active_cbf_{instance_id}"
        else:
            self.model_name = "koopman_active_cbf"

        self.solve_times    = []
        self.solve_statuses = []
        self.cbf_violations = []
        self.prev_gradients = None

        print(f"Initialized Active Learning MPC with CBF")
        print(f"  - Model name:        {self.model_name}")
        print(f"  - Static obstacles:  {len(self.obstacles)}")
        print(f"  - Dynamic obstacles: {self.n_dynamic}")
        print(f"  - Beta (info weight): {self.beta}")
        print(f"  - Gradient smoothing: {self.gradient_smoothing}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def get_Koopman_model(self):
        """
        Create Acados model with information cost AND CBF constraints.

        Parameter vector layout per stage
        ----------------------------------
        [ del_K | info_grad | x_ref_k | dyn_obs_y0, dyn_obs_z0, ... ]

        When n_dynamic == 0 the trailing block is absent — identical to original.
        """
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model  = nz * (nz + nu)
        nv        = nz + nu
        del_K     = ca.MX.sym('del_K',    np_model)
        info_grad = ca.MX.sym('info_grad', nv)
        x_ref_k   = ca.MX.sym('x_ref_k',  nx)

        if self.n_dynamic > 0:
            dyn_obs_p = ca.MX.sym('dyn_obs_p', 2 * self.n_dynamic)
            p = ca.vertcat(del_K, info_grad, x_ref_k, dyn_obs_p)
        else:
            p = ca.vertcat(del_K, info_grad, x_ref_k)

        delA_mat = ca.reshape(del_K[:nz*nz],          nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model],  nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        x     = self.C @ z
        y_pos = x[0]
        z_pos = x[1]

        h_expr_list = []

        # Static obstacles (hardcoded centres)
        for obs in self.obstacles:
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            h = (y_pos - obs['center'][0])**2 + (z_pos - obs['center'][1])**2 - d_safe**2
            h_expr_list.append(h)

        # Dynamic obstacles (parametric centres)
        for k, obs in enumerate(self.dynamic_obstacles):
            d_safe    = obs['radius'] + obs.get('safety_margin', 0.0)
            obs_y_sym = dyn_obs_p[2*k]
            obs_z_sym = dyn_obs_p[2*k + 1]
            h = (y_pos - obs_y_sym)**2 + (z_pos - obs_z_sym)**2 - d_safe**2
            h_expr_list.append(h)

        h_expr = ca.vertcat(*h_expr_list) if h_expr_list else ca.MX.zeros(0, 1)

        model = AcadosModel()
        model.name          = self.model_name   # unique per instance
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None

        if h_expr_list:
            model.con_h_expr   = h_expr
            model.con_h_expr_e = h_expr

        return model

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_mpc(self):
        """Setup MPC with active learning cost and CBF constraints."""
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # ---- EXTERNAL cost (active learning) ---------------------------
        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        # Slice sub-vectors from the parameter symbol (same offsets as before)
        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]
        # dynamic-obstacle params follow after but are not in the cost

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        # ---- Constraints -----------------------------------------------
        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C  = Lx
        ocp.constraints.D  = np.zeros((2*nx, nu))
        ocp.constraints.lg = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # ---- CBF bounds ------------------------------------------------
        n_static  = len(self.obstacles)
        n_total   = n_static + self.n_dynamic
        if n_total > 0:
            ocp.constraints.lh   = np.zeros(n_total)
            ocp.constraints.uh   = np.full(n_total, 1e6)
            ocp.constraints.lh_e = np.zeros(n_total)
            ocp.constraints.uh_e = np.full(n_total, 1e6)

            # Make DYNAMIC obstacle constraints soft so the solver never
            # declares infeasibility when agents are on a collision course.
            # Static obstacles stay hard (no idxsh entry for them).
            # Soft CBF: minimise  W_dyn * slack^2  subject to  h + slack >= 0
            if self.n_dynamic > 0:
                dyn_idxsh = np.arange(n_static, n_total, dtype=int)   # indices of dynamic h constraints
                ocp.constraints.idxsh   = dyn_idxsh
                ocp.constraints.idxsh_e = dyn_idxsh
                W_dyn = 1e5   # large penalty — makes violation very costly but always feasible
                ocp.cost.Zl   = W_dyn * np.ones(self.n_dynamic)   # quadratic slack cost lower
                ocp.cost.Zu   = W_dyn * np.ones(self.n_dynamic)   # quadratic slack cost upper
                ocp.cost.zl   = W_dyn * np.ones(self.n_dynamic)   # linear slack cost lower
                ocp.cost.zu   = W_dyn * np.ones(self.n_dynamic)   # linear slack cost upper
                ocp.cost.Zl_e = W_dyn * np.ones(self.n_dynamic)
                ocp.cost.Zu_e = W_dyn * np.ones(self.n_dynamic)
                ocp.cost.zl_e = W_dyn * np.ones(self.n_dynamic)
                ocp.cost.zu_e = W_dyn * np.ones(self.n_dynamic)

            print(f"✓ Added {n_static} static (hard) + {self.n_dynamic} dynamic (soft) CBF constraints")
        else:
            print("⚠ No obstacles - running without CBF")

        # ---- Solver options (unchanged from original) -------------------
        ocp.solver_options.tf                   = self.Tf
        ocp.solver_options.qp_solver            = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method    = 'PROJECT'
        ocp.solver_options.hessian_approx       = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type      = 'DISCRETE'
        ocp.solver_options.nlp_solver_type      = 'SQP'
        ocp.solver_options.qp_solver_iter_max   = 200
        ocp.solver_options.nlp_solver_max_iter  = 100
        ocp.solver_options.nlp_solver_tol_stat  = 1e-4
        ocp.solver_options.nlp_solver_tol_eq    = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq  = 1e-4
        ocp.solver_options.nlp_solver_tol_comp  = 1e-4
        ocp.solver_options.qp_tol               = 1e-4
        ocp.solver_options.levenberg_marquardt   = 1e-2
        ocp.solver_options.print_level          = 0

        # ---- Parameter initialisation ----------------------------------
        # Layout: [del_K | info_grad | x_ref_k | dyn_obs (if any)]
        np_dynobs = 2 * self.n_dynamic
        ocp.parameter_values = np.concatenate([
            np.zeros(np_model),
            np.zeros(nv),
            np.zeros(nx),
            np.zeros(np_dynobs),
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("="*80)
        return AcadosOcpSolver(ocp), ocp

    # ------------------------------------------------------------------
    # Runtime parameter updates
    # ------------------------------------------------------------------

    def update_dynamic_obstacles(self, solver, positions):
        """
        Push current positions of dynamic obstacles into every solver stage.

        Call this BEFORE solve_with_fallback at every timestep.

        Parameters
        ----------
        solver    : AcadosOcpSolver
        positions : list of np.array([y, z])  — one per dynamic obstacle,
                    same order as self.dynamic_obstacles
        """
        if self.n_dynamic == 0:
            return
        assert len(positions) == self.n_dynamic, \
            f"Expected {self.n_dynamic} positions, got {len(positions)}"

        # Offset of the dyn-obs slice in the full parameter vector
        dyn_offset = self.nz * (self.nz + self.nu) + self.nv + self.nx
        dyn_vec    = np.array([c for pos in positions for c in pos], dtype=float)

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(dyn_offset + 2 * self.n_dynamic)
            p[dyn_offset : dyn_offset + 2 * self.n_dynamic] = dyn_vec
            solver.set(k, "p", p)

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """
        Update solver parameters with info gradients and model adaptation.

        Signature is IDENTICAL to the original — the dynamic-obstacle slice
        at the tail of each parameter vector is preserved untouched, so the
        existing notebook (which never calls update_dynamic_obstacles) works
        exactly as before.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if isinstance(x_ref_list, list):
            if len(x_ref_list) != self.N_horizon + 1:
                raise ValueError(
                    f"x_ref_list must have length {self.N_horizon + 1}, "
                    f"got {len(x_ref_list)}")
        else:
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy() for _ in range(self.N_horizon + 1)]

        np_model  = self.nz * (self.nz + self.nu)
        nv        = self.nv
        nx        = self.nx
        np_dynobs = 2 * self.n_dynamic
        dyn_offset = np_model + nv + nx

        for k in range(self.N_horizon):
            core = np.concatenate([model_params, info_grad_list[k], x_ref_list[k]])
            if self.n_dynamic > 0:
                try:
                    p_prev    = solver.get(k, "p")
                    dyn_slice = p_prev[dyn_offset : dyn_offset + np_dynobs]
                except Exception:
                    dyn_slice = np.zeros(np_dynobs)
                solver.set(k, "p", np.concatenate([core, dyn_slice]))
            else:
                solver.set(k, "p", core)

        # Terminal stage (info_grad = 0)
        core_term = np.concatenate([model_params, np.zeros(nv), x_ref_list[self.N_horizon]])
        if self.n_dynamic > 0:
            try:
                p_prev    = solver.get(self.N_horizon, "p")
                dyn_slice = p_prev[dyn_offset : dyn_offset + np_dynobs]
            except Exception:
                dyn_slice = np.zeros(np_dynobs)
            solver.set(self.N_horizon, "p", np.concatenate([core_term, dyn_slice]))
        else:
            solver.set(self.N_horizon, "p", core_term)

    # ------------------------------------------------------------------
    # Active learning
    # ------------------------------------------------------------------

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        """
        Compute first-order information gradient with smoothing.

        Returns list of np.ndarray — one gradient vector per horizon stage.
        """
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # ------------------------------------------------------------------
    # Safety checking
    # ------------------------------------------------------------------

    def check_cbf_satisfaction(self, x_current, dynamic_positions=None):
        """
        Check CBF satisfaction for static and (optionally) dynamic obstacles.

        Parameters
        ----------
        x_current         : np.ndarray  [y, z, ...]
        dynamic_positions : list of np.array([y, z]) or None

        Returns
        -------
        is_safe    : bool
        min_h      : float
        violations : list of (obstacle_index, h_value)
        """
        if len(self.obstacles) == 0 and self.n_dynamic == 0:
            return True, float('inf'), []

        y_pos, z_pos = x_current[0], x_current[1]
        min_h, violations, idx = float('inf'), [], 0

        for obs in self.obstacles:
            d     = obs['radius'] + obs.get('safety_margin', 0.0)
            h     = (y_pos - obs['center'][0])**2 + (z_pos - obs['center'][1])**2 - d**2
            min_h = min(min_h, h)
            if h < 0:
                violations.append((idx, h))
            idx += 1

        if dynamic_positions is not None:
            for k, obs in enumerate(self.dynamic_obstacles):
                d     = obs['radius'] + obs.get('safety_margin', 0.0)
                pos   = dynamic_positions[k]
                h     = (y_pos - pos[0])**2 + (z_pos - pos[1])**2 - d**2
                min_h = min(min_h, h)
                if h < 0:
                    violations.append((idx, h))
                idx += 1

        self.cbf_violations.append(min_h)
        return (min_h >= 0), min_h, violations

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def solve_with_fallback(self, solver, z_current, x_current=None, verbose=False):
        """
        Solve MPC with fallback and optional pre-solve CBF check.

        Parameters
        ----------
        solver    : AcadosOcpSolver
        z_current : np.ndarray  — current lifted state
        x_current : np.ndarray or None  — physical state for CBF check
        verbose   : bool
        """
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        if x_current is not None and (len(self.obstacles) + self.n_dynamic) > 0:
            is_safe, min_h, _ = self.check_cbf_satisfaction(x_current)
            if not is_safe and verbose:
                print(f"⚠ Current state violates CBF: h_min = {min_h:.6f}")

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return u_opt, status
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"⚠ Max iterations (status 2)")
            return u_opt, status
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure (status 4) - CBF may be infeasible")
            try:
                return solver.get(0, "u"), status
            except Exception:
                return None, status
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:
                return solver.get(0, "u"), status
            except Exception:
                return None, status

    def extract_trajectory(self, solver):
        """Extract predicted lifted-state and input trajectories."""
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet"); return
        print("\n" + "="*80)
        print("ACTIVE LEARNING MPC + CBF DIAGNOSTICS")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves: {len(self.solve_statuses)}")
        print(f"  Successful   (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters    (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failures  (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"  Other:                   {sum(s not in (0,2,4) for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average: {np.mean(self.solve_times):.4f}s")
        print(f"  Max:     {np.max(self.solve_times):.4f}s")
        print(f"  Min:     {np.min(self.solve_times):.4f}s")
        if len(self.solve_times) > 1:
            print(f"  Median:  {np.median(self.solve_times):.4f}s")
        if self.cbf_violations and (len(self.obstacles) + self.n_dynamic) > 0:
            n_viol = sum(h < 0 for h in self.cbf_violations)
            print(f"\nCBF Safety:")
            print(f"  Static obstacles:  {len(self.obstacles)}")
            print(f"  Dynamic obstacles: {self.n_dynamic}")
            print(f"  Min barrier value: {np.min(self.cbf_violations):.6f}")
            print(f"  Mean barrier:      {np.mean(self.cbf_violations):.6f}")
            print(f"  Violations (h<0):  {n_viol}")
            if n_viol == 0:
                print("  ✓ All CBFs satisfied - collision-free")
            else:
                print("  ✗ CBF violated — collision may have occurred!")
        print("="*80 + "\n")

"""
KoopmanActiveMPCWithDynamicUncertianCBF
=======================================
Active learning Koopman MPC with true discrete-time CBF constraints
and scalar disturbance tightening (r_bar only).

Parameter vector layout (per stage)
-------------------------------------
[ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx)
  | dyn_obs_y0, dyn_obs_z0, ... (2*n_dynamic)
  | delta (1) ]

CBF per non-terminal stage per obstacle:
    POINTWISE : h(x_k) >= 0
                (hard for static, soft for dynamic)
    CBF       : h(x_next) - (1-alpha)*h(x_k)
                - 2*(||x_next_nom - c|| + delta)*delta >= 0
                (soft for all -- evolution can be infeasible in tight corridors)

Terminal stage:
    POINTWISE : h(x_N) >= 0  via con_h_expr_e
    BOX       : x_min <= C*z_N <= x_max  via C_e/lg_e/ug_e  (hard)

Design notes
------------
- L_h = 2*(||x_next_nom - c|| + delta): correct robust bound covering any
  point in the uncertainty ball of radius delta around nominal next state.
  Tightening = 2*(dist_next + delta)*delta, quadratic in delta.

- check_cbf_satisfaction() requires dynamic_positions when n_dynamic > 0.
  Raises ValueError if omitted -- no silent stale-center fallback.

- solve_with_fallback() accepts dynamic_positions and x_next_nom so the
  runtime monitor is always consistent with the solver state.

- Warmup: use delta_tight_init_full (full disturbance quantile) before
  adaptation converges; use tightener.step() after adapt_window steps.
"""

import numpy as np
import casadi as ca
import time
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver


class KoopmanActiveMPCWithDynamicUncertianCBFLocal:

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 obstacles=None,
                 dynamic_obstacles=None,
                 alpha_cbf=0.1,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9,
                 instance_id=None):

        self.A  = np.array(A, dtype=float)
        self.B  = np.array(B, dtype=float)
        self.C  = np.array(C, dtype=float)
        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q,  dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R,  dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.obstacles         = obstacles         if obstacles         is not None else []
        self.dynamic_obstacles = dynamic_obstacles if dynamic_obstacles is not None else []
        self.n_dynamic         = len(self.dynamic_obstacles)
        self.n_static          = len(self.obstacles)
        self.n_obs             = self.n_static + self.n_dynamic

        self.alpha_cbf = float(alpha_cbf)

        if instance_id is not None:
            self.model_name = f"koopman_active_cbf_{instance_id}"
        else:
            self.model_name = "koopman_active_cbf"

        self.solve_times    = []
        self.solve_statuses = []
        self.cbf_violations = []
        self.prev_gradients = None

        print(f"Initialized KoopmanActiveMPCWithDynamicUncertianCBF")
        print(f"  Model name        : {self.model_name}")
        print(f"  Static obstacles  : {self.n_static}")
        print(f"  Dynamic obstacles : {self.n_dynamic}")
        print(f"  alpha_cbf         : {self.alpha_cbf}")
        print(f"  L_h               : 2*(||x_next_nom - c|| + delta)  [local, next-state]")
        print(f"  Terminal box      : x_min <= C*z_N <= x_max  [enforced via C_e]")
        print(f"  Parameter layout  : [...| dyn_obs | delta (1)]")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def get_Koopman_model(self):
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model  = nz * (nz + nu)
        nv        = nz + nu

        del_K     = ca.MX.sym('del_K',    np_model)
        info_grad = ca.MX.sym('info_grad', nv)
        x_ref_k   = ca.MX.sym('x_ref_k',  nx)
        delta_sym = ca.MX.sym('delta',     1)

        if self.n_dynamic > 0:
            dyn_obs_p = ca.MX.sym('dyn_obs_p', 2 * self.n_dynamic)
            p = ca.vertcat(del_K, info_grad, x_ref_k, dyn_obs_p, delta_sym)
        else:
            p = ca.vertcat(del_K, info_grad, x_ref_k, delta_sym)

        # Dynamics
        delA_mat = ca.reshape(del_K[:nz*nz],         nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model], nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        # Physical states
        x_curr     = self.C @ z
        x_next     = self.C @ z_next
        y_curr     = x_curr[0];  z_curr_pos = x_curr[1]
        y_next     = x_next[0];  z_next_pos = x_next[1]

        h_stage_list    = []
        h_terminal_list = []

        def _h_curr(obs_y, obs_z, d_safe):
            return (y_curr - obs_y)**2 + (z_curr_pos - obs_z)**2 - d_safe**2

        def _h_next(obs_y, obs_z, d_safe):
            return (y_next - obs_y)**2 + (z_next_pos - obs_z)**2 - d_safe**2

        def _L_h_local(obs_y, obs_z):
            # Robust Lipschitz bound at next state, enlarged by delta:
            # covers any true next state within the uncertainty ball
            dist_next = ca.sqrt((y_next - obs_y)**2 + (z_next_pos - obs_z)**2)
            return 2.0 * (dist_next + delta_sym)

        # Static obstacles
        for obs in self.obstacles:
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            obs_y  = obs['center'][0]
            obs_z  = obs['center'][1]

            h_c     = _h_curr(obs_y, obs_z, d_safe)
            h_n     = _h_next(obs_y, obs_z, d_safe)
            L_h_loc = _L_h_local(obs_y, obs_z)

            h_stage_list.append(h_c)
            h_terminal_list.append(h_c)
            h_stage_list.append(h_n - (1.0 - self.alpha_cbf) * h_c - L_h_loc * delta_sym)

        # Dynamic obstacles
        for k_obs, obs in enumerate(self.dynamic_obstacles):
            d_safe  = obs['radius'] + obs.get('safety_margin', 0.0)
            obs_y   = dyn_obs_p[2 * k_obs]
            obs_z   = dyn_obs_p[2 * k_obs + 1]

            h_c     = _h_curr(obs_y, obs_z, d_safe)
            h_n     = _h_next(obs_y, obs_z, d_safe)
            L_h_loc = _L_h_local(obs_y, obs_z)

            h_stage_list.append(h_c)
            h_terminal_list.append(h_c)
            h_stage_list.append(h_n - (1.0 - self.alpha_cbf) * h_c - L_h_loc * delta_sym)

        if h_stage_list:
            con_h_expr   = ca.vertcat(*h_stage_list)
            con_h_expr_e = ca.vertcat(*h_terminal_list)
        else:
            con_h_expr   = ca.MX.zeros(0, 1)
            con_h_expr_e = ca.MX.zeros(0, 1)

        model = AcadosModel()
        model.name          = self.model_name
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None

        if h_stage_list:
            model.con_h_expr   = con_h_expr
            model.con_h_expr_e = con_h_expr_e

        return model

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_mpc(self):
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        # Linear state box: stages 0..N-1
        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C  = Lx
        ocp.constraints.D  = np.zeros((2*nx, nu))
        ocp.constraints.lg = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug = np.hstack([self.x_max, -self.x_min])

        # Terminal linear state box: stage N (was missing before)
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # Nonlinear CBF constraints
        n_stage    = 2 * self.n_obs
        n_terminal = self.n_obs

        if self.n_obs > 0:
            ocp.constraints.lh   = np.zeros(n_stage)
            ocp.constraints.uh   = np.full(n_stage, 1e8)
            ocp.constraints.lh_e = np.zeros(n_terminal)
            ocp.constraints.uh_e = np.full(n_terminal, 1e8)

            # CBF evolution rows (odd) soft for all obstacles
            # Pointwise rows (even) hard for static, soft for dynamic
            cbf_rows        = [2*i + 1 for i in range(self.n_obs)]
            dyn_pw_rows     = [2*self.n_static + 2*i for i in range(self.n_dynamic)]
            soft_rows_stage = np.array(sorted(set(cbf_rows + dyn_pw_rows)), dtype=int)

            soft_rows_terminal = np.arange(self.n_static, n_terminal, dtype=int) \
                                 if self.n_dynamic > 0 else np.array([], dtype=int)

            ocp.constraints.idxsh   = soft_rows_stage
            ocp.constraints.idxsh_e = soft_rows_terminal

            W_cbf = 1e3
            W_dyn = 1e5

            weights = np.array([
                W_dyn if r in dyn_pw_rows else W_cbf
                for r in soft_rows_stage
            ], dtype=float)
            weights_e = W_dyn * np.ones(len(soft_rows_terminal))

            ocp.cost.Zl = weights;   ocp.cost.Zu = weights
            ocp.cost.zl = weights;   ocp.cost.zu = weights
            ocp.cost.Zl_e = weights_e; ocp.cost.Zu_e = weights_e
            ocp.cost.zl_e = weights_e; ocp.cost.zu_e = weights_e

            print(f"✓ CBF constraints: {self.n_static} static + {self.n_dynamic} dynamic")
            print(f"  Stage rows    : {n_stage}  (pw hard for static, CBF rows soft)")
            print(f"  Terminal rows : {n_terminal} (pointwise) + box via C_e")
        else:
            print("⚠ No obstacles -- running without nonlinear CBF")
            print("  Terminal box constraint enforced via C_e")

        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP'
        ocp.solver_options.qp_solver_iter_max  = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq   = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol              = 1e-4
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0

        np_dynobs = 2 * self.n_dynamic
        ocp.parameter_values = np.concatenate([
            np.zeros(nz * (nz + nu)),
            np.zeros(nv),
            np.zeros(nx),
            np.zeros(np_dynobs),
            np.zeros(1),                # delta
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("="*80)
        return AcadosOcpSolver(ocp), ocp

    # ------------------------------------------------------------------
    # Parameter offset helpers
    # ------------------------------------------------------------------

    def _disturbance_offset(self):
        return self.nz * (self.nz + self.nu) + self.nv + self.nx + 2 * self.n_dynamic

    def _n_disturbance_params(self):
        return 1

    # ------------------------------------------------------------------
    # Runtime parameter updates
    # ------------------------------------------------------------------

    def update_disturbance_params(self, solver, delta):
        """Push delta (scalar) into every solver stage."""
        offset    = self._disturbance_offset()
        delta_val = float(delta)

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(offset + 1)
            p[offset] = delta_val
            solver.set(k, "p", p)

    def update_dynamic_obstacles(self, solver, positions):
        """Push current dynamic obstacle positions into every solver stage."""
        if self.n_dynamic == 0:
            return
        assert len(positions) == self.n_dynamic, \
            f"Expected {self.n_dynamic} positions, got {len(positions)}"

        dyn_offset  = self.nz * (self.nz + self.nu) + self.nv + self.nx
        dyn_vec     = np.array([c for pos in positions for c in pos], dtype=float)
        dist_offset = self._disturbance_offset()
        n_dist      = self._n_disturbance_params()

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(dist_offset + n_dist)
            p[dyn_offset : dyn_offset + 2 * self.n_dynamic] = dyn_vec
            solver.set(k, "p", p)

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """Update model adaptation + info gradients. Preserves dyn_obs and delta slices."""
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if not isinstance(x_ref_list, list):
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy() for _ in range(self.N_horizon + 1)]

        if len(x_ref_list) != self.N_horizon + 1:
            raise ValueError(
                f"x_ref_list must have length {self.N_horizon + 1}, "
                f"got {len(x_ref_list)}")

        np_model    = self.nz * (self.nz + self.nu)
        nv          = self.nv
        nx          = self.nx
        np_dynobs   = 2 * self.n_dynamic
        dyn_offset  = np_model + nv + nx
        dist_offset = self._disturbance_offset()
        n_dist      = self._n_disturbance_params()

        for k in range(self.N_horizon):
            core = np.concatenate([model_params, info_grad_list[k], x_ref_list[k]])
            try:
                p_prev     = solver.get(k, "p")
                dyn_slice  = p_prev[dyn_offset  : dyn_offset  + np_dynobs]
                dist_slice = p_prev[dist_offset : dist_offset + n_dist]
            except Exception:
                dyn_slice  = np.zeros(np_dynobs)
                dist_slice = np.zeros(n_dist)
            solver.set(k, "p", np.concatenate([core, dyn_slice, dist_slice]))

        # Terminal
        core_term = np.concatenate([model_params, np.zeros(nv),
                                    x_ref_list[self.N_horizon]])
        try:
            p_prev     = solver.get(self.N_horizon, "p")
            dyn_slice  = p_prev[dyn_offset  : dyn_offset  + np_dynobs]
            dist_slice = p_prev[dist_offset : dist_offset + n_dist]
        except Exception:
            dyn_slice  = np.zeros(np_dynobs)
            dist_slice = np.zeros(n_dist)
        solver.set(self.N_horizon, "p",
                   np.concatenate([core_term, dyn_slice, dist_slice]))

    # ------------------------------------------------------------------
    # Active learning
    # ------------------------------------------------------------------

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # ------------------------------------------------------------------
    # Safety monitoring
    # ------------------------------------------------------------------

    def check_cbf_satisfaction(self, x_current, x_next_nom=None,
                               delta=0.0, dynamic_positions=None):
        """
        Monitor safety at the current physical state.

        PRIMARY check  -- pointwise h(x_curr) >= 0 with nominal d_safe.
        Matches what the MPC hard-enforces for static obstacles.

        DIAGNOSTIC check (optional) -- CBF evolution condition using the
        same L_h formula as the controller, evaluated at x_next_nom.
        Only runs when x_next_nom is provided.

        Parameters
        ----------
        x_current       : np.ndarray (nx,)
        x_next_nom      : np.ndarray (nx,) or None
            Nominal next physical state = C @ ((A+dA) @ z_k + (B+dB) @ u_k).
            Compute in the loop and pass here for evolution monitoring.
        delta           : float
            Current tightening scalar. Used only for diagnostic CBF check.
        dynamic_positions : list of [y, z], length = n_dynamic, or None
            REQUIRED when n_dynamic > 0. Must be the same positions passed
            to update_dynamic_obstacles() so monitor matches solver state.
            Raises ValueError if omitted when n_dynamic > 0.

        Returns
        -------
        is_safe   : bool    -- True if all pointwise barriers >= 0
        min_h     : float   -- minimum pointwise barrier value
        violations: list    -- (obstacle_idx, h_value) for each h < 0
        """
        if self.n_obs == 0:
            return True, float('inf'), []

        # Enforce explicit dynamic positions -- no silent stale fallback
        if self.n_dynamic > 0 and dynamic_positions is None:
            raise ValueError(
                f"check_cbf_satisfaction: {self.n_dynamic} dynamic obstacle(s) present "
                f"but dynamic_positions was not provided. Pass the same positions used "
                f"in update_dynamic_obstacles() to keep monitor consistent with solver."
            )
        if dynamic_positions is not None and len(dynamic_positions) != self.n_dynamic:
            raise ValueError(
                f"check_cbf_satisfaction: expected {self.n_dynamic} dynamic positions, "
                f"got {len(dynamic_positions)}."
            )

        y_curr, z_curr = float(x_current[0]), float(x_current[1])
        min_h, violations, idx = float('inf'), [], 0

        # Build unified obstacle list with current centers
        all_obs     = list(self.obstacles)
        all_centers = [obs['center'] for obs in self.obstacles]

        for k_obs, obs in enumerate(self.dynamic_obstacles):
            all_obs.append(obs)
            all_centers.append(dynamic_positions[k_obs])  # always from caller

        for obs, center in zip(all_obs, all_centers):
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            cy, cz = float(center[0]), float(center[1])

            # Pointwise check -- primary safety monitor
            h_curr = (y_curr - cy)**2 + (z_curr - cz)**2 - d_safe**2
            min_h  = min(min_h, h_curr)
            if h_curr < 0:
                violations.append((idx, h_curr))

            # CBF evolution check -- diagnostic only
            if x_next_nom is not None:
                y_next = float(x_next_nom[0])
                z_next = float(x_next_nom[1])
                h_next  = (y_next - cy)**2 + (z_next - cz)**2 - d_safe**2
                dist_n  = np.sqrt((y_next - cy)**2 + (z_next - cz)**2)
                L_h_loc = 2.0 * (dist_n + float(delta))
                cbf_val = h_next - (1.0 - self.alpha_cbf) * h_curr - L_h_loc * float(delta)
                if cbf_val < -1e-6 and idx < self.n_static:
                    # Only warn for static obstacles where CBF row is soft
                    pass  # caller can log if needed

            idx += 1

        self.cbf_violations.append(min_h)
        return (min_h >= 0), min_h, violations

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def solve_with_fallback(self, solver, z_current,
                            x_current=None,
                            x_next_nom=None,
                            delta=0.0,
                            dynamic_positions=None,
                            verbose=False):
        """
        Set initial state, run solver, return optimal control.

        Parameters
        ----------
        solver           : AcadosOcpSolver
        z_current        : np.ndarray (nz,)  -- current lifted state
        x_current        : np.ndarray (nx,) or None
            Current physical state for safety monitoring.
        x_next_nom       : np.ndarray (nx,) or None
            Nominal next physical state for CBF evolution diagnostic.
            Compute as: C @ ((A+dA) @ z_current + (B+dB) @ u_prev)
        delta            : float
            Current tightening scalar, forwarded to check_cbf_satisfaction.
        dynamic_positions : list or None
            Current dynamic obstacle positions -- same as passed to
            update_dynamic_obstacles(). Required when n_dynamic > 0.
        verbose          : bool
        """
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        if x_current is not None and self.n_obs > 0:
            try:
                is_safe, min_h, viols = self.check_cbf_satisfaction(
                    x_current,
                    x_next_nom=x_next_nom,
                    delta=delta,
                    dynamic_positions=dynamic_positions
                )
                if not is_safe and verbose:
                    print(f"⚠ Pointwise CBF violation: h_min = {min_h:.6f}, "
                          f"{len(viols)} obstacle(s)")
            except ValueError as e:
                if verbose:
                    print(f"⚠ check_cbf_satisfaction skipped: {e}")

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            if verbose: print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return solver.get(0, "u"), status
        elif status == 2:
            if verbose: print(f"⚠ Max iterations (status 2)")
            return solver.get(0, "u"), status
        elif status == 4:
            if verbose: print(f"⚠ QP failure (status 4)")
            try:    return solver.get(0, "u"), status
            except: return None, status
        else:
            if verbose: print(f"✗ Solver failed with status {status}")
            try:    return solver.get(0, "u"), status
            except: return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet"); return
        print("\n" + "="*80)
        print("ACTIVE LEARNING MPC + TRUE CBF + SCALAR DISTURBANCE TIGHTENING")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves          : {len(self.solve_statuses)}")
        print(f"  Successful (status 0) : {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters  (status 2) : {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failures (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"  Other                 : "
              f"{sum(s not in (0,2,4) for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average : {np.mean(self.solve_times):.4f}s")
        print(f"  Max     : {np.max(self.solve_times):.4f}s")
        if len(self.solve_times) > 1:
            print(f"  Median  : {np.median(self.solve_times):.4f}s")
        if self.cbf_violations and self.n_obs > 0:
            n_viol = sum(h < 0 for h in self.cbf_violations)
            print(f"\nCBF Safety (pointwise h(x)>=0 monitoring):")
            print(f"  Static obstacles  : {self.n_static}")
            print(f"  Dynamic obstacles : {self.n_dynamic}")
            print(f"  Min barrier value : {np.min(self.cbf_violations):.6f}")
            print(f"  Mean barrier      : {np.mean(self.cbf_violations):.6f}")
            print(f"  Violations (h<0)  : {n_viol}")
            if n_viol == 0:
                print("  ✓ All CBFs satisfied -- collision-free")
            else:
                print("  ✗ CBF violated -- collision may have occurred!")
        print("="*80 + "\n")

"""
KoopmanActiveMPCManipulatorCBFLinearized
========================================
Active learning MPC with TRUE discrete-time CBF for linearized corridor constraints.

Changes from previous version:
-------------------------------
1. __init__ gains alpha_cbf parameter (default 0.1).

2. get_Koopman_model builds TRUE CBF constraints:
   - Pointwise faces  : h_lower = x - q_min >= 0
                        h_upper = q_max - x >= 0
   - CBF evolution    : h_lower(x_next) - (1-alpha)*h_lower(x_curr) >= 0
                        h_upper(x_next) - (1-alpha)*h_upper(x_curr) >= 0
   con_h_expr   = [h_lower, h_upper, cbf_lower, cbf_upper]  -- 4*nx per stage
   con_h_expr_e = [h_lower, h_upper]                         -- 2*nx terminal only

   Since h is linear in x, L_h = 1 exactly -- no Lipschitz tightening needed.
   x_next = C @ z_next is already available from disc_dyn_expr.

3. setup_mpc updates bounds to 4*nx stage / 2*nx terminal.
   CBF rows (indices 2*nx to 4*nx-1) are made SOFT with W_cbf=1e3
   so corridor transitions don't cause infeasibility.
   Pointwise rows stay hard.

4. update_solver_params_with_corridors is UNCHANGED -- still pushes
   [q_min, q_max] per stage; the CBF evolution is handled symbolically
   inside the model.

Everything else -- active learning, solver fallback, diagnostics -- UNCHANGED.
"""

import numpy as np
import casadi as ca
import time
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver


class KoopmanActiveMPCManipulatorCBFLinearized:
    """
    Active learning MPC with linearized corridor CBF (true discrete-time).

    Constraint layout per non-terminal stage (4*nx rows):
        rows 0      .. nx-1   : h_lower = x - q_min >= 0        (HARD, pointwise)
        rows nx     .. 2*nx-1 : h_upper = q_max - x >= 0        (HARD, pointwise)
        rows 2*nx   .. 3*nx-1 : cbf_lower >= 0                  (SOFT, evolution)
        rows 3*nx   .. 4*nx-1 : cbf_upper >= 0                  (SOFT, evolution)

    Terminal stage (2*nx rows):
        rows 0  .. nx-1  : h_lower (HARD)
        rows nx .. 2*nx-1: h_upper (HARD)

    CBF evolution condition for a linear barrier h(x) = x - q_min:
        h(x_next) - (1-alpha)*h(x_curr) >= 0
        => (x_next - q_min) - (1-alpha)*(x_curr - q_min) >= 0

    Since h is linear, L_h = 1 -- no additional tightening term needed.
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 robot, num_joints,
                 corridors=None,
                 alpha_cbf=0.1,
                 delta_q_max=0.5,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9):

        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)

        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q, dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R, dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.robot      = robot
        self.num_joints = num_joints
        self.corridors  = corridors
        self.delta_q_max = delta_q_max

        # NEW: CBF decay rate
        self.alpha_cbf = float(alpha_cbf)

        self.solve_times    = []
        self.solve_statuses = []
        self.prev_gradients = None
        self.linearized_bounds_cache = {}

        print(f"Initialized KoopmanActiveMPCManipulatorCBFLinearized (TRUE CBF)")
        print(f"  Joints     : {self.num_joints}")
        print(f"  Corridors  : {len(self.corridors) if corridors else 0}")
        print(f"  alpha_cbf  : {self.alpha_cbf}  (barrier must retain {(1-alpha_cbf)*100:.0f}% per step)")
        print(f"  Stage rows : 4*nx = {4*num_states}  (pw_lower, pw_upper, cbf_lower, cbf_upper)")
        print(f"  Term rows  : 2*nx = {2*num_states}  (pw_lower, pw_upper only)")

    # =========================================================================
    # Model: true discrete-time CBF
    # =========================================================================

    def get_Koopman_model(self):
        """
        Create Acados model with true discrete-time corridor CBF.

        Constraint expressions
        ----------------------
        con_h_expr   (4*nx per non-terminal stage):
            [x_curr - q_min,                                   <- pointwise lower
             q_max  - x_curr,                                   <- pointwise upper
             (x_next - q_min) - (1-alpha)*(x_curr - q_min),   <- CBF lower
             (q_max - x_next) - (1-alpha)*(q_max - x_curr)]   <- CBF upper

        con_h_expr_e (2*nx terminal stage):
            [x_curr - q_min,   <- pointwise lower
             q_max  - x_curr]  <- pointwise upper
        """
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model = nz * (nz + nu)
        nv       = nz + nu

        del_K          = ca.MX.sym('del_K',          np_model)
        info_grad      = ca.MX.sym('info_grad',       nv)
        x_ref_k        = ca.MX.sym('x_ref_k',         nx)
        q_min_corridor = ca.MX.sym('q_min_corridor',  nx)
        q_max_corridor = ca.MX.sym('q_max_corridor',  nx)

        p = ca.vertcat(del_K, info_grad, x_ref_k, q_min_corridor, q_max_corridor)

        # Dynamics
        delA_mat = ca.reshape(del_K[:nz*nz],         nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model], nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        # Physical states
        x_curr = self.C @ z
        x_next = self.C @ z_next   # reuse disc_dyn_expr -- same symbolic expression

        # ------------------------------------------------------------------
        # Pointwise faces (keep current state inside corridor)
        # ------------------------------------------------------------------
        h_lower = x_curr - q_min_corridor   # (nx,)
        h_upper = q_max_corridor - x_curr   # (nx,)

        # ------------------------------------------------------------------
        # True CBF evolution faces
        # h(x_next) - (1-alpha)*h(x_curr) >= 0
        # For linear h, L_h = 1 so no extra tightening term.
        # ------------------------------------------------------------------
        alpha = self.alpha_cbf
        cbf_lower = (x_next - q_min_corridor) - (1.0 - alpha) * h_lower
        cbf_upper = (q_max_corridor - x_next) - (1.0 - alpha) * h_upper

        # Stage constraint: all four blocks
        con_h_expr   = ca.vertcat(h_lower, h_upper, cbf_lower, cbf_upper)  # 4*nx
        # Terminal: pointwise only (no u_N to propagate through)
        con_h_expr_e = ca.vertcat(h_lower, h_upper)                         # 2*nx

        model = AcadosModel()
        model.name          = "koopman_manip_true_cbf"
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None
        model.con_h_expr    = con_h_expr
        model.con_h_expr_e  = con_h_expr_e

        return model

    # =========================================================================
    # Setup
    # =========================================================================

    def setup_mpc(self):
        """
        Setup MPC with true CBF corridor constraints.

        Stage  : 4*nx constraints -- pointwise (hard) + CBF evolution (soft)
        Terminal: 2*nx constraints -- pointwise only (hard)
        """
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        info_grad = p[np_model          : np_model + nv]
        x_ref_k   = p[np_model + nv     : np_model + nv + nx]

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C  = Lx
        ocp.constraints.D  = np.zeros((2*nx, nu))
        ocp.constraints.lg = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # ------------------------------------------------------------------
        # Constraint bounds
        # Stage:    4*nx  [pw_lower | pw_upper | cbf_lower | cbf_upper]
        # Terminal: 2*nx  [pw_lower | pw_upper]
        # ------------------------------------------------------------------
        n_stage    = 4 * nx
        n_terminal = 2 * nx

        ocp.constraints.lh   = np.zeros(n_stage)
        ocp.constraints.uh   = np.full(n_stage, 1e8)
        ocp.constraints.lh_e = np.zeros(n_terminal)
        ocp.constraints.uh_e = np.full(n_terminal, 1e8)

        # CBF evolution rows (2*nx .. 4*nx-1) are SOFT.
        # Pointwise rows (0 .. 2*nx-1) stay HARD.
        # At corridor transitions the robot may momentarily violate the
        # evolution condition even while remaining safely inside the corridor.
        cbf_idxsh = np.arange(2 * nx, 4 * nx, dtype=int)
        ocp.constraints.idxsh = cbf_idxsh
        # Terminal has no CBF rows, so no idxsh_e needed.

        W_cbf = 1e3   # penalise but don't hard-enforce CBF evolution
        n_soft = len(cbf_idxsh)
        ocp.cost.Zl = W_cbf * np.ones(n_soft)
        ocp.cost.Zu = W_cbf * np.ones(n_soft)
        ocp.cost.zl = W_cbf * np.ones(n_soft)
        ocp.cost.zu = W_cbf * np.ones(n_soft)

        print(f"✓ True CBF corridor constraints:")
        print(f"  Stage rows    : {n_stage}  "
              f"(rows 0..{2*nx-1} hard pointwise, rows {2*nx}..{n_stage-1} soft CBF)")
        print(f"  Terminal rows : {n_terminal}  (hard pointwise only)")

        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP'
        ocp.solver_options.qp_solver_iter_max  = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq   = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol              = 1e-4
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0

        np_model_val = nz * (nz + nu)
        ocp.parameter_values = np.concatenate([
            np.zeros(np_model_val),   # del_K
            np.zeros(nv),             # info_grad
            np.zeros(nx),             # x_ref_k
            self.x_min.copy(),        # q_min_corridor (init to global limits)
            self.x_max.copy(),        # q_max_corridor
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("=" * 80)
        return AcadosOcpSolver(ocp), ocp

    # =========================================================================
    # Corridor linearization (unchanged)
    # =========================================================================

    def _cartesian_to_joint_bounds_linear(self, x_min_cart, x_max_cart,
                                          y_min_cart, y_max_cart,
                                          z_min_cart, z_max_cart,
                                          q_nominal):
        num_states = len(q_nominal)

        T_ref = self.robot.fkine(q_nominal[:self.num_joints])
        p_ref = np.array(T_ref)[:3, 3]

        J = self.robot.jacob0(q_nominal[:self.num_joints], half='trans')

        p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
        p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref

        dq_min = np.full(self.num_joints, -self.delta_q_max)
        dq_max = np.full(self.num_joints,  self.delta_q_max)

        for j in range(self.num_joints):
            J_col = J[:, j]
            for dim in range(3):
                if abs(J_col[dim]) > 1e-6:
                    max_pos = p_max[dim] / J_col[dim]
                    min_neg = p_min[dim] / J_col[dim]
                    if J_col[dim] > 0:
                        dq_max[j] = min(dq_max[j], max_pos)
                        dq_min[j] = max(dq_min[j], min_neg)
                    else:
                        dq_max[j] = min(dq_max[j], min_neg)
                        dq_min[j] = max(dq_min[j], max_pos)

        q_min = self.x_min.copy()
        q_max = self.x_max.copy()
        q_min[:self.num_joints] = q_nominal[:self.num_joints] + dq_min
        q_max[:self.num_joints] = q_nominal[:self.num_joints] + dq_max
        q_min = np.maximum(q_min, self.x_min)
        q_max = np.minimum(q_max, self.x_max)

        return q_min, q_max

    def _get_cartesian_corridor_for_stage(self, trajectory_idx, mpc_stage,
                                          trajectory_velocity=1.0):
        if self.corridors is None or len(self.corridors) == 0:
            return -10.0, 10.0, -10.0, 10.0, -10.0, 10.0

        future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)

        active_corridors = [c for c in self.corridors
                            if c['start_idx'] <= future_idx < c['end_idx']]
        if not active_corridors:
            active_corridors = [self.corridors[-1]]

        return (min(c['x_min'] for c in active_corridors),
                max(c['x_max'] for c in active_corridors),
                min(c['y_min'] for c in active_corridors),
                max(c['y_max'] for c in active_corridors),
                min(c['z_min'] for c in active_corridors),
                max(c['z_max'] for c in active_corridors))

    # =========================================================================
    # Solver parameter update (unchanged interface)
    # =========================================================================

    def update_solver_params_with_corridors(self, solver, info_grad_list, del_A, del_B,
                                            x_ref_list, current_traj_idx,
                                            trajectory_velocity=1.0):
        """
        Push per-stage corridor bounds and model adaptation into solver.
        Interface is IDENTICAL to the previous version.
        The CBF evolution coupling is handled symbolically -- no changes needed here.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if not isinstance(x_ref_list, list):
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy() for _ in range(self.N_horizon + 1)]

        if len(x_ref_list) != self.N_horizon + 1:
            raise ValueError(f"x_ref_list must have length {self.N_horizon+1}, "
                             f"got {len(x_ref_list)}")

        for k in range(self.N_horizon):
            bounds = self._get_cartesian_corridor_for_stage(
                current_traj_idx, k, trajectory_velocity)
            q_min_k, q_max_k = self._cartesian_to_joint_bounds_linear(
                *bounds, x_ref_list[k])

            if np.any(q_min_k >= q_max_k):
                print(f"⚠ Invalid bounds at stage {k}, using global")
                q_min_k = self.x_min
                q_max_k = self.x_max

            solver.set(k, "p", np.concatenate([
                model_params, info_grad_list[k], x_ref_list[k],
                q_min_k, q_max_k
            ]))

        # Terminal stage
        bounds_N = self._get_cartesian_corridor_for_stage(
            current_traj_idx, self.N_horizon, trajectory_velocity)
        q_min_N, q_max_N = self._cartesian_to_joint_bounds_linear(
            *bounds_N, x_ref_list[self.N_horizon])

        solver.set(self.N_horizon, "p", np.concatenate([
            model_params, np.zeros(self.nv), x_ref_list[self.N_horizon],
            q_min_N, q_max_N
        ]))

    # =========================================================================
    # Active learning (unchanged)
    # =========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(G_k + 10 * self.epsilon * np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # =========================================================================
    # Solver (unchanged)
    # =========================================================================

    def solve_with_fallback(self, solver, z_current, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            if verbose: print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return solver.get(0, "u"), status
        elif status == 2:
            if verbose: print(f"⚠ Max iterations")
            return solver.get(0, "u"), status
        elif status == 4:
            if verbose: print(f"⚠ QP failure -- corridor CBF may be infeasible")
            try:    return solver.get(0, "u"), status
            except: return None, status
        else:
            if verbose: print(f"✗ Solver failed with status {status}")
            try:    return solver.get(0, "u"), status
            except: return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet"); return
        print("\n" + "="*80)
        print("MANIPULATOR ACTIVE LEARNING MPC + TRUE DISCRETE-TIME CBF")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves         : {len(self.solve_statuses)}")
        print(f"  Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters  (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failure (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average : {np.mean(self.solve_times):.4f}s")
        print(f"  Max     : {np.max(self.solve_times):.4f}s")
        print(f"  Min     : {np.min(self.solve_times):.4f}s")
        print("="*80 + "\n")
        
class KoopmanActiveMPCManipulatorCBFLinearizedOld():
    """
    Active learning MPC with LINEARIZED corridor CBF.
    
    Uses Jacobian-based linearization around reference trajectory.
    Compatible with your existing corridor utilities.
    
    Advantages over full nonlinear FK:
    - Faster (linear constraints)
    - Uses your proven cartesian_to_joint_bounds_linear()
    - No need to implement FK in CasADi
    - More reliable convergence
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 robot, num_joints,
                 corridors=None,
                 delta_q_max=0.5,  # From your cartesian_to_joint_bounds_linear
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9):
        """
        Parameters:
        -----------
        robot : roboticstoolbox.Robot
            Robot object with .fkine() and .jacob0() methods
        num_joints : int
            Number of robot joints
        corridors : list of dict
            From generate_manipulator_corridors()
        delta_q_max : float
            Max joint deviation for linearization (from your function)
        """
        
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)
        
        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu
        
        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)
        
        self.z_init = np.array(z_init, dtype=float)
        self.Tf = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q = np.array(Q, dtype=float)
        self.QN = np.array(QN, dtype=float)
        self.R = np.array(R, dtype=float)
        
        # Active learning
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing = float(gradient_smoothing)
        
        # Manipulator
        self.robot = robot
        self.num_joints = num_joints
        self.corridors = corridors
        self.delta_q_max = delta_q_max
        
        # Diagnostics
        self.solve_times = []
        self.solve_statuses = []
        
        # For gradient smoothing
        self.prev_gradients = None
        
        # Store linearized bounds per stage
        self.linearized_bounds_cache = {}
        
        print(f"Initialized Active Learning MPC with Linearized Corridor CBF")
        print(f"  - Joints: {self.num_joints}")
        print(f"  - Corridors: {len(self.corridors) if corridors else 0}")
        print(f"  - Using Jacobian linearization (efficient!)")


    def get_Koopman_model(self):
        """Create model with linearized corridor CBF."""
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)

        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        
        # Parameters: model adaptation
        np_params_model = nz * (nz + nu)
        del_K = ca.MX.sym('del_K', np_params_model)
        
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        # Parameters: information gradient
        nv = nz + nu
        info_grad = ca.MX.sym('info_grad', nv)
        
        # Parameters: reference state
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        # Parameters: linearized corridor bounds (q_min, q_max for full state)
        q_min_corridor = ca.MX.sym('q_min_corridor', nx)
        q_max_corridor = ca.MX.sym('q_max_corridor', nx)
        
        p = ca.vertcat(del_K, info_grad, x_ref_k, q_min_corridor, q_max_corridor)
        
        # Dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        # ====================================================================
        # LINEARIZED CORRIDOR CBF
        # ====================================================================
        # Physical state
        x = self.C @ z
        
        # Box constraints on state (linearized from Cartesian corridors)
        # These bounds come from your cartesian_to_joint_bounds_linear()
        
        # CBF: q_min <= x <= q_max
        # Reformulated as: h >= 0
        h_lower = x - q_min_corridor  # x >= q_min
        h_upper = q_max_corridor - x  # x <= q_max
        
        # Stack all constraints
        h_corridor = ca.vertcat(h_lower, h_upper)  # 2*nx constraints
        # ====================================================================
        
        model = AcadosModel()
        model.name = "koopman_active_manip_cbf_linear"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None
        
        # Add corridor CBF
        model.con_h_expr = h_corridor
        model.con_h_expr_e = h_corridor

        return model


    def setup_mpc(self):
        """Setup MPC with linearized corridor CBF."""
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # EXTERNAL cost for active learning
        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        # Extract parameters
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        info_grad = p[np_params_model:np_params_model + nv]
        x_ref_k = p[np_params_model + nv:np_params_model + nv + nx]
        
        # Physical state
        x = self.C @ z
        
        # Tracking cost
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        
        # Information cost
        v_k = ca.vertcat(z, u)
        info_cost = -self.beta * ca.dot(info_grad, v_k)
        
        stage_cost = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
        
        ocp.model.cost_expr_ext_cost = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        # Constraints
        ocp.constraints.x0 = self.z_init
        ocp.constraints.lbu = self.u_min
        ocp.constraints.ubu = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        # Global state bounds (joint limits)
        # NOTE: These are overridden by corridor CBF per stage
        Lx = np.vstack([self.C, -self.C])
        lh = np.hstack([self.x_min, -self.x_max])
        uh = np.hstack([self.x_max, -self.x_min])

        ocp.constraints.C = Lx
        ocp.constraints.D = np.zeros((2*nx, nu))
        ocp.constraints.lg = lh
        ocp.constraints.ug = uh

        # Corridor CBF bounds (2*nx constraints: lower + upper)
        n_corridor_cbf = 2 * nx
        ocp.constraints.lh = np.zeros(n_corridor_cbf)
        ocp.constraints.uh = np.full(n_corridor_cbf, 1e6)
        
        ocp.constraints.lh_e = np.zeros(n_corridor_cbf)
        ocp.constraints.uh_e = np.full(n_corridor_cbf, 1e6)
        
        print(f"✓ Added {n_corridor_cbf} linearized corridor CBF constraints per stage")

        # Solver options
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        ocp.solver_options.qp_solver_iter_max = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol = 1e-4
        
        ocp.solver_options.levenberg_marquardt = 1e-2
        ocp.solver_options.print_level = 0
        
        # Parameter initialization
        np_params_model = nz * (nz + nu)
        info_grad_init = np.zeros(self.nv)
        x_ref_init = np.zeros(nx)
        q_min_init = self.x_min.copy()
        q_max_init = self.x_max.copy()
        
        ocp.parameter_values = np.concatenate([
            np.zeros(np_params_model),
            info_grad_init,
            x_ref_init,
            q_min_init,
            q_max_init
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp


    # ========================================================================
    # CORRIDOR LINEARIZATION (uses your existing functions!)
    # ========================================================================

    def _cartesian_to_joint_bounds_linear(self, x_min_cart, x_max_cart,
                                         y_min_cart, y_max_cart,
                                         z_min_cart, z_max_cart,
                                         q_nominal):
        """
        YOUR EXACT FUNCTION from corridor_utils.py
        
        Convert Cartesian corridor to joint bounds via Jacobian linearization.
        """
        num_states = len(q_nominal)
        
        # End-effector position at nominal
        T_ref = self.robot.fkine(q_nominal[:self.num_joints])
        p_ref = np.array(T_ref)[:3, 3]
        
        # Jacobian at nominal
        J = self.robot.jacob0(q_nominal[:self.num_joints], half='trans')
        
        # Cartesian bounds relative to reference
        p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
        p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref
        
        # Conservative joint POSITION bounds
        dq_min = np.full(self.num_joints, -self.delta_q_max)
        dq_max = np.full(self.num_joints, self.delta_q_max)
        
        for j in range(self.num_joints):
            J_col = J[:, j]
            
            for dim in range(3):
                if abs(J_col[dim]) > 1e-6:
                    max_pos = p_max[dim] / J_col[dim]
                    min_neg = p_min[dim] / J_col[dim]
                    
                    if J_col[dim] > 0:
                        dq_max[j] = min(dq_max[j], max_pos)
                        dq_min[j] = max(dq_min[j], min_neg)
                    else:
                        dq_max[j] = min(dq_max[j], min_neg)
                        dq_min[j] = max(dq_min[j], max_pos)
        
        # Create bounds for FULL state (positions + velocities)
        q_min = self.x_min.copy()
        q_max = self.x_max.copy()
        
        # Update only POSITION bounds
        q_min[:self.num_joints] = q_nominal[:self.num_joints] + dq_min
        q_max[:self.num_joints] = q_nominal[:self.num_joints] + dq_max
        
        # Clip to global limits
        q_min = np.maximum(q_min, self.x_min)
        q_max = np.minimum(q_max, self.x_max)
        
        return q_min, q_max


    def _get_cartesian_corridor_for_stage(self, trajectory_idx, mpc_stage,
                                         trajectory_velocity=1.0):
        """
        YOUR EXACT FUNCTION from corridor_utils.py
        
        Get Cartesian corridor bounds for a specific MPC stage.
        """
        if self.corridors is None or len(self.corridors) == 0:
            # No corridors: use large bounds
            return -10.0, 10.0, -10.0, 10.0, -10.0, 10.0
        
        future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)
        
        # Find active corridors
        active_corridors = []
        for corridor in self.corridors:
            if (future_idx >= corridor['start_idx'] and
                future_idx < corridor['end_idx']):
                active_corridors.append(corridor)
        
        if not active_corridors:
            active_corridors = [self.corridors[-1]]
        
        # Union of overlapping corridors
        x_min = min(c['x_min'] for c in active_corridors)
        x_max = max(c['x_max'] for c in active_corridors)
        y_min = min(c['y_min'] for c in active_corridors)
        y_max = max(c['y_max'] for c in active_corridors)
        z_min = min(c['z_min'] for c in active_corridors)
        z_max = max(c['z_max'] for c in active_corridors)
        
        return x_min, x_max, y_min, y_max, z_min, z_max


    def update_solver_params_with_corridors(self, solver, info_grad_list, del_A, del_B,
                                           x_ref_list, current_traj_idx,
                                           trajectory_velocity=1.0):
        """
        Update solver with corridor CBF bounds.
        
        This REPLACES your update_mpc_with_corridors() function.
        Uses your cartesian_to_joint_bounds_linear() internally.
        """
        del_A_flat = del_A.flatten(order='F')
        del_B_flat = del_B.flatten(order='F')
        model_params = np.concatenate([del_A_flat, del_B_flat])
        
        # Validate
        if isinstance(x_ref_list, list):
            if len(x_ref_list) != self.N_horizon + 1:
                raise ValueError(f"x_ref_list must have length {self.N_horizon + 1}")
        else:
            x_ref_array = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_array.copy() for _ in range(self.N_horizon + 1)]
        
        # Update each stage
        for k in range(self.N_horizon):
            # Get Cartesian corridor bounds
            x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c = \
                self._get_cartesian_corridor_for_stage(
                    current_traj_idx, k, trajectory_velocity
                )
            
            # Linearize to joint bounds using YOUR function
            q_min_stage, q_max_stage = self._cartesian_to_joint_bounds_linear(
                x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c,
                x_ref_list[k]  # Nominal state for linearization
            )
            
            # Verify bounds are valid
            if np.any(q_min_stage >= q_max_stage):
                print(f"⚠ Warning: Invalid bounds at stage {k}, using global")
                q_min_stage = self.x_min
                q_max_stage = self.x_max
            
            # Set parameters
            params_k = np.concatenate([
                model_params,
                info_grad_list[k],
                x_ref_list[k],
                q_min_stage,
                q_max_stage
            ])
            solver.set(k, "p", params_k)
        
        # Terminal
        x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c = \
            self._get_cartesian_corridor_for_stage(
                current_traj_idx, self.N_horizon, trajectory_velocity
            )
        
        q_min_term, q_max_term = self._cartesian_to_joint_bounds_linear(
            x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c,
            x_ref_list[self.N_horizon]
        )
        
        terminal_params = np.concatenate([
            model_params,
            np.zeros(self.nv),
            x_ref_list[self.N_horizon],
            q_min_term,
            q_max_term
        ])
        solver.set(self.N_horizon, "p", terminal_params)


    # ========================================================================
    # ACTIVE LEARNING (unchanged)
    # ========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        n_total = V_combined.shape[1]
        if n_total <= window_size:
            V_window = V_combined
        else:
            V_window = V_combined[:, -window_size:]
        return V_window @ V_window.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        
        if k == 0 or Z_pred is None:
            return V_obs
        
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]
        
        if self.gramian_window_size is None:
            window_size = len(Z_obs)
        else:
            window_size = self.gramian_window_size
        
        G_list = []
        V_list = []
        
        for k in range(self.N_horizon):
            V_combined = self._build_combined_data_matrix(
                Z_obs, U_obs, Z_pred, U_pred, k
            )
            
            G_k = self._compute_gramian_sliding_window(V_combined, window_size)
            G_list.append(G_k)
            V_list.append(V_combined)
        
        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_k_reg = G_k + self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
                cond = np.linalg.cond(G_k_inv)
                if cond > 1e10:
                    G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
                    G_k_inv = np.linalg.inv(G_k_reg)
            except np.linalg.LinAlgError:
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            gradient_raw = 2.0 * G_k_inv @ np.sum(V_k, axis=1)
            
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                alpha = self.gradient_smoothing
                gradient = alpha * self.prev_gradients[k] + (1 - alpha) * gradient_raw
            else:
                gradient = gradient_raw
            
            grad_list.append(gradient)
        
        self.prev_gradients = [g.copy() for g in grad_list]
        
        return grad_list


    # ========================================================================
    # SOLVER METHODS
    # ========================================================================

    def solve_with_fallback(self, solver, z_current, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)
        
        start_time = time.time()
        status = solver.solve()
        solve_time = time.time() - start_time
        
        self.solve_times.append(solve_time)
        self.solve_statuses.append(status)
        
        if status == 0:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"✓ Solved in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"⚠ Max iterations")
            return u_opt, status
        
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure - corridor CBF may be infeasible")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                return None, status
        
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:
                u_opt = solver.get(0, "u")
                return u_opt, status
            except:
                return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("MANIPULATOR ACTIVE LEARNING MPC + LINEARIZED CORRIDOR CBF")
        print("="*80)
        
        print(f"\nSolver Performance:")
        print(f"  Total solves: {len(self.solve_statuses)}")
        print(f"  Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failures (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        
        print(f"\nTiming:")
        print(f"  Average: {np.mean(self.solve_times):.4f}s")
        print(f"  Max: {np.max(self.solve_times):.4f}s")
        print(f"  Min: {np.min(self.solve_times):.4f}s")
        
        print("="*80 + "\n")

"""
KoopmanActiveMPCManipulatorCBFLinearized
========================================
Active learning Koopman MPC with true discrete-time corridor CBF
and scalar disturbance tightening for manipulator systems.

Uncertainty handling
--------------------
The adaptive Koopman update introduces a prediction residual
    d_k = (W*_k - W_hat_k) v_k
which displaces the true next physical state from the nominal:
    x_true_next = x_nom_next + C d_k

For the linearised corridor barrier h(x) = x - q_min (lower face),
the Lipschitz constant is L_h = 1 exactly (constant gradient).
The tightened CBF evolution constraint is therefore:

    h(x_nom_next) - (1-alpha)*h(x_curr) - delta_k >= 0

where delta_k = r_bar is the conformal bound on ||C d_k||.
No L_h multiplication needed -- the linear barrier absorbs the
disturbance with unit gain, making this cleaner than the circular
obstacle case.

Parameter vector layout (per stage)
-------------------------------------
[ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx)
  | q_min_corridor (nx) | q_max_corridor (nx) | delta (1) ]

Constraint layout per non-terminal stage (4*nx rows):
    rows 0      .. nx-1   : h_lower = x - q_min >= 0          (HARD, pointwise)
    rows nx     .. 2*nx-1 : h_upper = q_max - x >= 0          (HARD, pointwise)
    rows 2*nx   .. 3*nx-1 : cbf_lower - delta >= 0            (SOFT, evolution)
    rows 3*nx   .. 4*nx-1 : cbf_upper - delta >= 0            (SOFT, evolution)

Terminal stage (2*nx rows):
    rows 0  .. nx-1  : h_lower (HARD)
    rows nx .. 2*nx-1: h_upper (HARD)

In the loop
-----------
    delta = disturbance_tightener.step(d_k, k=i)          # or delta_tight_init_full
    controller.update_disturbance_params(solver, delta)
    controller.update_solver_params_with_corridors(solver, ...)
"""




class KoopmanActiveMPCManipulatorUncertianCBFLinearized:
    """
    Active learning MPC with linearised corridor CBF and conformal tightening.

    Since the corridor barriers h(x) = x - q_min and h(x) = q_max - x are
    linear in x, their Lipschitz constant is L_h = 1 exactly. The tightening
    term is therefore delta_k directly (no L_h multiplication), making this
    less conservative than the circular obstacle case.
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 robot, num_joints,
                 corridors=None,
                 alpha_cbf=0.1,
                 delta_q_max=0.5,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9):

        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)

        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q, dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R, dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.robot       = robot
        self.num_joints  = num_joints
        self.corridors   = corridors
        self.delta_q_max = delta_q_max
        self.alpha_cbf   = float(alpha_cbf)

        self.solve_times    = []
        self.solve_statuses = []
        self.prev_gradients = None
        self.linearized_bounds_cache = {}

        print(f"Initialized KoopmanActiveMPCManipulatorCBFLinearized")
        print(f"  Joints      : {self.num_joints}")
        print(f"  Corridors   : {len(self.corridors) if corridors else 0}")
        print(f"  alpha_cbf   : {self.alpha_cbf}  "
              f"(barrier retains {(1-alpha_cbf)*100:.0f}% per step)")
        print(f"  L_h         : 1  (exact, linear barrier -- no multiplication needed)")
        print(f"  Stage rows  : 4*nx = {4*num_states}  "
              f"(pw_lower, pw_upper, cbf_lower-delta, cbf_upper-delta)")
        print(f"  Term rows   : 2*nx = {2*num_states}  (pw_lower, pw_upper only)")
        print(f"  Param tail  : [...| q_min (nx) | q_max (nx) | delta (1)]")

    # =========================================================================
    # Parameter offset helper
    # =========================================================================

    def _delta_offset(self):
        """
        Index of delta in the parameter vector.
        Layout: del_K | info_grad | x_ref_k | q_min (nx) | q_max (nx) | delta
        """
        return self.nz * (self.nz + self.nu) + self.nv + self.nx + 2 * self.nx

    # =========================================================================
    # Model: true discrete-time CBF with uncertainty tightening
    # =========================================================================

    def get_Koopman_model(self):
        """
        Build Acados model with tightened corridor CBF.

        For linear h, L_h = 1, so the tightened CBF evolution is:
            (x_next - q_min) - (1-alpha)*(x_curr - q_min) - delta >= 0   [lower]
            (q_max - x_next) - (1-alpha)*(q_max - x_curr) - delta >= 0   [upper]

        delta is a runtime parameter pushed per-step from the loop.

        con_h_expr   (4*nx): [h_lower | h_upper | cbf_lower | cbf_upper]
        con_h_expr_e (2*nx): [h_lower | h_upper]
        """
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model = nz * (nz + nu)
        nv       = nz + nu

        del_K          = ca.MX.sym('del_K',          np_model)
        info_grad      = ca.MX.sym('info_grad',       nv)
        x_ref_k        = ca.MX.sym('x_ref_k',        nx)
        q_min_corridor = ca.MX.sym('q_min_corridor', nx)
        q_max_corridor = ca.MX.sym('q_max_corridor', nx)
        delta_sym      = ca.MX.sym('delta',           1)   # conformal tightening

        p = ca.vertcat(del_K, info_grad, x_ref_k,
                       q_min_corridor, q_max_corridor, delta_sym)

        # Dynamics
        delA_mat = ca.reshape(del_K[:nz*nz],         nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model], nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        # Physical states
        x_curr = self.C @ z
        x_next = self.C @ z_next

        # ------------------------------------------------------------------
        # Pointwise faces  (L_h = 1, no tightening here -- hard enforced)
        # ------------------------------------------------------------------
        h_lower = x_curr - q_min_corridor   # (nx,)  h >= 0 means inside lower wall
        h_upper = q_max_corridor - x_curr   # (nx,)  h >= 0 means inside upper wall

        # ------------------------------------------------------------------
        # CBF evolution faces with uncertainty tightening
        # Since L_h = 1 for linear barriers, tightening subtracts delta directly.
        # This is the sufficient condition for:
        #   P(h(x_true_next) >= (1-alpha)*h(x_curr)) >= 1 - gamma
        # ------------------------------------------------------------------
        alpha = self.alpha_cbf

        cbf_lower = (x_next - q_min_corridor) \
                    - (1.0 - alpha) * h_lower \
                    - delta_sym      # L_h = 1, so just subtract delta

        cbf_upper = (q_max_corridor - x_next) \
                    - (1.0 - alpha) * h_upper \
                    - delta_sym      # L_h = 1, so just subtract delta

        # Stage: all four blocks
        con_h_expr   = ca.vertcat(h_lower, h_upper, cbf_lower, cbf_upper)  # 4*nx
        # Terminal: pointwise only (no u_N to propagate through)
        con_h_expr_e = ca.vertcat(h_lower, h_upper)                         # 2*nx

        model = AcadosModel()
        model.name          = "koopman_manip_cbf_uncertain"
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None
        model.con_h_expr    = con_h_expr
        model.con_h_expr_e  = con_h_expr_e

        return model

    # =========================================================================
    # Setup
    # =========================================================================

    def setup_mpc(self):
        """
        Setup MPC with tightened corridor CBF.

        Stage  : 4*nx -- pointwise (hard) + tightened CBF evolution (soft)
        Terminal: 2*nx -- pointwise only (hard)
        """
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        # Global state box: stages 0..N-1 and terminal
        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C    = Lx
        ocp.constraints.D    = np.zeros((2*nx, nu))
        ocp.constraints.lg   = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug   = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # ------------------------------------------------------------------
        # Nonlinear corridor + CBF constraints
        # Stage   : 4*nx  [pw_lower | pw_upper | cbf_lower | cbf_upper]
        # Terminal: 2*nx  [pw_lower | pw_upper]
        # ------------------------------------------------------------------
        n_stage    = 4 * nx
        n_terminal = 2 * nx

        ocp.constraints.lh   = np.zeros(n_stage)
        ocp.constraints.uh   = np.full(n_stage, 1e8)
        ocp.constraints.lh_e = np.zeros(n_terminal)
        ocp.constraints.uh_e = np.full(n_terminal, 1e8)

        # CBF evolution rows (2*nx .. 4*nx-1) soft -- corridor transitions
        # can temporarily violate the evolution condition even when safely
        # inside the corridor.
        # Pointwise rows (0 .. 2*nx-1) hard -- primary safety certificate.
        cbf_idxsh = np.arange(2 * nx, 4 * nx, dtype=int)
        ocp.constraints.idxsh = cbf_idxsh
        # Terminal has no CBF rows, so no idxsh_e needed.

        W_cbf = 1e3
        n_soft = len(cbf_idxsh)
        ocp.cost.Zl = W_cbf * np.ones(n_soft)
        ocp.cost.Zu = W_cbf * np.ones(n_soft)
        ocp.cost.zl = W_cbf * np.ones(n_soft)
        ocp.cost.zu = W_cbf * np.ones(n_soft)

        print(f"✓ Tightened corridor CBF constraints:")
        print(f"  Stage rows    : {n_stage}  "
              f"(rows 0..{2*nx-1} hard pointwise, "
              f"rows {2*nx}..{n_stage-1} soft CBF-delta)")
        print(f"  Terminal rows : {n_terminal}  (hard pointwise only)")
        print(f"  Tightening    : L_h=1, so CBF rows subtract delta directly")

        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP'
        ocp.solver_options.qp_solver_iter_max  = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq   = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol              = 1e-4
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0

        np_model_val = nz * (nz + nu)
        ocp.parameter_values = np.concatenate([
            np.zeros(np_model_val),   # del_K
            np.zeros(nv),             # info_grad
            np.zeros(nx),             # x_ref_k
            self.x_min.copy(),        # q_min_corridor (init to global limits)
            self.x_max.copy(),        # q_max_corridor
            np.zeros(1),              # delta (tightening scalar, init to 0)
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("=" * 80)
        return AcadosOcpSolver(ocp), ocp

    # =========================================================================
    # Runtime parameter updates
    # =========================================================================

    def update_disturbance_params(self, solver, delta):
        """
        Push delta (conformal tightening scalar) into every solver stage.

        Call BEFORE solve_with_fallback at every timestep, after
        DisturbanceTightening.step() returns delta.

        Parameters
        ----------
        solver : AcadosOcpSolver
        delta  : float -- r_bar from DisturbanceTightening.step(),
                          or delta_tight_init_full during warmup
        """
        offset    = self._delta_offset()
        delta_val = float(delta)

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(offset + 1)
            p[offset] = delta_val
            solver.set(k, "p", p)

    def update_solver_params_with_corridors(self, solver, info_grad_list,
                                            del_A, del_B, x_ref_list,
                                            current_traj_idx,
                                            trajectory_velocity=1.0):
        """
        Push per-stage corridor bounds and model adaptation into solver.
        Preserves the delta slice at the tail of the parameter vector.

        Call AFTER update_disturbance_params so the delta written there
        is not overwritten.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if not isinstance(x_ref_list, list):
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy() for _ in range(self.N_horizon + 1)]

        if len(x_ref_list) != self.N_horizon + 1:
            raise ValueError(f"x_ref_list must have length {self.N_horizon+1}, "
                             f"got {len(x_ref_list)}")

        offset_delta = self._delta_offset()

        for k in range(self.N_horizon):
            bounds = self._get_cartesian_corridor_for_stage(
                current_traj_idx, k, trajectory_velocity)
            q_min_k, q_max_k = self._cartesian_to_joint_bounds_linear(
                *bounds, x_ref_list[k])

            if np.any(q_min_k >= q_max_k):
                print(f"⚠ Invalid corridor bounds at stage {k}, using global")
                q_min_k = self.x_min
                q_max_k = self.x_max

            # Preserve delta slice that was written by update_disturbance_params
            try:
                p_prev    = solver.get(k, "p")
                delta_val = p_prev[offset_delta : offset_delta + 1]
            except Exception:
                delta_val = np.zeros(1)

            solver.set(k, "p", np.concatenate([
                model_params, info_grad_list[k], x_ref_list[k],
                q_min_k, q_max_k, delta_val
            ]))

        # Terminal stage
        bounds_N = self._get_cartesian_corridor_for_stage(
            current_traj_idx, self.N_horizon, trajectory_velocity)
        q_min_N, q_max_N = self._cartesian_to_joint_bounds_linear(
            *bounds_N, x_ref_list[self.N_horizon])

        try:
            p_prev    = solver.get(self.N_horizon, "p")
            delta_val = p_prev[offset_delta : offset_delta + 1]
        except Exception:
            delta_val = np.zeros(1)

        solver.set(self.N_horizon, "p", np.concatenate([
            model_params, np.zeros(self.nv), x_ref_list[self.N_horizon],
            q_min_N, q_max_N, delta_val
        ]))

    # =========================================================================
    # Corridor linearisation (unchanged)
    # =========================================================================

    def _cartesian_to_joint_bounds_linear(self, x_min_cart, x_max_cart,
                                          y_min_cart, y_max_cart,
                                          z_min_cart, z_max_cart,
                                          q_nominal):
        T_ref = self.robot.fkine(q_nominal[:self.num_joints])
        p_ref = np.array(T_ref)[:3, 3]
        J     = self.robot.jacob0(q_nominal[:self.num_joints], half='trans')

        p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
        p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref

        dq_min = np.full(self.num_joints, -self.delta_q_max)
        dq_max = np.full(self.num_joints,  self.delta_q_max)

        for j in range(self.num_joints):
            J_col = J[:, j]
            for dim in range(3):
                if abs(J_col[dim]) > 1e-6:
                    max_pos = p_max[dim] / J_col[dim]
                    min_neg = p_min[dim] / J_col[dim]
                    if J_col[dim] > 0:
                        dq_max[j] = min(dq_max[j], max_pos)
                        dq_min[j] = max(dq_min[j], min_neg)
                    else:
                        dq_max[j] = min(dq_max[j], min_neg)
                        dq_min[j] = max(dq_min[j], max_pos)

        q_min = self.x_min.copy()
        q_max = self.x_max.copy()
        q_min[:self.num_joints] = q_nominal[:self.num_joints] + dq_min
        q_max[:self.num_joints] = q_nominal[:self.num_joints] + dq_max
        q_min = np.maximum(q_min, self.x_min)
        q_max = np.minimum(q_max, self.x_max)

        return q_min, q_max

    def _get_cartesian_corridor_for_stage(self, trajectory_idx, mpc_stage,
                                          trajectory_velocity=1.0):
        if self.corridors is None or len(self.corridors) == 0:
            return -10.0, 10.0, -10.0, 10.0, -10.0, 10.0

        future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)

        active = [c for c in self.corridors
                  if c['start_idx'] <= future_idx < c['end_idx']]
        if not active:
            active = [self.corridors[-1]]

        return (min(c['x_min'] for c in active),
                max(c['x_max'] for c in active),
                min(c['y_min'] for c in active),
                max(c['y_max'] for c in active),
                min(c['z_min'] for c in active),
                max(c['z_max'] for c in active))

    # =========================================================================
    # Active learning (unchanged)
    # =========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # =========================================================================
    # Solver
    # =========================================================================

    def solve_with_fallback(self, solver, z_current, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            if verbose: print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return solver.get(0, "u"), status
        elif status == 2:
            if verbose: print(f"⚠ Max iterations")
            return solver.get(0, "u"), status
        elif status == 4:
            if verbose: print(f"⚠ QP failure -- tightened corridor CBF infeasible")
            try:    return solver.get(0, "u"), status
            except: return None, status
        else:
            if verbose: print(f"✗ Solver failed with status {status}")
            try:    return solver.get(0, "u"), status
            except: return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet"); return
        print("\n" + "="*80)
        print("MANIPULATOR ACTIVE LEARNING MPC + TIGHTENED CORRIDOR CBF")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves         : {len(self.solve_statuses)}")
        print(f"  Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters  (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failure (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average : {np.mean(self.solve_times):.4f}s")
        print(f"  Max     : {np.max(self.solve_times):.4f}s")
        print(f"  Min     : {np.min(self.solve_times):.4f}s")
        print("="*80 + "\n")


"""
koopman_mpc_manipulator_cbf.py
================================
KoopmanActiveMPCManipulatorCBFLinearized with:
  - Cartesian corridor CBF (linearised, L_h=1)
  - Joint space obstacle CBF (circular, local L_h)
  - Scalar conformal disturbance tightening (delta only)
  - Terminal box via C_e/lg_e/ug_e

Constraint layout per non-terminal stage
-----------------------------------------
  rows 0      .. nx-1       : h_lower = x - q_min >= 0          (HARD)
  rows nx     .. 2*nx-1     : h_upper = q_max - x >= 0          (HARD)
  rows 2*nx   .. 3*nx-1     : cbf_lower - delta >= 0            (SOFT)
  rows 3*nx   .. 4*nx-1     : cbf_upper - delta >= 0            (SOFT)
  rows 4*nx   .. 4*nx+n_jo-1: h_joint_obs (pointwise)           (HARD)
  rows 4*nx+n_jo .. 4*nx+2*n_jo-1 : cbf_joint_obs              (SOFT)

Terminal stage
--------------
  rows 0      .. nx-1       : h_lower  (HARD)
  rows nx     .. 2*nx-1     : h_upper  (HARD)
  rows 2*nx   .. 2*nx+n_jo-1: h_joint_obs pointwise (HARD)

Parameter vector layout (per stage)
-------------------------------------
[ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx)
  | q_min_corridor (nx) | q_max_corridor (nx) | delta (1) ]
"""

import numpy as np
import casadi as ca
import time
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver


class KoopmanActiveMPCManipulatorUncertainCBFLinearizedWithObstacles:
    """
    Active learning Koopman MPC with:
      1. Linearised Cartesian corridor CBF  (L_h = 1, exact for linear barriers)
      2. Joint space circular obstacle CBF  (L_h = 2*(dist + delta), local)
      3. Conformal disturbance tightening   (scalar delta, same for both)
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 robot, num_joints,
                 corridors=None,
                 joint_obstacles=None,
                 alpha_cbf=0.1,
                 delta_q_max=0.5,
                 gramian_window_size=None,
                 epsilon=1e-4,
                 gradient_smoothing=0.9):
        """
        Parameters
        ----------
        joint_obstacles : list of dicts, optional
            Each dict must have:
              'center'        : np.ndarray (num_joints,) -- forbidden joint config
              'radius'        : float  -- exclusion radius in joint space (rad)
              'safety_margin' : float  -- extra margin (default 0.0)
            Example -- singularity avoidance:
              {'center': np.array([0,0,0,-0.1,0,0.1]),
               'radius': 0.10, 'safety_margin': 0.03}
        """
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)

        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q, dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R, dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.robot       = robot
        self.num_joints  = num_joints
        self.corridors   = corridors  if corridors        is not None else []
        self.joint_obs   = joint_obstacles if joint_obstacles is not None else []
        self.n_joint_obs = len(self.joint_obs)
        self.delta_q_max = delta_q_max
        self.alpha_cbf   = float(alpha_cbf)

        self.solve_times    = []
        self.solve_statuses = []
        self.prev_gradients = None
        self.linearized_bounds_cache = {}

        print(f"Initialized KoopmanActiveMPCManipulatorCBFLinearized")
        print(f"  Joints          : {self.num_joints}")
        print(f"  Corridors       : {len(self.corridors)}")
        print(f"  Joint obstacles : {self.n_joint_obs}")
        print(f"  alpha_cbf       : {self.alpha_cbf}")
        print(f"  Corridor L_h    : 1  (exact, linear barrier)")
        print(f"  Joint obs L_h   : 2*(dist + delta)  (local)")
        print(f"  Stage rows      : 4*nx + 2*n_jo = "
              f"{4*num_states + 2*self.n_joint_obs}")
        print(f"  Terminal rows   : 2*nx + n_jo = "
              f"{2*num_states + self.n_joint_obs}")
        print(f"  Param tail      : q_min(nx) | q_max(nx) | delta(1)")

    # =========================================================================
    # Parameter offset helper
    # =========================================================================

    def _delta_offset(self):
        """Index of delta in the parameter vector."""
        return self.nz * (self.nz + self.nu) + self.nv + self.nx + 2 * self.nx

    # =========================================================================
    # Model
    # =========================================================================

    def get_Koopman_model(self):
        """
        Build Acados model with:
          - Corridor CBF (linear barriers, L_h=1, tightened by delta)
          - Joint space obstacle CBF (circular, local L_h, tightened by delta)

        con_h_expr (stage):
          [h_lower(nx) | h_upper(nx) | cbf_lower(nx) | cbf_upper(nx)
           | h_joint_pw(n_jo) | cbf_joint(n_jo)]

        con_h_expr_e (terminal):
          [h_lower(nx) | h_upper(nx) | h_joint_pw(n_jo)]
        """
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model = nz * (nz + nu)
        nv       = nz + nu

        del_K          = ca.MX.sym('del_K',          np_model)
        info_grad      = ca.MX.sym('info_grad',       nv)
        x_ref_k        = ca.MX.sym('x_ref_k',         nx)
        q_min_corridor = ca.MX.sym('q_min_corridor',  nx)
        q_max_corridor = ca.MX.sym('q_max_corridor',  nx)
        delta_sym      = ca.MX.sym('delta',            1)

        p = ca.vertcat(del_K, info_grad, x_ref_k,
                       q_min_corridor, q_max_corridor, delta_sym)

        # Dynamics
        delA_mat = ca.reshape(del_K[:nz*nz],         nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model], nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        # Physical states
        x_curr = self.C @ z
        x_next = self.C @ z_next

        alpha = self.alpha_cbf

        # ------------------------------------------------------------------
        # 1. Corridor CBF (linear barriers -- L_h = 1 exactly)
        # ------------------------------------------------------------------
        h_lower   = x_curr - q_min_corridor          # (nx,)
        h_upper   = q_max_corridor - x_curr          # (nx,)

        # Tightened CBF evolution: subtract delta directly (L_h=1)
        cbf_lower = (x_next - q_min_corridor) \
                    - (1.0 - alpha) * h_lower \
                    - delta_sym

        cbf_upper = (q_max_corridor - x_next) \
                    - (1.0 - alpha) * h_upper \
                    - delta_sym

        # ------------------------------------------------------------------
        # 2. Joint space obstacle CBF (circular -- local L_h)
        # ------------------------------------------------------------------
        # Use only joint position part of physical state
        # x_curr[:num_joints] = joint positions
        q_curr = x_curr[:self.num_joints]
        q_next = x_next[:self.num_joints]

        joint_h_pw_list  = []   # pointwise: h >= 0
        joint_cbf_list   = []   # CBF evolution

        for obs in self.joint_obs:
            c_j    = ca.MX(np.array(obs['center'][:self.num_joints],
                                    dtype=float))
            d_safe = float(obs['radius']
                           + obs.get('safety_margin', 0.0))

            # Pointwise barrier in joint space
            diff_curr  = q_curr - c_j
            diff_next  = q_next - c_j
            h_jo_curr  = ca.dot(diff_curr, diff_curr) - d_safe**2
            h_jo_next  = ca.dot(diff_next, diff_next) - d_safe**2

            # Local L_h: 2*(dist_next + delta)
            dist_next = ca.sqrt(ca.dot(diff_next, diff_next)
                                + 1e-6)          # epsilon for sqrt stability
            L_h_loc   = 2.0 * (dist_next + delta_sym)

            # Tightened CBF evolution
            cbf_jo = h_jo_next \
                     - (1.0 - alpha) * h_jo_curr \
                     - L_h_loc * delta_sym

            joint_h_pw_list.append(h_jo_curr)
            joint_cbf_list.append(cbf_jo)

        # ------------------------------------------------------------------
        # Assemble constraint expressions
        # ------------------------------------------------------------------
        # Stage: corridor (4*nx) + joint pointwise (n_jo) + joint CBF (n_jo)
        stage_exprs = [h_lower, h_upper, cbf_lower, cbf_upper]
        if self.n_joint_obs > 0:
            stage_exprs += joint_h_pw_list
            stage_exprs += joint_cbf_list

        # Terminal: corridor pointwise (2*nx) + joint pointwise (n_jo)
        term_exprs = [h_lower, h_upper]
        if self.n_joint_obs > 0:
            term_exprs += joint_h_pw_list

        con_h_expr   = ca.vertcat(*stage_exprs)
        con_h_expr_e = ca.vertcat(*term_exprs)

        model = AcadosModel()
        model.name          = "koopman_manip_cbf_joint"
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None
        model.con_h_expr    = con_h_expr
        model.con_h_expr_e  = con_h_expr_e

        return model

    # =========================================================================
    # Setup
    # =========================================================================

    def setup_mpc(self):
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) \
                      + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        # Global state box (stages 0..N-1 and terminal)
        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C    = Lx
        ocp.constraints.D    = np.zeros((2*nx, nu))
        ocp.constraints.lg   = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug   = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # ------------------------------------------------------------------
        # Constraint dimensions
        # Stage:
        #   corridor: 4*nx  [pw_lower | pw_upper | cbf_lower | cbf_upper]
        #   joint:    2*n_jo [h_pw | cbf]
        # Terminal:
        #   corridor: 2*nx  [pw_lower | pw_upper]
        #   joint:    n_jo  [h_pw]
        # ------------------------------------------------------------------
        n_jo           = self.n_joint_obs
        n_stage        = 4 * nx + 2 * n_jo
        n_terminal     = 2 * nx + n_jo

        ocp.constraints.lh   = np.zeros(n_stage)
        ocp.constraints.uh   = np.full(n_stage, 1e8)
        ocp.constraints.lh_e = np.zeros(n_terminal)
        ocp.constraints.uh_e = np.full(n_terminal, 1e8)

        # ------------------------------------------------------------------
        # Soft constraint indices
        #
        # HARD (never violated):
        #   corridor pointwise rows 0..2*nx-1
        #   joint obstacle pointwise rows 4*nx..4*nx+n_jo-1
        #
        # SOFT (penalised):
        #   corridor CBF rows 2*nx..4*nx-1
        #   joint obstacle CBF rows 4*nx+n_jo..4*nx+2*n_jo-1
        #
        # Terminal HARD:
        #   corridor pointwise 0..2*nx-1
        #   joint pointwise    2*nx..2*nx+n_jo-1
        # ------------------------------------------------------------------
        corridor_cbf_rows = np.arange(2*nx, 4*nx, dtype=int)
        joint_cbf_rows    = np.arange(4*nx + n_jo,
                                       4*nx + 2*n_jo, dtype=int) \
                             if n_jo > 0 else np.array([], dtype=int)

        soft_stage = np.concatenate([corridor_cbf_rows, joint_cbf_rows])
        ocp.constraints.idxsh = soft_stage

        # Terminal: no soft rows (all pointwise, all hard)
        # idxsh_e not set -- empty by default

        W_cbf  = 1e3    # corridor CBF penalty
        W_jcbf = 1e3    # joint obstacle CBF penalty

        weights = np.array([
            W_jcbf if r in joint_cbf_rows else W_cbf
            for r in soft_stage
        ], dtype=float)

        if len(weights) > 0:
            ocp.cost.Zl = weights
            ocp.cost.Zu = weights
            ocp.cost.zl = weights
            ocp.cost.zu = weights

        print(f"✓ Constraints:")
        print(f"  Stage    : {n_stage} rows  "
              f"(corridor pw HARD, corridor CBF SOFT, "
              f"joint pw HARD, joint CBF SOFT)")
        print(f"  Terminal : {n_terminal} rows  "
              f"(corridor pw HARD, joint pw HARD)")
        print(f"  Soft     : {len(soft_stage)} rows  "
              f"({len(corridor_cbf_rows)} corridor CBF + "
              f"{len(joint_cbf_rows)} joint CBF)")

        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP_RTI'
        ocp.solver_options.nlp_solver_max_iter = 1
        ocp.solver_options.qp_solver_iter_max  = 50
        ocp.solver_options.nlp_solver_tol_stat = 1e-2
        ocp.solver_options.nlp_solver_tol_eq   = 1e-2
        ocp.solver_options.nlp_solver_tol_ineq = 1e-2
        ocp.solver_options.nlp_solver_tol_comp = 1e-2
        ocp.solver_options.qp_tol              = 1e-2
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0

        np_model_val = nz * (nz + nu)
        ocp.parameter_values = np.concatenate([
            np.zeros(np_model_val),   # del_K
            np.zeros(nv),             # info_grad
            np.zeros(nx),             # x_ref_k
            self.x_min.copy(),        # q_min_corridor
            self.x_max.copy(),        # q_max_corridor
            np.zeros(1),              # delta
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("=" * 80)
        return AcadosOcpSolver(ocp), ocp

    # =========================================================================
    # Runtime parameter updates
    # =========================================================================

    def update_disturbance_params(self, solver, delta):
        """Push delta into every solver stage."""
        offset    = self._delta_offset()
        delta_val = float(delta)
        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(offset + 1)
            p[offset] = delta_val
            solver.set(k, "p", p)

    def update_solver_params_with_corridors(self, solver, info_grad_list,
                                            del_A, del_B, x_ref_list,
                                            current_traj_idx,
                                            trajectory_velocity=1.0):
        """
        Push per-stage corridor bounds and model adaptation.
        Preserves delta slice written by update_disturbance_params.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if not isinstance(x_ref_list, list):
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy()
                          for _ in range(self.N_horizon + 1)]

        if len(x_ref_list) != self.N_horizon + 1:
            raise ValueError(
                f"x_ref_list must have length {self.N_horizon+1}, "
                f"got {len(x_ref_list)}")

        offset_delta = self._delta_offset()

        for k in range(self.N_horizon):
            bounds = self._get_cartesian_corridor_for_stage(
                current_traj_idx, k, trajectory_velocity)
            q_min_k, q_max_k = self._cartesian_to_joint_bounds_linear(
                *bounds, x_ref_list[k])

            if np.any(q_min_k >= q_max_k):
                q_min_k = self.x_min
                q_max_k = self.x_max

            try:
                p_prev    = solver.get(k, "p")
                delta_val = p_prev[offset_delta : offset_delta + 1]
            except Exception:
                delta_val = np.zeros(1)

            solver.set(k, "p", np.concatenate([
                model_params, info_grad_list[k], x_ref_list[k],
                q_min_k, q_max_k, delta_val
            ]))

        # Terminal stage
        bounds_N = self._get_cartesian_corridor_for_stage(
            current_traj_idx, self.N_horizon, trajectory_velocity)
        q_min_N, q_max_N = self._cartesian_to_joint_bounds_linear(
            *bounds_N, x_ref_list[self.N_horizon])

        try:
            p_prev    = solver.get(self.N_horizon, "p")
            delta_val = p_prev[offset_delta : offset_delta + 1]
        except Exception:
            delta_val = np.zeros(1)

        solver.set(self.N_horizon, "p", np.concatenate([
            model_params, np.zeros(self.nv),
            x_ref_list[self.N_horizon],
            q_min_N, q_max_N, delta_val
        ]))

    # =========================================================================
    # Corridor linearisation (unchanged from previous version)
    # =========================================================================

    def _cartesian_to_joint_bounds_linear(self, x_min_cart, x_max_cart,
                                          y_min_cart, y_max_cart,
                                          z_min_cart, z_max_cart,
                                          q_nominal):
        T_ref = self.robot.fkine(q_nominal[:self.num_joints])
        p_ref = np.array(T_ref)[:3, 3]
        J     = self.robot.jacob0(q_nominal[:self.num_joints],
                                  half='trans')

        p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
        p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref

        dq_min = np.full(self.num_joints, -self.delta_q_max)
        dq_max = np.full(self.num_joints,  self.delta_q_max)

        for j in range(self.num_joints):
            J_col = J[:, j]
            for dim in range(3):
                if abs(J_col[dim]) > 1e-6:
                    max_pos = p_max[dim] / J_col[dim]
                    min_neg = p_min[dim] / J_col[dim]
                    if J_col[dim] > 0:
                        dq_max[j] = min(dq_max[j], max_pos)
                        dq_min[j] = max(dq_min[j], min_neg)
                    else:
                        dq_max[j] = min(dq_max[j], min_neg)
                        dq_min[j] = max(dq_min[j], max_pos)

        q_min = self.x_min.copy()
        q_max = self.x_max.copy()
        q_min[:self.num_joints] = q_nominal[:self.num_joints] + dq_min
        q_max[:self.num_joints] = q_nominal[:self.num_joints] + dq_max
        q_min = np.maximum(q_min, self.x_min)
        q_max = np.minimum(q_max, self.x_max)

        return q_min, q_max

    def _get_cartesian_corridor_for_stage(self, trajectory_idx,
                                           mpc_stage,
                                           trajectory_velocity=1.0):
        if not self.corridors:
            return -10.0, 10.0, -10.0, 10.0, -10.0, 10.0

        future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)
        active = [c for c in self.corridors
                  if c['start_idx'] <= future_idx < c['end_idx']]
        if not active:
            active = [self.corridors[-1]]

        return (min(c['x_min'] for c in active),
                max(c['x_max'] for c in active),
                min(c['y_min'] for c in active),
                max(c['y_max'] for c in active),
                min(c['z_min'] for c in active),
                max(c['z_max'] for c in active))

    # =========================================================================
    # Safety monitoring
    # =========================================================================

    def check_safety(self, q_current):
        """
        Check joint space obstacle clearance at current configuration.

        Returns
        -------
        is_safe     : bool
        min_margin  : float -- minimum signed clearance (negative = violation)
        violations  : list of (obs_idx, margin) for each violated obstacle
        """
        if self.n_joint_obs == 0:
            return True, float('inf'), []

        q = np.asarray(q_current[:self.num_joints], dtype=float)
        min_margin = float('inf')
        violations = []

        for k, obs in enumerate(self.joint_obs):
            c      = np.array(obs['center'][:self.num_joints])
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            dist   = np.linalg.norm(q - c)
            margin = dist - d_safe
            min_margin = min(min_margin, margin)
            if margin < 0:
                violations.append((k, margin))

        return (min_margin >= 0), min_margin, violations

    # =========================================================================
    # Active learning
    # =========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs,
                                   Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(
                Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(
                self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(
                        G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if (self.prev_gradients is not None
                    and k < len(self.prev_gradients)):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # =========================================================================
    # Solver
    # =========================================================================

    def solve_with_fallback(self, solver, z_current, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            if verbose:
                print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return solver.get(0, "u"), status
        elif status == 2:
            if verbose:
                print(f"⚠ Max iterations")
            return solver.get(0, "u"), status
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure -- CBF may be infeasible")
            try:    return solver.get(0, "u"), status
            except: return None, status
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:    return solver.get(0, "u"), status
            except: return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x')
                      for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u')
                      for i in range(self.N_horizon)])
        return Z, U

    # =========================================================================
    # Diagnostics
    # =========================================================================

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet")
            return
        print("\n" + "="*80)
        print("MANIPULATOR ACTIVE LEARNING MPC + CORRIDOR + JOINT OBSTACLE CBF")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves         : {len(self.solve_statuses)}")
        print(f"  Successful (status 0): "
              f"{sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters  (status 2): "
              f"{sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failure (status 4): "
              f"{sum(s == 4 for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average : {np.mean(self.solve_times):.4f}s")
        print(f"  Max     : {np.max(self.solve_times):.4f}s")
        print(f"  Min     : {np.min(self.solve_times):.4f}s")
        print("="*80 + "\n")



class KoopmanActiveMPCManipulatorUncertainCBFLinearizedWithObstaclesNew:
    """
    Active learning Koopman MPC with:
      1. Linearised Cartesian corridor CBF  (L_h = 1, exact for linear barriers)
      2. Joint space circular obstacle CBF  (L_h = 2*(dist + delta), local)
      3. Conformal disturbance tightening   (scalar delta, same for both)
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 robot, num_joints,
                 corridors=None,
                 joint_obstacles=None,
                 alpha_cbf=0.1,
                 delta_q_max=0.5,
                 gramian_window_size=None,
                 epsilon=1e-4,
                 gradient_smoothing=0.9):
        """
        Parameters
        ----------
        joint_obstacles : list of dicts, optional
            Each dict must have:
              'center'        : np.ndarray (num_joints,) -- forbidden joint config
              'radius'        : float  -- exclusion radius in joint space (rad)
              'safety_margin' : float  -- extra margin (default 0.0)
            Example -- singularity avoidance:
              {'center': np.array([0,0,0,-0.1,0,0.1]),
               'radius': 0.10, 'safety_margin': 0.03}
        """
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)

        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q, dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R, dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.robot       = robot
        self.num_joints  = num_joints
        self.corridors   = corridors  if corridors        is not None else []
        self.joint_obs   = joint_obstacles if joint_obstacles is not None else []
        self.n_joint_obs = len(self.joint_obs)
        self.delta_q_max = delta_q_max
        self.alpha_cbf   = float(alpha_cbf)

        self.solve_times    = []
        self.solve_statuses = []
        self.prev_gradients = None
        self.linearized_bounds_cache = {}

        print(f"Initialized KoopmanActiveMPCManipulatorCBFLinearized")
        print(f"  Joints          : {self.num_joints}")
        print(f"  Corridors       : {len(self.corridors)}")
        print(f"  Joint obstacles : {self.n_joint_obs}")
        print(f"  alpha_cbf       : {self.alpha_cbf}")
        print(f"  Corridor L_h    : 1  (exact, linear barrier)")
        print(f"  Joint obs L_h   : 2*(dist + delta)  (local)")
        print(f"  Stage rows      : 4*nx + 2*n_jo = "
              f"{4*num_states + 2*self.n_joint_obs}")
        print(f"  Terminal rows   : 2*nx + n_jo = "
              f"{2*num_states + self.n_joint_obs}")
        print(f"  Param tail      : q_min(nx) | q_max(nx) | delta(1)")

    # =========================================================================
    # Parameter offset helper
    # =========================================================================

    def _delta_offset(self):
        """Index of delta in the parameter vector."""
        return self.nz * (self.nz + self.nu) + self.nv + self.nx + 2 * self.nx

    
    def get_Koopman_model(self):
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx
    
        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
    
        np_model = nz * (nz + nu)
        nv       = nz + nu
    
        del_K          = ca.MX.sym('del_K',          np_model)
        info_grad      = ca.MX.sym('info_grad',       nv)
        x_ref_k        = ca.MX.sym('x_ref_k',         nx)
        q_min_corridor = ca.MX.sym('q_min_corridor',  nx)
        q_max_corridor = ca.MX.sym('q_max_corridor',  nx)
        delta_sym      = ca.MX.sym('delta',            1)
    
        p = ca.vertcat(del_K, info_grad, x_ref_k,
                    q_min_corridor, q_max_corridor, delta_sym)
    
        delA_mat = ca.reshape(del_K[:nz*nz],         nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model], nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
    
        x_curr = self.C @ z
        x_next = self.C @ z_next
        alpha  = self.alpha_cbf
    
        # Corridor CBF (linear, L_h = 1)
        h_lower   = x_curr - q_min_corridor
        h_upper   = q_max_corridor - x_curr
        cbf_lower = (x_next - q_min_corridor) - (1.0 - alpha) * h_lower - delta_sym
        cbf_upper = (q_max_corridor - x_next) - (1.0 - alpha) * h_upper - delta_sym
    
        # Joint-space obstacle CBF (circular, local L_h)
        q_curr = x_curr[:self.num_joints]
        q_next = x_next[:self.num_joints]
        joint_h_pw_list, joint_cbf_list = [], []
        for obs in self.joint_obs:
            c_j    = ca.MX(np.array(obs['center'][:self.num_joints], dtype=float))
            d_safe = float(obs['radius'] + obs.get('safety_margin', 0.0))
            diff_curr = q_curr - c_j
            diff_next = q_next - c_j
            h_jo_curr = ca.dot(diff_curr, diff_curr) - d_safe**2
            h_jo_next = ca.dot(diff_next, diff_next) - d_safe**2
            dist_next = ca.sqrt(ca.dot(diff_next, diff_next) + 1e-6)
            L_h_loc   = 2.0 * (dist_next + delta_sym)
            cbf_jo    = h_jo_next - (1.0 - alpha) * h_jo_curr - L_h_loc * delta_sym
            joint_h_pw_list.append(h_jo_curr)
            joint_cbf_list.append(cbf_jo)
    
        # Stage 1..N-1: [pw_lower | pw_upper | cbf_lower | cbf_upper | joint_pw | joint_cbf]
        stage_exprs = [h_lower, h_upper, cbf_lower, cbf_upper]
        if self.n_joint_obs > 0:
            stage_exprs += joint_h_pw_list + joint_cbf_list
    
        # Terminal: pointwise only
        term_exprs = [h_lower, h_upper]
        if self.n_joint_obs > 0:
            term_exprs += joint_h_pw_list
    
        # NEW -- stage 0: CBF rows only  [cbf_lower | cbf_upper | joint_cbf]
        init_exprs = [cbf_lower, cbf_upper]
        if self.n_joint_obs > 0:
            init_exprs += joint_cbf_list
    
        model = AcadosModel()
        model.name          = "koopman_manip_cbf_joint"
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None
        model.con_h_expr_0  = ca.vertcat(*init_exprs)     # NEW
        model.con_h_expr    = ca.vertcat(*stage_exprs)
        model.con_h_expr_e  = ca.vertcat(*term_exprs)
        return model
    
    
    # =========================================================================
    # 2. Setup
    # =========================================================================
    
    def setup_mpc(self):
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model
    
        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx
    
        ocp.solver_options.N_horizon = self.N_horizon       # replaces ocp.dims.N
    
        ocp.cost.cost_type_0 = 'EXTERNAL'
        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
    
        z, u, p = model.x, model.u, model.p
        np_model = nz * (nz + nu)
        nv       = nz + nu
        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]
    
        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
    
        ocp.model.cost_expr_ext_cost_0 = stage_cost
        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost
    
        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)
    
        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C    = Lx
        ocp.constraints.D    = np.zeros((2*nx, nu))
        ocp.constraints.lg   = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug   = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])
    
        n_jo       = self.n_joint_obs
        n_stage    = 4 * nx + 2 * n_jo
        n_terminal = 2 * nx + n_jo
        n_initial  = 2 * nx + n_jo                          # NEW
    
        ocp.constraints.lh   = np.zeros(n_stage)
        ocp.constraints.uh   = np.full(n_stage, 1e8)
        ocp.constraints.lh_e = np.zeros(n_terminal)
        ocp.constraints.uh_e = np.full(n_terminal, 1e8)
        ocp.constraints.lh_0 = np.zeros(n_initial)          # NEW
        ocp.constraints.uh_0 = np.full(n_initial, 1e8)      # NEW
    
        W_cbf  = 1e3
        W_jcbf = 1e3
    
        corridor_cbf_rows = np.arange(2*nx, 4*nx, dtype=int)
        joint_cbf_rows    = (np.arange(4*nx + n_jo, 4*nx + 2*n_jo, dtype=int)
                            if n_jo > 0 else np.array([], dtype=int))
        soft_stage = np.concatenate([corridor_cbf_rows, joint_cbf_rows])
        ocp.constraints.idxsh = soft_stage
        weights = np.array([W_jcbf if r in joint_cbf_rows else W_cbf for r in soft_stage], dtype=float)
        if len(weights) > 0:
            ocp.cost.Zl = weights; ocp.cost.Zu = weights
            ocp.cost.zl = weights; ocp.cost.zu = weights
    
        # NEW -- stage 0: every row is a CBF row, soft like the others
        ocp.constraints.idxsh_0 = np.arange(n_initial, dtype=int)
        w0 = np.concatenate([np.full(2*nx, W_cbf), np.full(n_jo, W_jcbf)])
        ocp.cost.Zl_0 = w0; ocp.cost.Zu_0 = w0
        ocp.cost.zl_0 = w0; ocp.cost.zu_0 = w0
    
        print(f"✓ Constraints:")
        print(f"  Stage 0  : {n_initial} rows  (corridor CBF + joint CBF, SOFT)")
        print(f"  Stage    : {n_stage} rows  (pw HARD, CBF SOFT)")
        print(f"  Terminal : {n_terminal} rows  (pw HARD)")
    
        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP_RTI'
        ocp.solver_options.nlp_solver_max_iter = 1
        ocp.solver_options.qp_solver_iter_max  = 50
        ocp.solver_options.nlp_solver_tol_stat = 1e-2
        ocp.solver_options.nlp_solver_tol_eq   = 1e-2
        ocp.solver_options.nlp_solver_tol_ineq = 1e-2
        ocp.solver_options.nlp_solver_tol_comp = 1e-2
        ocp.solver_options.qp_tol              = 1e-2
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0
    
        ocp.parameter_values = np.concatenate([
            np.zeros(np_model), np.zeros(nv), np.zeros(nx),
            self.x_min.copy(), self.x_max.copy(), np.zeros(1),
        ])
    
        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("=" * 80)
        return AcadosOcpSolver(ocp), ocp
    
    
    # =========================================================================
    # 3. Disturbance parameter update (scalar or per stage)
    # =========================================================================
    
    def update_disturbance_params(self, solver, delta):
        offset = self._delta_offset()
        N = self.N_horizon
        d = np.atleast_1d(np.asarray(delta, dtype=float))
        if d.size == 1:
            d = np.full(N + 1, d.item())
        elif d.size == N:
            d = np.append(d, d[-1])
        else:
            raise ValueError(f"delta must be scalar or length {N}, got {d.size}")
        for k in range(N + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(offset + 1)
            p[offset] = d[k]
            solver.set(k, "p", p)
 

    def update_solver_params_with_corridors(self, solver, info_grad_list,
                                            del_A, del_B, x_ref_list,
                                            current_traj_idx,
                                            trajectory_velocity=1.0):
        """
        Push per-stage corridor bounds and model adaptation.
        Preserves delta slice written by update_disturbance_params.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if not isinstance(x_ref_list, list):
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy()
                          for _ in range(self.N_horizon + 1)]

        if len(x_ref_list) != self.N_horizon + 1:
            raise ValueError(
                f"x_ref_list must have length {self.N_horizon+1}, "
                f"got {len(x_ref_list)}")

        offset_delta = self._delta_offset()

        for k in range(self.N_horizon):
            bounds = self._get_cartesian_corridor_for_stage(
                current_traj_idx, k, trajectory_velocity)
            q_min_k, q_max_k = self._cartesian_to_joint_bounds_linear(
                *bounds, x_ref_list[k])

            if np.any(q_min_k >= q_max_k):
                q_min_k = self.x_min
                q_max_k = self.x_max

            try:
                p_prev    = solver.get(k, "p")
                delta_val = p_prev[offset_delta : offset_delta + 1]
            except Exception:
                delta_val = np.zeros(1)

            solver.set(k, "p", np.concatenate([
                model_params, info_grad_list[k], x_ref_list[k],
                q_min_k, q_max_k, delta_val
            ]))

        # Terminal stage
        bounds_N = self._get_cartesian_corridor_for_stage(
            current_traj_idx, self.N_horizon, trajectory_velocity)
        q_min_N, q_max_N = self._cartesian_to_joint_bounds_linear(
            *bounds_N, x_ref_list[self.N_horizon])

        try:
            p_prev    = solver.get(self.N_horizon, "p")
            delta_val = p_prev[offset_delta : offset_delta + 1]
        except Exception:
            delta_val = np.zeros(1)

        solver.set(self.N_horizon, "p", np.concatenate([
            model_params, np.zeros(self.nv),
            x_ref_list[self.N_horizon],
            q_min_N, q_max_N, delta_val
        ]))

    # =========================================================================
    # Corridor linearisation (unchanged from previous version)
    # =========================================================================

    def _cartesian_to_joint_bounds_linear(self, x_min_cart, x_max_cart,
                                          y_min_cart, y_max_cart,
                                          z_min_cart, z_max_cart,
                                          q_nominal):
        T_ref = self.robot.fkine(q_nominal[:self.num_joints])
        p_ref = np.array(T_ref)[:3, 3]
        J     = self.robot.jacob0(q_nominal[:self.num_joints],
                                  half='trans')

        p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
        p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref

        dq_min = np.full(self.num_joints, -self.delta_q_max)
        dq_max = np.full(self.num_joints,  self.delta_q_max)

        for j in range(self.num_joints):
            J_col = J[:, j]
            for dim in range(3):
                if abs(J_col[dim]) > 1e-6:
                    max_pos = p_max[dim] / J_col[dim]
                    min_neg = p_min[dim] / J_col[dim]
                    if J_col[dim] > 0:
                        dq_max[j] = min(dq_max[j], max_pos)
                        dq_min[j] = max(dq_min[j], min_neg)
                    else:
                        dq_max[j] = min(dq_max[j], min_neg)
                        dq_min[j] = max(dq_min[j], max_pos)

        q_min = self.x_min.copy()
        q_max = self.x_max.copy()
        q_min[:self.num_joints] = q_nominal[:self.num_joints] + dq_min
        q_max[:self.num_joints] = q_nominal[:self.num_joints] + dq_max
        q_min = np.maximum(q_min, self.x_min)
        q_max = np.minimum(q_max, self.x_max)

        return q_min, q_max

    def _get_cartesian_corridor_for_stage(self, trajectory_idx,
                                           mpc_stage,
                                           trajectory_velocity=1.0):
        if not self.corridors:
            return -10.0, 10.0, -10.0, 10.0, -10.0, 10.0

        future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)
        active = [c for c in self.corridors
                  if c['start_idx'] <= future_idx < c['end_idx']]
        if not active:
            active = [self.corridors[-1]]

        return (min(c['x_min'] for c in active),
                max(c['x_max'] for c in active),
                min(c['y_min'] for c in active),
                max(c['y_max'] for c in active),
                min(c['z_min'] for c in active),
                max(c['z_max'] for c in active))

    # =========================================================================
    # Safety monitoring
    # =========================================================================

    def check_safety(self, q_current):
        """
        Check joint space obstacle clearance at current configuration.

        Returns
        -------
        is_safe     : bool
        min_margin  : float -- minimum signed clearance (negative = violation)
        violations  : list of (obs_idx, margin) for each violated obstacle
        """
        if self.n_joint_obs == 0:
            return True, float('inf'), []

        q = np.asarray(q_current[:self.num_joints], dtype=float)
        min_margin = float('inf')
        violations = []

        for k, obs in enumerate(self.joint_obs):
            c      = np.array(obs['center'][:self.num_joints])
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            dist   = np.linalg.norm(q - c)
            margin = dist - d_safe
            min_margin = min(min_margin, margin)
            if margin < 0:
                violations.append((k, margin))

        return (min_margin >= 0), min_margin, violations

    # =========================================================================
    # Active learning
    # =========================================================================

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs,
                                   Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(
                Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(
                self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(
                        G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if (self.prev_gradients is not None
                    and k < len(self.prev_gradients)):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # =========================================================================
    # Solver
    # =========================================================================

    def solve_with_fallback(self, solver, z_current, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            if verbose:
                print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return solver.get(0, "u"), status
        elif status == 2:
            if verbose:
                print(f"⚠ Max iterations")
            return solver.get(0, "u"), status
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure -- CBF may be infeasible")
            try:    return solver.get(0, "u"), status
            except: return None, status
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:    return solver.get(0, "u"), status
            except: return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x')
                      for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u')
                      for i in range(self.N_horizon)])
        return Z, U

    # =========================================================================
    # Diagnostics
    # =========================================================================

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet")
            return
        print("\n" + "="*80)
        print("MANIPULATOR ACTIVE LEARNING MPC + CORRIDOR + JOINT OBSTACLE CBF")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves         : {len(self.solve_statuses)}")
        print(f"  Successful (status 0): "
              f"{sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters  (status 2): "
              f"{sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failure (status 4): "
              f"{sum(s == 4 for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average : {np.mean(self.solve_times):.4f}s")
        print(f"  Max     : {np.max(self.solve_times):.4f}s")
        print(f"  Min     : {np.min(self.solve_times):.4f}s")
        print("="*80 + "\n")


# =============================================================================
# Helper: check feasibility before running
# =============================================================================

def check_joint_obstacle_feasibility(r_ref, joint_obstacles,
                                      corridor_half_width=0.08):
    """
    Pre-run check -- warns if any joint obstacle blocks the reference.

    Parameters
    ----------
    r_ref              : (num_joints, T) array -- joint reference trajectory
    joint_obstacles    : list of obstacle dicts
    corridor_half_width: float -- Cartesian corridor half-width for context
    """
    print("\n" + "="*60)
    print("Joint obstacle feasibility check")
    print("="*60)

    all_feasible = True

    for k_obs, obs in enumerate(joint_obstacles):
        c      = np.array(obs['center'])
        d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
        nj     = min(len(c), r_ref.shape[0])

        dists  = [np.linalg.norm(r_ref[:nj, t] - c[:nj])
                  for t in range(r_ref.shape[1])]
        k_min  = int(np.argmin(dists))
        d_min  = dists[k_min]

        status = "INSIDE exclusion zone" if d_min < d_safe else "outside"
        flag   = "⚠" if d_min < d_safe else "✓"

        print(f"{flag} Obstacle {k_obs}: closest approach at k={k_min} "
              f"dist={d_min:.4f}rad  d_safe={d_safe:.4f}rad  "
              f"[{status}]")

        if d_min < d_safe:
            all_feasible = False
            margin_needed = d_safe - d_min
            print(f"    → Arm must detour by {margin_needed:.4f}rad "
                  f"in joint space.")
            print(f"    → Ensure corridor is wide enough "
                  f"(current: {corridor_half_width}m)")

    if all_feasible:
        print("✓ All obstacles outside reference -- detour needed "
              "only if reference passes close")
    else:
        print("\n⚠ Some obstacles overlap reference trajectory.")
        print("  The MPC will reroute but requires feasible corridor.")

    print("="*60 + "\n")
    return all_feasible



class KoopmanActiveMPCWithDynamicUncertianCBF:
    """
    Active learning MPC with true discrete-time CBF + vector disturbance tightening.

    Parameter vector layout (per stage)
    ------------------------------------
    [ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx)
      | dyn_obs_y0, dyn_obs_z0, ... (2*n_dynamic)
      |  r_bar (3) ]

    CBF constraint per obstacle per non-terminal stage:
        POINTWISE : h(x_k) >= 0
        CBF       : h(x_next) - (1-alpha_cbf)*h(x_k) - L_h*r_bar >= 0

    Terminal stage (no u_N):
        POINTWISE : h(x_N) >= 0   (only)
    """

    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max,
                 z_init, Tf, Q, QN, R, N_horizon, beta,
                 obstacles=None,
                 dynamic_obstacles=None,
                 alpha_cbf=0.1,
                 L_h=None,
                 gramian_window_size=None, epsilon=1e-4, gradient_smoothing=0.9,
                 instance_id=None):

        self.A  = np.array(A, dtype=float)
        self.B  = np.array(B, dtype=float)
        self.C  = np.array(C, dtype=float)
        self.nz = A.shape[0]
        self.nu = B.shape[1]
        self.nx = num_states
        self.nv = self.nz + self.nu

        self.u_min = np.array(u_min, dtype=float)
        self.u_max = np.array(u_max, dtype=float)
        self.x_min = np.array(x_min, dtype=float)
        self.x_max = np.array(x_max, dtype=float)

        self.z_init    = np.array(z_init, dtype=float)
        self.Tf        = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q         = np.array(Q,  dtype=float)
        self.QN        = np.array(QN, dtype=float)
        self.R         = np.array(R,  dtype=float)

        self.beta              = float(beta)
        self.epsilon           = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing  = float(gradient_smoothing)

        self.obstacles         = obstacles         if obstacles         is not None else []
        self.dynamic_obstacles = dynamic_obstacles if dynamic_obstacles is not None else []
        self.n_dynamic         = len(self.dynamic_obstacles)
        self.n_static          = len(self.obstacles)
        self.n_obs             = self.n_static + self.n_dynamic

        # CBF parameters
        self.alpha_cbf = float(alpha_cbf)
        # L_h: Lipschitz constant of h w.r.t. x.
        # For h(x) = ||x - c||^2 - d^2, L_h = 2 * max_dist_to_center.
        # If not provided, a conservative fallback is used.
        if L_h is not None:
            self.L_h = float(L_h)
        else:
            # Fallback: compute from obstacle centers and workspace bounds
            self.L_h = self._estimate_L_h()

        if instance_id is not None:
            self.model_name = f"koopman_active_cbf_{instance_id}"
        else:
            self.model_name = "koopman_active_cbf"

        self.solve_times    = []
        self.solve_statuses = []
        self.cbf_violations = []
        self.prev_gradients = None

        print(f"Initialized KoopmanActiveMPCWithDynamicUncertianCBF")
        print(f"  Model name        : {self.model_name}")
        print(f"  Static obstacles  : {self.n_static}")
        print(f"  Dynamic obstacles : {self.n_dynamic}")
        print(f"  alpha_cbf         : {self.alpha_cbf}  (CBF decay rate)")
        print(f"  L_h               : {self.L_h:.4f}   (Lipschitz constant)")
        print(f"  Beta (info weight): {self.beta}")
        print(f"  Parameter layout  : [...| dyn_obs | e_y, e_z, r_bar (3)]")

    def _estimate_L_h(self):
        """
        Conservative global estimate of L_h when not provided.
        For h = ||x - c||^2 - d^2, grad_x h = 2(x - c),
        so L_h = 2 * max_{x in workspace} ||x - c||.

        Uses position-only bounds (first 2 dims of x_min/x_max)
        rather than the full state bounds which include velocity and angle.
        """
        y_min, z_min = self.x_min[0], self.x_min[1]
        y_max, z_max = self.x_max[0], self.x_max[1]
        corners = [(y_min, z_min), (y_min, z_max),
                (y_max, z_min), (y_max, z_max)]

        max_dist = 0.0
        for obs in self.obstacles:
            cy, cz = obs['center'][0], obs['center'][1]
            for (wy, wz) in corners:
                d = np.sqrt((wy - cy)**2 + (wz - cz)**2)
                max_dist = max(max_dist, d)

        if max_dist == 0.0:
            # No obstacles -- fallback to workspace diagonal
            max_dist = np.sqrt((y_max - y_min)**2 + (z_max - z_min)**2)

        return 2.0 * max_dist

    # ------------------------------------------------------------------
    # Model: true discrete-time CBF
    # ------------------------------------------------------------------

    def get_Koopman_model(self):
        """
        Create Acados model with:
          - information cost
          - POINTWISE constraint h(x_k) >= 0  (per obstacle, per stage)
          - TRUE CBF constraint  h(x_next) - (1-alpha)*h(x_k) - L_h*r_bar >= 0
            (per obstacle, per non-terminal stage only)
          - Terminal: only pointwise h(x_N) >= 0

        Parameter vector layout
        -----------------------
        [ del_K (nz*(nz+nu)) | info_grad (nv) | x_ref_k (nx)
          | dyn_obs_y0, dyn_obs_z0, ... (2*n_dynamic)
          |r_bar ]
        """
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)
        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)

        np_model  = nz * (nz + nu)
        nv        = nz + nu

        del_K     = ca.MX.sym('del_K',    np_model)
        info_grad = ca.MX.sym('info_grad', nv)
        x_ref_k   = ca.MX.sym('x_ref_k',  nx)

        delta_sym = ca.MX.sym('delta', 1)

        if self.n_dynamic > 0:
            dyn_obs_p = ca.MX.sym('dyn_obs_p', 2 * self.n_dynamic)
            p = ca.vertcat(del_K, info_grad, x_ref_k, dyn_obs_p, delta_sym)
        else:
            p = ca.vertcat(del_K, info_grad, x_ref_k, delta_sym)


        # Dynamics
        delA_mat = ca.reshape(del_K[:nz*nz],          nz, nz)
        delB_mat = ca.reshape(del_K[nz*nz:np_model],  nz, nu)
        z_next   = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u

        # Physical states -- current and next
        x_curr  = self.C @ z
        x_next  = self.C @ z_next   # nominal next physical state

        y_curr  = x_curr[0];  z_curr_pos = x_curr[1]
        y_next  = x_next[0];  z_next_pos = x_next[1]


        # ----------------------------------------------------------------
        # Build constraint lists
        # con_h_expr   : [h_curr_obs0, cbf_obs0, h_curr_obs1, cbf_obs1, ...]
        #                 length = 2 * n_obs  (per non-terminal stage)
        # con_h_expr_e : [h_curr_obs0, h_curr_obs1, ...]
        #                 length = n_obs  (terminal stage, pointwise only)
        # ----------------------------------------------------------------
        h_stage_list    = []   # 2 entries per obstacle
        h_terminal_list = []   # 1 entry per obstacle

        def _h_curr(obs_y, obs_z, d_safe):
            """Pointwise barrier at current state."""
            return (y_curr - obs_y)**2 + (z_curr_pos - obs_z)**2 - d_safe**2

        def _h_next(obs_y, obs_z, d_safe):
            return (y_next - obs_y)**2 + (z_next_pos - obs_z)**2 - d_safe**2
        
        # Static obstacles
        for obs in self.obstacles:
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            obs_y  = obs['center'][0]
            obs_z  = obs['center'][1]

            h_c = _h_curr(obs_y, obs_z, d_safe)
            h_n = _h_next(obs_y, obs_z, d_safe)

            # Pointwise
            h_stage_list.append(h_c)
            h_terminal_list.append(h_c)

            # CBF evolution: h_next + e_hat - (1-alpha)*h_curr - L_h*r_bar >= 0
            cbf = h_n - (1.0 - self.alpha_cbf) * h_c - self.L_h * delta_sym
            h_stage_list.append(cbf)

        # Dynamic obstacles
        for k_obs, obs in enumerate(self.dynamic_obstacles):
            d_safe  = obs['radius'] + obs.get('safety_margin', 0.0)
            obs_y   = dyn_obs_p[2 * k_obs]
            obs_z   = dyn_obs_p[2 * k_obs + 1]

            h_c = _h_curr(obs_y, obs_z, d_safe)
            h_n = _h_next(obs_y, obs_z, d_safe)

            h_stage_list.append(h_c)
            h_terminal_list.append(h_c)

            cbf = h_n - (1.0 - self.alpha_cbf) * h_c - self.L_h * delta_sym
            h_stage_list.append(cbf)

        # Build CasADi expressions
        if h_stage_list:
            con_h_expr   = ca.vertcat(*h_stage_list)    # 2*n_obs
            con_h_expr_e = ca.vertcat(*h_terminal_list)  # n_obs
        else:
            con_h_expr   = ca.MX.zeros(0, 1)
            con_h_expr_e = ca.MX.zeros(0, 1)

        model = AcadosModel()
        model.name          = self.model_name
        model.x             = z
        model.u             = u
        model.p             = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr   = None
        model.f_impl_expr   = None

        if h_stage_list:
            model.con_h_expr   = con_h_expr
            model.con_h_expr_e = con_h_expr_e

        return model

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_mpc(self):
        """
        Setup MPC with:
          - active learning information cost
          - true discrete-time CBF constraints (2*n_obs per stage)
          - pointwise-only terminal constraints (n_obs)
          - dynamic obstacle soft constraints on both pointwise AND CBF rows
        """
        start_time = time.time()
        ocp   = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        z = model.x
        u = model.u
        p = model.p

        np_model = nz * (nz + nu)
        nv       = nz + nu

        info_grad = p[np_model      : np_model + nv]
        x_ref_k   = p[np_model + nv : np_model + nv + nx]

        x             = self.C @ z
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        info_cost     = -self.beta * ca.dot(info_grad, ca.vertcat(z, u))
        stage_cost    = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)

        ocp.model.cost_expr_ext_cost   = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

        ocp.constraints.x0    = self.z_init
        ocp.constraints.lbu   = self.u_min
        ocp.constraints.ubu   = self.u_max
        ocp.constraints.idxbu = np.arange(nu)

        Lx = np.vstack([self.C, -self.C])
        ocp.constraints.C  = Lx
        ocp.constraints.D  = np.zeros((2*nx, nu))
        ocp.constraints.lg = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug = np.hstack([self.x_max, -self.x_min])
        ocp.constraints.C_e  = Lx
        ocp.constraints.lg_e = np.hstack([self.x_min, -self.x_max])
        ocp.constraints.ug_e = np.hstack([self.x_max, -self.x_min])

        # ----------------------------------------------------------------
        # Constraint bounds
        # Stage:    2 * n_obs  (pointwise + CBF, interleaved: pw0, cbf0, pw1, cbf1, ...)
        # Terminal: n_obs      (pointwise only)
        # ----------------------------------------------------------------
        n_stage    = 2 * self.n_obs   # per non-terminal stage
        n_terminal = self.n_obs       # terminal stage

        if self.n_obs > 0:
            ocp.constraints.lh   = np.zeros(n_stage)
            ocp.constraints.uh   = np.full(n_stage, 1e8)
            ocp.constraints.lh_e = np.zeros(n_terminal)
            ocp.constraints.uh_e = np.full(n_terminal, 1e8)

            # CBF evolution rows (odd indices) are soft for ALL obstacles --
            # in tight corridors the evolution condition can be temporarily
            # infeasible even when the quadrotor is safely passing through.
            # Pointwise rows (even indices) stay hard for static obstacles.
            cbf_rows      = [2*i + 1 for i in range(self.n_obs)]
            dyn_pw_rows   = [2*self.n_static + 2*i for i in range(self.n_dynamic)]
            soft_rows_stage = np.array(sorted(set(cbf_rows + dyn_pw_rows)), dtype=int)

            # Terminal: only dynamic pointwise rows (no CBF rows at terminal)
            soft_rows_terminal = np.arange(self.n_static, n_terminal, dtype=int) \
                                if self.n_dynamic > 0 else np.array([], dtype=int)

            ocp.constraints.idxsh   = soft_rows_stage
            ocp.constraints.idxsh_e = soft_rows_terminal

            # CBF rows get lower penalty -- violation allowed in tight corridors
            # Dynamic pointwise rows get higher penalty -- moving obstacle priority
            W_cbf = 1e3
            W_dyn = 1e5

            weights = np.array([
                W_dyn if r in dyn_pw_rows else W_cbf
                for r in soft_rows_stage
            ], dtype=float)
            weights_e = W_dyn * np.ones(len(soft_rows_terminal))

            ocp.cost.Zl = weights;   ocp.cost.Zu = weights
            ocp.cost.zl = weights;   ocp.cost.zu = weights
            ocp.cost.Zl_e = weights_e; ocp.cost.Zu_e = weights_e
            ocp.cost.zl_e = weights_e; ocp.cost.zu_e = weights_e

            print(f"✓ CBF constraints: {self.n_static} static + {self.n_dynamic} dynamic")
            print(f"  Stage rows    : {n_stage}  (pointwise hard for static, CBF rows soft)")
            print(f"  Terminal rows : {n_terminal}  (pointwise only)")
            print(f"  Soft stage    : {len(soft_rows_stage)}  (all CBF + dynamic pointwise)")
        else:
            print("⚠ No obstacles -- running without CBF")

        ocp.solver_options.tf                  = self.Tf
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method   = 'PROJECT'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'DISCRETE'
        ocp.solver_options.nlp_solver_type     = 'SQP'
        ocp.solver_options.qp_solver_iter_max  = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq   = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol              = 1e-4
        ocp.solver_options.levenberg_marquardt  = 1e-2
        ocp.solver_options.print_level         = 0

        # Parameter init -- zeros for all, including [e_y=0, e_z=0, r_bar=0]
        np_dynobs = 2 * self.n_dynamic
        ocp.parameter_values = np.concatenate([
            np.zeros(nz * (nz + nu)),   # del_K
            np.zeros(nv),               # info_grad
            np.zeros(nx),               # x_ref_k
            np.zeros(np_dynobs),        # dyn_obs positions
            np.zeros(1),                # r_delta
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("="*80)
        return AcadosOcpSolver(ocp), ocp
            # ------------------------------------------------------------------
    # Parameter offset helpers
    # ------------------------------------------------------------------

    def _disturbance_offset(self):
        """Index of the first disturbance param (e_hat[0]) in the parameter vector."""
        return self.nz * (self.nz + self.nu) + self.nv + self.nx + 2 * self.n_dynamic

    def _n_disturbance_params(self):
        """Number of disturbance params: nx (e_hat) + 1 (r_bar)."""
        return 1


    def update_disturbance_params(self, solver, delta):
        offset    = self._disturbance_offset()
        delta_val = float(delta)

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(offset + 1)
            p[offset] = delta_val
            solver.set(k, "p", p)



    def update_dynamic_obstacles(self, solver, positions):
        """
        Push current positions of dynamic obstacles into every solver stage.
        Preserves [e_hat, r_bar] slice at the tail.
        """
        if self.n_dynamic == 0:
            return
        assert len(positions) == self.n_dynamic, \
            f"Expected {self.n_dynamic} positions, got {len(positions)}"

        dyn_offset  = self.nz * (self.nz + self.nu) + self.nv + self.nx
        dyn_vec     = np.array([c for pos in positions for c in pos], dtype=float)
        dist_offset = self._disturbance_offset()
        n_dist      = self._n_disturbance_params()

        for k in range(self.N_horizon + 1):
            try:
                p = solver.get(k, "p")
            except Exception:
                p = np.zeros(dist_offset + n_dist)
            p[dyn_offset : dyn_offset + 2 * self.n_dynamic] = dyn_vec
            solver.set(k, "p", p)

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """
        Update solver parameters with info gradients and model adaptation.
        Preserves both the dynamic-obstacle slice and the [e_hat, r_bar] slice.
        """
        model_params = np.concatenate([del_A.flatten(order='F'),
                                       del_B.flatten(order='F')])

        if isinstance(x_ref_list, list):
            if len(x_ref_list) != self.N_horizon + 1:
                raise ValueError(
                    f"x_ref_list must have length {self.N_horizon + 1}, "
                    f"got {len(x_ref_list)}")
        else:
            x_ref_arr  = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_arr.copy() for _ in range(self.N_horizon + 1)]

        np_model    = self.nz * (self.nz + self.nu)
        nv          = self.nv
        nx          = self.nx
        np_dynobs   = 2 * self.n_dynamic
        dyn_offset  = np_model + nv + nx
        dist_offset = self._disturbance_offset()
        n_dist      = self._n_disturbance_params()

        for k in range(self.N_horizon):
            core = np.concatenate([model_params, info_grad_list[k], x_ref_list[k]])
            try:
                p_prev     = solver.get(k, "p")
                dyn_slice  = p_prev[dyn_offset  : dyn_offset  + np_dynobs]
                dist_slice = p_prev[dist_offset : dist_offset + n_dist]
            except Exception:
                dyn_slice  = np.zeros(np_dynobs)
                dist_slice = np.zeros(n_dist)
            solver.set(k, "p", np.concatenate([core, dyn_slice, dist_slice]))

        # Terminal stage (info_grad = 0)
        core_term = np.concatenate([model_params, np.zeros(nv), x_ref_list[self.N_horizon]])
        try:
            p_prev     = solver.get(self.N_horizon, "p")
            dyn_slice  = p_prev[dyn_offset  : dyn_offset  + np_dynobs]
            dist_slice = p_prev[dist_offset : dist_offset + n_dist]
        except Exception:
            dyn_slice  = np.zeros(np_dynobs)
            dist_slice = np.zeros(n_dist)
        solver.set(self.N_horizon, "p",
                   np.concatenate([core_term, dyn_slice, dist_slice]))

    # ------------------------------------------------------------------
    # Active learning (unchanged)
    # ------------------------------------------------------------------

    def _compute_gramian_sliding_window(self, V_combined, window_size):
        V_w = V_combined if V_combined.shape[1] <= window_size \
              else V_combined[:, -window_size:]
        return V_w @ V_w.T

    def _build_combined_data_matrix(self, Z_obs, U_obs, Z_pred, U_pred, k):
        n_obs = len(U_obs)
        V_obs = np.zeros((self.nv, n_obs))
        for i in range(n_obs):
            V_obs[:, i] = np.concatenate([Z_obs[i], U_obs[i]])
        if k == 0 or Z_pred is None:
            return V_obs
        V_pred = np.zeros((self.nv, k))
        for i in range(k):
            V_pred[:, i] = np.concatenate([Z_pred[i], U_pred[i]])
        return np.hstack([V_obs, V_pred])

    def compute_stage_info_params(self, Z_obs, U_obs, Z_pred=None, U_pred=None):
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            return [np.zeros(self.nv) for _ in range(self.N_horizon)]

        window_size = self.gramian_window_size or len(Z_obs)
        G_list, V_list = [], []

        for k in range(self.N_horizon):
            V = self._build_combined_data_matrix(Z_obs, U_obs, Z_pred, U_pred, k)
            G_list.append(self._compute_gramian_sliding_window(V, window_size))
            V_list.append(V)

        grad_list = []
        for k, (G_k, V_k) in enumerate(zip(G_list, V_list)):
            G_reg = G_k + self.epsilon * np.eye(self.nv)
            try:
                G_inv = np.linalg.inv(G_reg)
                if np.linalg.cond(G_inv) > 1e10:
                    G_inv = np.linalg.inv(G_k + 10*self.epsilon*np.eye(self.nv))
            except np.linalg.LinAlgError:
                G_inv = np.linalg.pinv(G_reg)
            g_raw = 2.0 * G_inv @ np.sum(V_k, axis=1)
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                a = self.gradient_smoothing
                g = a * self.prev_gradients[k] + (1 - a) * g_raw
            else:
                g = g_raw
            grad_list.append(g)

        self.prev_gradients = [g.copy() for g in grad_list]
        return grad_list

    # ------------------------------------------------------------------
    # Safety checking (uses NOMINAL d_safe for monitoring -- no tightening)
    # ------------------------------------------------------------------

    def check_cbf_satisfaction(self, x_current, dynamic_positions=None):
        if self.n_obs == 0:
            return True, float('inf'), []

        if self.n_dynamic > 0 and dynamic_positions is None:
            raise ValueError(
                f"{self.n_dynamic} dynamic obstacle(s) present but "
                f"dynamic_positions not provided."
            )
        if dynamic_positions is not None and len(dynamic_positions) != self.n_dynamic:
            raise ValueError(
                f"Expected {self.n_dynamic} dynamic positions, "
                f"got {len(dynamic_positions)}."
            )

        y_pos, z_pos = float(x_current[0]), float(x_current[1])
        min_h, violations, idx = float('inf'), [], 0

        # Static obstacles
        for obs in self.obstacles:
            d = obs['radius'] + obs.get('safety_margin', 0.0)
            h = (y_pos - obs['center'][0])**2 + (z_pos - obs['center'][1])**2 - d**2
            min_h = min(min_h, h)
            if h < 0:
                violations.append((idx, h))
            idx += 1

        # Dynamic obstacles -- centers always from caller, never obs['center']
        if dynamic_positions is not None:
            for k_obs, obs in enumerate(self.dynamic_obstacles):
                d   = obs['radius'] + obs.get('safety_margin', 0.0)
                pos = dynamic_positions[k_obs]
                h   = (y_pos - pos[0])**2 + (z_pos - pos[1])**2 - d**2
                min_h = min(min_h, h)
                if h < 0:
                    violations.append((idx, h))
                idx += 1

        self.cbf_violations.append(min_h)
        return (min_h >= 0), min_h, violations

    # ------------------------------------------------------------------
    # Solver (unchanged)
    # ------------------------------------------------------------------

    def solve_with_fallback(self, solver, z_current, x_current=None,
                            dynamic_positions=None, verbose=False):
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)

        if x_current is not None and self.n_obs > 0:
            try:
                is_safe, min_h, _ = self.check_cbf_satisfaction(
                    x_current, dynamic_positions=dynamic_positions)
                if not is_safe and verbose:
                    print(f"⚠ Current state violates CBF: h_min = {min_h:.6f}")
            except ValueError as e:
                if verbose:
                    print(f"⚠ check_cbf_satisfaction skipped: {e}")

        t0     = time.time()
        status = solver.solve()
        self.solve_times.append(time.time() - t0)
        self.solve_statuses.append(status)

        if status == 0:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"✓ Solved in {self.solve_times[-1]:.4f}s")
            return u_opt, status
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"⚠ Max iterations (status 2)")
            return u_opt, status
        elif status == 4:
            if verbose:
                print(f"⚠ QP failure (status 4) -- CBF may be infeasible")
            try:
                return solver.get(0, "u"), status
            except Exception:
                return None, status
        else:
            if verbose:
                print(f"✗ Solver failed with status {status}")
            try:
                return solver.get(0, "u"), status
            except Exception:
                return None, status

    def extract_trajectory(self, solver):
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_diagnostics(self):
        if not self.solve_statuses:
            print("No solves recorded yet"); return
        print("\n" + "="*80)
        print("ACTIVE LEARNING MPC + TRUE CBF + VECTOR DISTURBANCE TIGHTENING")
        print("="*80)
        print(f"\nSolver Performance:")
        print(f"  Total solves: {len(self.solve_statuses)}")
        print(f"  Successful   (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"  Max iters    (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"  QP failures  (status 4): {sum(s == 4 for s in self.solve_statuses)}")
        print(f"  Other:                   "
              f"{sum(s not in (0,2,4) for s in self.solve_statuses)}")
        print(f"\nTiming:")
        print(f"  Average: {np.mean(self.solve_times):.4f}s")
        print(f"  Max:     {np.max(self.solve_times):.4f}s")
        if len(self.solve_times) > 1:
            print(f"  Median:  {np.median(self.solve_times):.4f}s")
        if self.cbf_violations and self.n_obs > 0:
            n_viol = sum(h < 0 for h in self.cbf_violations)
            print(f"\nCBF Safety (nominal d_safe monitoring):")
            print(f"  Static obstacles:  {self.n_static}")
            print(f"  Dynamic obstacles: {self.n_dynamic}")
            print(f"  Min barrier value: {np.min(self.cbf_violations):.6f}")
            print(f"  Mean barrier:      {np.mean(self.cbf_violations):.6f}")
            print(f"  Violations (h<0):  {n_viol}")
            if n_viol == 0:
                print("  ✓ All CBFs satisfied -- collision-free")
            else:
                print("  ✗ CBF violated -- collision may have occurred!")

        print("="*80 + "\n")


"""
Hybrid CBF Tightening via Conformal Prediction + Analytical Bound
=================================================================
Implements Algorithm: Hybrid CBF-Tightened Active Learning MPC

Based on Theorem 1 and Theorem 4 of the paper:
    ||d_k|| <= v_max * (rho^k ||E0||_F + (1-rho^k)/(1-rho) * nu)

Combined with conformal prediction calibrated on test data to give:
    P(h(x_{k+1}) >= (1-alpha) h(x_k)) >= 1 - gamma  for all k

Key change from previous version
----------------------------------
step() now returns (e_hat, r_bar) instead of a scalar delta_tight:
    e_hat  : np.ndarray (nx,)  -- EMA-smoothed physical disturbance vector C @ d_k
    r_bar  : float             -- conformal scalar bound on ||C d_k - e_hat||

The CBF constraint in the MPC uses both:
    h(x_next + e_hat) - (1-alpha_cbf) h(x_curr) - L_h * r_bar >= 0

This is less conservative than scalar tightening because it accounts for
the direction of the disturbance, not just its magnitude.
"""

import numpy as np
from collections import deque


import numpy as np
from collections import deque
 
 
"""
Hybrid CBF Tightening via Conformal Prediction
===============================================
step() returns a single scalar delta = r_bar (EMA residual quantile).

Key design decisions
--------------------
delta = r_bar only (NOT ||e_hat|| + r_bar):
    The adaptive Koopman update (del_A, del_B) absorbs the systematic
    disturbance that e_hat estimates. Only the unmodeled residual around
    that estimate drives CBF tightening. This holds AFTER adaptation has
    converged (i.e. after the warmup window).

Two init values are stored after calibrate():
    delta_tight_init      -- (1-gamma)-quantile of EMA residuals r_k
                             used online after warmup
    delta_tight_init_full -- (1-gamma)-quantile of full ||C d_k|| scores
                             used as warmup fallback BEFORE adaptation has
                             absorbed the systematic disturbance

In the loop:
    if i < adapt_window + 1:
        delta = disturbance_tightener.delta_tight_init_full  # conservative
    else:
        delta = disturbance_tightener.step(d_k, k=i)        # r_bar only
"""

import numpy as np
from collections import deque


class DisturbanceTightening:
    """
    CBF tightening using conformal prediction on EMA residuals.

    Offline: calibrate() computes two quantiles from test data:
        delta_tight_init_full -- full ||C d_k|| quantile (warmup fallback)
        delta_tight_init      -- EMA residual quantile   (online use)

    Online: step() returns r_bar = conformal quantile of ||s_k - e_hat_k||.
        e_hat is tracked internally for diagnostics only.

    Parameters
    ----------
    C              : np.ndarray (nx, nz)  -- observation matrix
    rho            : float                -- contraction rate
    nu             : float                -- drift bound
    E0_norm        : float                -- initial parameter error norm
    v_max          : float                -- bound on ||[z_k; u_k]||
    gamma          : float                -- risk level (0.05 -> 95% safety)
    window_size    : int                  -- sliding window for conformal update
    delta_max      : float                -- hard clip on delta
    smooth_alpha   : float                -- EMA weight on previous estimate
    use_analytical : bool                 -- blend analytical bound into delta
    """

    def __init__(self, C, rho, nu, E0_norm, v_max,
                 gamma=0.05,
                 window_size=50,
                 delta_max=0.5,
                 smooth_alpha=0.3,
                 use_analytical=False):

        self.C             = np.array(C, dtype=float)
        self.nx            = C.shape[0]
        self.rho           = float(rho)
        self.nu            = float(nu)
        self.E0_norm       = float(E0_norm)
        self.v_max         = float(v_max)
        self.gamma         = float(gamma)
        self.window_size   = int(window_size)
        self.delta_max     = float(delta_max)
        self.smooth_alpha  = float(smooth_alpha)
        self.use_analytical = bool(use_analytical)

        self.window = deque(maxlen=window_size)

        # Set by calibrate() -- two separate values
        self.delta_tight_init      = 0.0   # EMA residual quantile (online)
        self.delta_tight_init_full = 0.0   # full score quantile   (warmup)
        self.calibrated            = False

        self._e_hat = None   # EMA state, warm-started by calibrate()

        # Diagnostics
        self.history_r_bar      = []
        self.history_r_bar_ana  = []
        self.history_r_bar_conf = []
        self.history_e_hat_norm = []

        print(f"[DisturbanceTightening] Initialized")
        print(f"  rho={rho:.4f}, nu={nu:.6f}, E0_norm={E0_norm:.4f}")
        print(f"  gamma={gamma}, window={window_size}, delta_max={delta_max}")
        print(f"  use_analytical={use_analytical}")
        print(f"  delta = r_bar only (e_hat absorbed by adaptive Koopman)")

    # ------------------------------------------------------------------
    # Offline calibration
    # ------------------------------------------------------------------

    def calibrate(self, test_residuals):
        """
        Calibrate both delta_tight_init and delta_tight_init_full
        from test dataset residuals.

        delta_tight_init_full -- (1-gamma)-quantile of ||C d_k||
                                 conservative, for use during warmup before
                                 adaptation has absorbed systematic disturbance

        delta_tight_init      -- (1-gamma)-quantile of ||s_k - e_hat_k||
                                 tight, for use after warmup

        Seeds sliding window with EMA residuals and warm-starts EMA state.

        Parameters
        ----------
        test_residuals : array-like (T, nz)
            Raw residuals d_k = z_{k+1} - W_hat_k @ v_{k-1}.
        """
        residuals = np.array(test_residuals, dtype=float)  # (T, nz)

        # Project to physical space
        S = residuals @ self.C.T   # (T, nx)

        # Full disturbance norms -- for warmup fallback
        full_scores = np.linalg.norm(S, axis=1)   # (T,)

        # Replay EMA offline -- for online residual quantile
        a     = self.smooth_alpha
        e_hat = S[0].copy()
        ema_residuals = []
        for s in S:
            e_hat = a * e_hat + (1 - a) * s
            ema_residuals.append(np.linalg.norm(s - e_hat))
        ema_residuals = np.array(ema_residuals)

        n = len(ema_residuals)

        def conformal_quantile(scores):
            # q = min(np.ceil((1 - self.gamma) * (len(scores) + 1)) / len(scores), 1.0)
            # return float(np.quantile(scores, q))
            n   = len(scores)
            idx = min(int(np.ceil((1 - self.gamma) * (n + 1))) - 1, n - 1)
            return float(np.sort(scores)[idx])

        self.delta_tight_init_full = conformal_quantile(full_scores)
        self.delta_tight_init      = conformal_quantile(ema_residuals)

        # Seed sliding window with EMA residuals
        for r in ema_residuals[-self.window_size:]:
            self.window.append(r)

        # Warm-start EMA
        self._e_hat = e_hat.copy()

        self.calibrated = True

        print(f"[DisturbanceTightening] Calibrated on {n} test residuals")
        print(f"  ||C d_k|| scores  : mean={full_scores.mean():.4f}, "
              f"95th={np.percentile(full_scores, 95):.4f}, "
              f"max={full_scores.max():.4f}")
        print(f"  EMA residuals     : mean={ema_residuals.mean():.6f}, "
              f"max={ema_residuals.max():.6f}")
        print(f"  delta_tight_init_full : {self.delta_tight_init_full:.4f}  "
              f"(warmup, full disturbance)")
        print(f"  delta_tight_init      : {self.delta_tight_init:.6f}  "
              f"(online, EMA residual)")

        return self.delta_tight_init

    # ------------------------------------------------------------------
    # Static estimation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_nu(W_star_sequence):
        diffs = [np.linalg.norm(W_star_sequence[k+1] - W_star_sequence[k], 'fro')
                 for k in range(len(W_star_sequence)-1)]
        return float(np.percentile(diffs, 95))

    @staticmethod
    def estimate_rho_from_gramian(G_sequence, eta):
        rhos = [np.linalg.norm(np.eye(G.shape[0]) - eta * G, ord=2)
                for G in G_sequence]
        return float(np.mean(rhos))

    @staticmethod
    def estimate_E0_norm(Z_obs, U_obs, A_init, B_init):
        W_hat  = np.hstack([A_init, B_init])
        V      = np.vstack([Z_obs.T, U_obs.T])
        Z_next = Z_obs[1:].T
        W_star = Z_next @ np.linalg.pinv(V[:, :-1])
        return float(np.linalg.norm(W_star - W_hat, 'fro'))

    # ------------------------------------------------------------------
    # Online update
    # ------------------------------------------------------------------

    def step(self, d_k, k):
        """
        Compute delta at timestep k (call only AFTER warmup).

        Returns r_bar = conformal quantile of EMA residuals.
        e_hat is updated internally for diagnostics but NOT returned.

        Parameters
        ----------
        d_k : np.ndarray (nz,)  -- residual z_k - (A+dA)_{k-1} z_{k-1} - ...
        k   : int               -- current timestep

        Returns
        -------
        delta : float  -- scalar CBF tightening
        """
        s_k = self.C @ d_k

        # EMA update
        if self._e_hat is None:
            self._e_hat = s_k.copy()
        else:
            a = self.smooth_alpha
            self._e_hat = a * self._e_hat + (1 - a) * s_k

        # Residual: unmodeled part after EMA correction
        r_k = float(np.linalg.norm(s_k - self._e_hat))
        self.window.append(r_k)

        # Conformal quantile
        # if len(self.window) >= 2:
        #     scores  = np.array(self.window)
        #     n       = len(scores)
        #     q_level = min(np.ceil((1 - self.gamma) * (n + 1)) / n, 1.0)
        #     r_bar_conf = float(np.quantile(scores, q_level))
        # else:
        #     r_bar_conf = self.delta_tight_init

        if len(self.window) >= 2:
            scores = np.sort(np.array(self.window))
            n      = len(scores)
            idx    = min(int(np.ceil((1 - self.gamma) * (n + 1))) - 1, n - 1)
            r_bar_conf = float(scores[idx])
        else:
            r_bar_conf = self.delta_tight_init

        # Analytical bound (optional floor)
        eps_EMA = float(np.linalg.norm(self._e_hat))
        if self.use_analytical and self.rho < 1.0:
            rho_k     = self.rho ** k
            r_bar_ana = self.v_max * (
                rho_k * self.E0_norm
                + ((1 - rho_k) / (1 - self.rho)) * self.nu
            )
            delta = max(r_bar_conf + eps_EMA, r_bar_ana)
        else:
            r_bar_ana = 0.0
            delta     = r_bar_conf + eps_EMA

        delta = min(delta, self.delta_max)

        self.history_r_bar_ana.append(r_bar_ana)
        self.history_r_bar_conf.append(r_bar_conf)
        self.history_r_bar.append(delta)
        self.history_e_hat_norm.append(float(np.linalg.norm(self._e_hat)))

        return delta

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_diagnostics(self):
        if not self.history_r_bar:
            print("[DisturbanceTightening] No steps recorded yet")
            return

        delta = np.array(self.history_r_bar)
        ehat  = np.array(self.history_e_hat_norm)
        conf  = np.array(self.history_r_bar_conf)

        print("\n" + "="*60)
        print("DISTURBANCE TIGHTENING DIAGNOSTICS")
        print("="*60)
        print(f"  Steps recorded         : {len(delta)}")
        print(f"  delta  mean            : {delta.mean():.6f}")
        print(f"  delta  max             : {delta.max():.6f}")
        print(f"  delta  final           : {delta[-1]:.6f}")
        print(f"  ||e_hat|| mean         : {ehat.mean():.4f}  "
              f"(systematic disturbance, absorbed by adaptation)")
        print(f"  ||e_hat|| max          : {ehat.max():.4f}")
        print(f"  r_bar_conf final       : {conf[-1]:.6f}")
        print(f"  delta_tight_init_full  : {self.delta_tight_init_full:.4f}  "
              f"(used during warmup)")
        print(f"  delta_tight_init       : {self.delta_tight_init:.6f}  "
              f"(used to seed window)")
        if self.use_analytical:
            ana   = np.array(self.history_r_bar_ana)
            n_ana = np.sum(ana >= conf)
            print(f"  Analytical dominant    : {n_ana} steps")
        clipped = np.sum(delta >= self.delta_max * 0.99)
        if clipped > 0:
            print(f"  ⚠ Clipped at delta_max={self.delta_max} for {clipped} steps")
        print("="*60 + "\n")



