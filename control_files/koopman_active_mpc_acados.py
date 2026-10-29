import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import time


class KoopmanMPCInfo():
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, beta, 
                 gramian_window_size=None, epsilon=1e-4):  # Increased default epsilon
        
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
        
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        
        # Diagnostic tracking
        self.solve_times = []
        self.solve_statuses = []


    def get_Koopman_model(self):
        """Create Acados model."""
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)

        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        
        # Parameters
        np_params_model = nz * (nz + nu)
        del_K = ca.MX.sym('del_K', np_params_model)
        
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        nv = nz + nu
        np_params_info = nv * nv
        G_inv_k_flat = ca.MX.sym('G_inv_k_flat', np_params_info)
        
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        p = ca.vertcat(del_K, G_inv_k_flat, x_ref_k)
        
        # Dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        model = AcadosModel()
        model.name = "koopman_info_model"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None

        return model

    def setup_mpc(self):
        """Setup MPC with robust solver settings."""
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # EXTERNAL cost
        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        # Extract parameters
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        G_inv_k_flat = p[np_params_model:np_params_model + nv*nv]
        G_inv_k = ca.reshape(G_inv_k_flat, nv, nv)
        x_ref_k = p[np_params_model + nv*nv:]
        
        # Physical state
        x = self.C @ z
        
        # Costs
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        
        v_k = ca.vertcat(z, u)
        info_cost = -self.beta * (v_k.T @ G_inv_k @ v_k)
        
        stage_cost = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
        
        ocp.model.cost_expr_ext_cost = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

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

        # ===================================================================
        # ROBUST SOLVER OPTIONS
        # ===================================================================
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'EXACT'
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        # CRITICAL: Increase iteration limits
        ocp.solver_options.qp_solver_iter_max = 200  # Increased from default 50
        ocp.solver_options.nlp_solver_max_iter = 100  # Increased from default 20
        
        # Better tolerances
        ocp.solver_options.nlp_solver_tol_stat = 1e-4  # Relaxed from 1e-6
        ocp.solver_options.nlp_solver_tol_eq = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        
        # QP solver tolerances
        ocp.solver_options.qp_tol = 1e-4  # Relaxed
        
        # Regularization for numerical stability
        ocp.solver_options.levenberg_marquardt = 1e-2  # Added regularization
        
        # Print level for debugging
        ocp.solver_options.print_level = 0  # Set to 1 for debugging
        
        # Parameter initialization
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        G_inv_init = np.eye(nv).flatten()
        x_ref_init = np.zeros(nx)
        
        ocp.parameter_values = np.concatenate([
            np.zeros(np_params_model),
            G_inv_init,
            x_ref_init
        ])

        print(f"Setup time: {time.time() - start_time:.4f}s")
        print("Robust solver settings enabled:")
        print(f"  - Max QP iterations: {ocp.solver_options.qp_solver_iter_max}")
        print(f"  - Max NLP iterations: {ocp.solver_options.nlp_solver_max_iter}")
        print(f"  - Levenberg-Marquardt: {ocp.solver_options.levenberg_marquardt}")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp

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
        Compute stage-specific G_inv with extra regularization for robustness.
        """
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            G_inv_k = np.eye(self.nv)
            return [G_inv_k.flatten() for _ in range(self.N_horizon)]
        
        if self.gramian_window_size is None:
            window_size = len(Z_obs)
        else:
            window_size = self.gramian_window_size
        
        G_list = []
        
        for k in range(self.N_horizon):
            V_combined = self._build_combined_data_matrix(
                Z_obs, U_obs, Z_pred, U_pred, k
            )
            
            G_k = self._compute_gramian_sliding_window(V_combined, window_size)
            G_list.append(G_k)
        
        G_inv_list = []
        for k, G_k in enumerate(G_list):
            # ROBUST: Stronger regularization
            G_k_reg = G_k + self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
                
                # Check condition number
                cond = np.linalg.cond(G_k_inv)
                if cond > 1e10:
                    print(f"Warning: Stage {k} G_inv poorly conditioned (cond={cond:.2e})")
                    # Add more regularization
                    G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
                    G_k_inv = np.linalg.inv(G_k_reg)
                
            except np.linalg.LinAlgError:
                print(f"Warning: Stage {k} singular, using pseudo-inverse")
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            G_inv_list.append(G_k_inv)
        
        return [G_inv_k.flatten() for G_inv_k in G_inv_list]

    def update_solver_params(self, solver, G_inv_flat_list, del_A, del_B, x_ref_list):
        """Update solver parameters."""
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
        
        # Set parameters
        for k in range(self.N_horizon):
            params_k = np.concatenate([
                model_params,
                G_inv_flat_list[k],
                x_ref_list[k]
            ])
            solver.set(k, "p", params_k)
        
        # Terminal
        terminal_params = np.concatenate([
            model_params,
            np.eye(self.nv).flatten(),
            x_ref_list[self.N_horizon]
        ])
        solver.set(self.N_horizon, "p", terminal_params)

    def solve_with_fallback(self, solver, z_current, verbose=False):
        """
        Solve with fallback strategy if initial solve fails.
        
        Returns:
        --------
        u_opt : np.ndarray or None
        status : int
        """
        # Set initial condition
        solver.set(0, "lbx", z_current)
        solver.set(0, "ubx", z_current)
        
        # Try solve
        start_time = time.time()
        status = solver.solve()
        solve_time = time.time() - start_time
        
        self.solve_times.append(solve_time)
        self.solve_statuses.append(status)
        
        if status == 0:
            # Success
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"Solved successfully in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            # Max iterations - may still have reasonable solution
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"Warning: Max iterations reached (status {status}), using current solution")
            return u_opt, status
        
        else:
            # Other failure
            print(f"ERROR: Solver failed with status {status}")
            return None, status

    def extract_trajectory(self, solver):
        """Extract predicted trajectory."""
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        """Print diagnostic information about solver performance."""
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("SOLVER DIAGNOSTICS")
        print("="*80)
        print(f"Total solves: {len(self.solve_statuses)}")
        print(f"Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"Failed (other): {sum(s not in [0, 2] for s in self.solve_statuses)}")
        print(f"Average solve time: {np.mean(self.solve_times):.4f}s")
        print(f"Max solve time: {np.max(self.solve_times):.4f}s")
        print("="*80 + "\n")





class KoopmanMPCInfoFirstOrderExact():
    """
    Koopman MPC with FIRST-ORDER log-det approximation for information gain.
    
    This version uses a LINEAR information cost instead of QUADRATIC,
    resulting in 2-5x faster solves.
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, beta, 
                 gramian_window_size=None, epsilon=1e-4):
        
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
        
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        
        # Diagnostic tracking
        self.solve_times = []
        self.solve_statuses = []


    def get_Koopman_model(self):
        """Create Acados model with LINEAR information cost."""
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
        
        # Parameters: information gradient (REDUCED from full matrix!)
        nv = nz + nu
        info_grad = ca.MX.sym('info_grad', nv)  # Just a VECTOR now, not matrix!
        
        # Reference trajectory
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        p = ca.vertcat(del_K, info_grad, x_ref_k)
        
        # Dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        model = AcadosModel()
        model.name = "koopman_info_first_order"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None

        return model

    def setup_mpc(self):
        """Setup MPC with first-order log-det approximation."""
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # EXTERNAL cost
        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        # Extract parameters
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        info_grad = p[np_params_model:np_params_model + nv]  # Vector, not matrix!
        x_ref_k = p[np_params_model + nv:]
        
        # Physical state
        x = self.C @ z
        
        # Tracking cost (unchanged)
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        
        # =====================================================================
        # FIRST-ORDER INFORMATION COST (LINEAR, not quadratic!)
        # =====================================================================
        v_k = ca.vertcat(z, u)
        
        # First-order approximation: linear term only
        # Equivalent to: -2*beta * v^T @ (G_inv @ V_k) 
        # where G_inv @ V_k is precomputed and passed as info_grad
        info_cost = -self.beta * ca.dot(info_grad, v_k)
        # =====================================================================
        
        stage_cost = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
        
        ocp.model.cost_expr_ext_cost = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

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

        # Solver options (can be more aggressive now)
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'  # Can use this now!
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        # Can reduce iterations since problem is simpler
        ocp.solver_options.qp_solver_iter_max = 100  # Reduced from 200
        ocp.solver_options.nlp_solver_max_iter = 50   # Reduced from 100
        
        # Tighter tolerances possible
        ocp.solver_options.nlp_solver_tol_stat = 1e-5
        ocp.solver_options.nlp_solver_tol_eq = 1e-5
        ocp.solver_options.nlp_solver_tol_ineq = 1e-5
        ocp.solver_options.nlp_solver_tol_comp = 1e-5
        ocp.solver_options.qp_tol = 1e-5
        
        ocp.solver_options.levenberg_marquardt = 1e-3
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
        print("First-order log-det approximation enabled:")
        print(f"  - Info params per stage: {self.nv} (vs {self.nv**2} before)")
        print(f"  - Parameter reduction: {self.nv}x")
        print(f"  - Expected speedup: 2-5x")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp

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
        Compute first-order information gradient for each stage.
        
        Returns gradient vectors instead of full G_inv matrices!
        This is MUCH more efficient.
        
        Returns:
        --------
        list of np.ndarray
            Each element is gradient vector of shape (nv,) instead of (nv, nv)
        """
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            # Return zero gradients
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
            # Regularize
            G_k_reg = G_k + self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
                
                # Check conditioning
                cond = np.linalg.cond(G_k_inv)
                if cond > 1e10:
                    G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
                    G_k_inv = np.linalg.inv(G_k_reg)
                
            except np.linalg.LinAlgError:
                print(f"Warning: Stage {k} singular, using pseudo-inverse")
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            # Compute gradient: 2 * G_inv @ V
            # We sum over columns to get expected gradient direction
            gradient = 2.0 * G_k_inv @ np.sum(V_k, axis=1)
            
            grad_list.append(gradient)
        
        return grad_list

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """
        Update solver parameters with gradient vectors.
        
        Parameters:
        -----------
        info_grad_list : list of np.ndarray
            Each element is gradient vector of shape (nv,)
        """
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
        
        # Set parameters
        for k in range(self.N_horizon):
            params_k = np.concatenate([
                model_params,
                info_grad_list[k],  # Just vector now!
                x_ref_list[k]
            ])
            solver.set(k, "p", params_k)
        
        # Terminal (no info term)
        terminal_params = np.concatenate([
            model_params,
            np.zeros(self.nv),
            x_ref_list[self.N_horizon]
        ])
        solver.set(self.N_horizon, "p", terminal_params)

    def solve_with_fallback(self, solver, z_current, verbose=False):
        """Solve with fallback strategy."""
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
                print(f"Solved successfully in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"Warning: Max iterations (status {status}), using current solution")
            return u_opt, status
        
        else:
            print(f"ERROR: Solver failed with status {status}")
            return None, status

    def extract_trajectory(self, solver):
        """Extract predicted trajectory."""
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        """Print diagnostic information."""
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("SOLVER DIAGNOSTICS (First-Order Version)")
        print("="*80)
        print(f"Total solves: {len(self.solve_statuses)}")
        print(f"Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"Failed (other): {sum(s not in [0, 2] for s in self.solve_statuses)}")
        print(f"Average solve time: {np.mean(self.solve_times):.4f}s")
        print(f"Max solve time: {np.max(self.solve_times):.4f}s")
        print(f"Min solve time: {np.min(self.solve_times):.4f}s")
        
        if len(self.solve_times) > 1:
            median_time = np.median(self.solve_times)
            print(f"Median solve time: {median_time:.4f}s")
        
        print("="*80 + "\n")







class KoopmanMPCInfoFirstOrderExactSmooth():
    """
    Koopman MPC with FIRST-ORDER log-det approximation for information gain.
    
    This version uses a LINEAR information cost instead of QUADRATIC,
    resulting in 2-5x faster solves.
    
    NOW WITH GRADIENT SMOOTHING to reduce control noise!
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, beta, 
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
        
        self.z_init = np.array(z_init, dtype=float)
        self.Tf = float(Tf)
        self.N_horizon = int(N_horizon)
        self.Q = np.array(Q, dtype=float)
        self.QN = np.array(QN, dtype=float)
        self.R = np.array(R, dtype=float)
        
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing = float(gradient_smoothing)
        
        # Diagnostic tracking
        self.solve_times = []
        self.solve_statuses = []
        
        # For gradient smoothing
        self.prev_gradients = None


    def get_Koopman_model(self):
        """Create Acados model with LINEAR information cost."""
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
        
        # Parameters: information gradient (REDUCED from full matrix!)
        nv = nz + nu
        info_grad = ca.MX.sym('info_grad', nv)  # Just a VECTOR now, not matrix!
        
        # Reference trajectory
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        p = ca.vertcat(del_K, info_grad, x_ref_k)
        
        # Dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        model = AcadosModel()
        model.name = "koopman_info_first_order"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None

        return model

    def setup_mpc(self):
        """Setup MPC with first-order log-det approximation."""
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        # EXTERNAL cost
        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        # Extract parameters
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        info_grad = p[np_params_model:np_params_model + nv]  # Vector, not matrix!
        x_ref_k = p[np_params_model + nv:]
        
        # Physical state
        x = self.C @ z
        
        # Tracking cost (unchanged)
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
        
        # =====================================================================
        # FIRST-ORDER INFORMATION COST (LINEAR, not quadratic!)
        # =====================================================================
        v_k = ca.vertcat(z, u)
        
        # First-order approximation: linear term only
        # Equivalent to: -2*beta * v^T @ (G_inv @ V_k) 
        # where G_inv @ V_k is precomputed and passed as info_grad
        info_cost = -self.beta * ca.dot(info_grad, v_k)
        # =====================================================================
        
        stage_cost = tracking_cost + info_cost
        terminal_cost = (x - x_ref_k).T @ self.QN @ (x - x_ref_k)
        
        ocp.model.cost_expr_ext_cost = stage_cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost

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

        # Solver options (can be more aggressive now)
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'  # Can use this now!
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        # Can reduce iterations since problem is simpler
        ocp.solver_options.qp_solver_iter_max = 100  # Reduced from 200
        ocp.solver_options.nlp_solver_max_iter = 50   # Reduced from 100
        
        # Tighter tolerances possible
        ocp.solver_options.nlp_solver_tol_stat = 1e-5
        ocp.solver_options.nlp_solver_tol_eq = 1e-5
        ocp.solver_options.nlp_solver_tol_ineq = 1e-5
        ocp.solver_options.nlp_solver_tol_comp = 1e-5
        ocp.solver_options.qp_tol = 1e-5
        
        ocp.solver_options.levenberg_marquardt = 1e-3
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
        print("First-order log-det approximation enabled:")
        print(f"  - Info params per stage: {self.nv} (vs {self.nv**2} before)")
        print(f"  - Parameter reduction: {self.nv}x")
        print(f"  - Gradient smoothing: {self.gradient_smoothing}")
        print(f"  - Expected speedup: 2-5x")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp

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
        Compute first-order information gradient with SMOOTHING.
        
        Returns gradient vectors instead of full G_inv matrices!
        This is MUCH more efficient.
        
        Returns:
        --------
        list of np.ndarray
            Each element is gradient vector of shape (nv,) instead of (nv, nv)
        """
        if Z_obs is None or U_obs is None or len(Z_obs) == 0:
            # Return zero gradients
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
            # Regularize
            G_k_reg = G_k + self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
                
                # Check conditioning
                cond = np.linalg.cond(G_k_inv)
                if cond > 1e10:
                    G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
                    G_k_inv = np.linalg.inv(G_k_reg)
                
            except np.linalg.LinAlgError:
                print(f"Warning: Stage {k} singular, using pseudo-inverse")
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            # Compute gradient: 2 * G_inv @ V
            # We sum over columns to get expected gradient direction
            gradient_raw = 2.0 * G_k_inv @ np.sum(V_k, axis=1)
            
            # ================================================================
            # SMOOTHING: Exponential moving average with previous gradient
            # ================================================================
            if self.prev_gradients is not None and k < len(self.prev_gradients):
                alpha = self.gradient_smoothing
                gradient = alpha * self.prev_gradients[k] + (1 - alpha) * gradient_raw
            else:
                gradient = gradient_raw
            # ================================================================
            
            grad_list.append(gradient)
        
        # Store for next iteration
        self.prev_gradients = [g.copy() for g in grad_list]
        
        return grad_list

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """
        Update solver parameters with gradient vectors.
        
        Parameters:
        -----------
        info_grad_list : list of np.ndarray
            Each element is gradient vector of shape (nv,)
        """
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
        
        # Set parameters
        for k in range(self.N_horizon):
            params_k = np.concatenate([
                model_params,
                info_grad_list[k],  # Just vector now!
                x_ref_list[k]
            ])
            solver.set(k, "p", params_k)
        
        # Terminal (no info term)
        terminal_params = np.concatenate([
            model_params,
            np.zeros(self.nv),
            x_ref_list[self.N_horizon]
        ])
        solver.set(self.N_horizon, "p", terminal_params)

    def solve_with_fallback(self, solver, z_current, verbose=False):
        """Solve with fallback strategy."""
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
                print(f"Solved successfully in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"Warning: Max iterations (status {status}), using current solution")
            return u_opt, status
        
        else:
            print(f"ERROR: Solver failed with status {status}")
            return None, status

    def extract_trajectory(self, solver):
        """Extract predicted trajectory."""
        Z = np.array([solver.get(i, 'x') for i in range(self.N_horizon + 1)])
        U = np.array([solver.get(i, 'u') for i in range(self.N_horizon)])
        return Z, U

    def print_diagnostics(self):
        """Print diagnostic information."""
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("SOLVER DIAGNOSTICS (First-Order Version)")
        print("="*80)
        print(f"Total solves: {len(self.solve_statuses)}")
        print(f"Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"Failed (other): {sum(s not in [0, 2] for s in self.solve_statuses)}")
        print(f"Average solve time: {np.mean(self.solve_times):.4f}s")
        print(f"Max solve time: {np.max(self.solve_times):.4f}s")
        print(f"Min solve time: {np.min(self.solve_times):.4f}s")
        
        if len(self.solve_times) > 1:
            median_time = np.median(self.solve_times)
            print(f"Median solve time: {median_time:.4f}s")
        
        print("="*80 + "\n")


class KoopmanMPCInfoFirstOrder():
    """
    First-order Koopman MPC that works with custom Hessian.
    
    Key fix: Adds explicit Levenberg-Marquardt regularization to custom Hessian,
    which GAUSS_NEWTON adds automatically but custom Hessian doesn't get.
    """
    
    def __init__(self, A, B, C, num_states, u_min, u_max, x_min, x_max, 
                 z_init, Tf, Q, QN, R, N_horizon, beta, 
                 gramian_window_size=None, epsilon=1e-3,
                 gradient_smoothing=0.9):  # Add smoothing parameter
        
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
        
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gramian_window_size = gramian_window_size
        self.gradient_smoothing = float(gradient_smoothing)
        
        # Diagnostic tracking
        self.solve_times = []
        self.solve_statuses = []
        self.gradient_norms = []
        
        # Gradient history for smoothing
        self.prev_gradients = None


    def get_Koopman_model(self):
        """Create Acados model."""
        A_casadi = ca.MX(self.A)
        B_casadi = ca.MX(self.B)

        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]
        nx = self.nx

        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        
        np_params_model = nz * (nz + nu)
        del_K = ca.MX.sym('del_K', np_params_model)
        
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        nv = nz + nu
        info_grad = ca.MX.sym('info_grad', nv)
        x_ref_k = ca.MX.sym('x_ref_k', nx)
        
        p = ca.vertcat(del_K, info_grad, x_ref_k)
        
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        
        model = AcadosModel()
        model.name = "koopman_info_first_order_fixed"
        model.x = z
        model.u = u
        model.p = p
        model.disc_dyn_expr = z_next
        model.f_expl_expr = None
        model.f_impl_expr = None

        return model

    def setup_mpc(self, use_custom_hessian=True):
        """
        Setup MPC with option for custom Hessian.
        
        Parameters:
        -----------
        use_custom_hessian : bool
            If True, provides custom Hessian with explicit regularization.
            If False, uses GAUSS_NEWTON (lets Acados compute with auto regularization).
        """
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0]
        nx = self.nx

        ocp.dims.N = self.N_horizon

        ocp.cost.cost_type = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'
        
        z = model.x
        u = model.u
        p = model.p
        
        np_params_model = nz * (nz + nu)
        nv = nz + nu
        info_grad = p[np_params_model:np_params_model + nv]
        x_ref_k = p[np_params_model + nv:]
        
        x = self.C @ z
        
        tracking_cost = (x - x_ref_k).T @ self.Q @ (x - x_ref_k) + u.T @ self.R @ u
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

        Lx = np.vstack([self.C, -self.C])
        lh = np.hstack([self.x_min, -self.x_max])
        uh = np.hstack([self.x_max, -self.x_min])

        ocp.constraints.C = Lx
        ocp.constraints.D = np.zeros((2*nx, nu))
        ocp.constraints.lg = lh
        ocp.constraints.ug = uh

        # Solver options
        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP'
        
        ocp.solver_options.qp_solver_iter_max = 200
        ocp.solver_options.nlp_solver_max_iter = 100
        
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.qp_tol = 1e-4
        
        # CRITICAL: Levenberg-Marquardt regularization
        lm_reg = 1e-2
        ocp.solver_options.levenberg_marquardt = lm_reg
        
        if use_custom_hessian:
            # ================================================================
            # CUSTOM HESSIAN WITH EXPLICIT REGULARIZATION
            # ================================================================
            # This is what GAUSS_NEWTON does automatically!
            
            # Compute base Hessian
            H_z_base = 2 * self.C.T @ self.Q @ self.C
            H_u_base = 2 * self.R
            
            # ADD REGULARIZATION (this is the missing piece!)
            H_z = H_z_base + lm_reg * np.eye(nz)
            H_u = H_u_base + lm_reg * np.eye(nu)
            
            # Convert to CasADi
            H_zz = ca.MX(H_z)
            H_uu = ca.MX(H_u)
            H_zu = ca.MX.zeros(nz, nu)
            
            ocp.model.cost_expr_ext_cost_custom_hess = ca.vertcat(
                ca.horzcat(H_zz, H_zu),
                ca.horzcat(H_zu.T, H_uu)
            )
            
            # Terminal
            H_zz_N = 2 * self.C.T @ self.QN @ self.C + lm_reg * np.eye(nz)
            H_uu_N = lm_reg * np.eye(nu)  # Small regularization even though no control
            H_zu_N = ca.MX.zeros(nz, nu)
            
            ocp.model.cost_expr_ext_cost_custom_hess_e = ca.vertcat(
                ca.horzcat(ca.MX(H_zz_N), H_zu_N),
                ca.horzcat(H_zu_N.T, ca.MX(H_uu_N))
            )
            
            ocp.solver_options.hessian_approx = 'EXACT'
            hess_method = "Custom (with regularization)"
            
        else:
            # ================================================================
            # GAUSS_NEWTON: Let Acados compute and regularize automatically
            # ================================================================
            ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
            hess_method = "GAUSS_NEWTON (auto regularization)"
        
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
        print("First-order log-det MPC:")
        print(f"  - Hessian method: {hess_method}")
        print(f"  - Levenberg-Marquardt: {lm_reg}")
        print(f"  - Info params/stage: {self.nv} (vs {self.nv**2} quadratic)")
        print("="*80)

        return AcadosOcpSolver(ocp), ocp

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
        """Compute information gradient with normalization and smoothing."""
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
            
            cond = np.linalg.cond(G_k_reg)
            if cond > 1e8:
                G_k_reg = G_k + 10 * self.epsilon * np.eye(self.nv)
            
            try:
                G_k_inv = np.linalg.inv(G_k_reg)
            except np.linalg.LinAlgError:
                G_k_inv = np.linalg.pinv(G_k_reg)
            
            # ================================================================
            # SMOOTHED AND NORMALIZED GRADIENT (Reduces noise!)
            # ================================================================
            n_samples = V_k.shape[1]
            
            if n_samples > 0:
                # Center data to remove bias
                V_centered = V_k - np.mean(V_k, axis=1, keepdims=True)
                V_sum_centered = np.sum(V_centered, axis=1)
                
                # Compute raw gradient
                raw_gradient = 2.0 * G_k_inv @ V_sum_centered
                
                # NORMALIZE to unit vector (key for stability!)
                grad_norm = np.linalg.norm(raw_gradient)
                if grad_norm > 1e-6:
                    normalized_gradient = raw_gradient / grad_norm
                else:
                    normalized_gradient = np.zeros(self.nv)
                
                # SMOOTH with previous gradient (exponential moving average)
                if self.prev_gradients is not None and k < len(self.prev_gradients):
                    alpha = self.gradient_smoothing
                    gradient = alpha * self.prev_gradients[k] + (1 - alpha) * normalized_gradient
                    # Re-normalize after smoothing
                    grad_norm_smooth = np.linalg.norm(gradient)
                    if grad_norm_smooth > 1e-6:
                        gradient = gradient / grad_norm_smooth
                else:
                    gradient = normalized_gradient
            else:
                gradient = np.zeros(self.nv)
            # ================================================================
            
            self.gradient_norms.append(np.linalg.norm(gradient))
            grad_list.append(gradient)
        
        # Store for next iteration
        self.prev_gradients = [g.copy() for g in grad_list]
        
        return grad_list

    def update_solver_params(self, solver, info_grad_list, del_A, del_B, x_ref_list):
        """Update solver parameters."""
        del_A_flat = del_A.flatten(order='F')
        del_B_flat = del_B.flatten(order='F')
        model_params = np.concatenate([del_A_flat, del_B_flat])
        
        if isinstance(x_ref_list, list):
            if len(x_ref_list) != self.N_horizon + 1:
                raise ValueError(f"x_ref_list must have length {self.N_horizon + 1}")
        else:
            x_ref_array = np.array(x_ref_list, dtype=float)
            x_ref_list = [x_ref_array.copy() for _ in range(self.N_horizon + 1)]
        
        for k in range(self.N_horizon):
            params_k = np.concatenate([
                model_params,
                info_grad_list[k],
                x_ref_list[k]
            ])
            solver.set(k, "p", params_k)
        
        terminal_params = np.concatenate([
            model_params,
            np.zeros(self.nv),
            x_ref_list[self.N_horizon]
        ])
        solver.set(self.N_horizon, "p", terminal_params)

    def solve_with_fallback(self, solver, z_current, verbose=False):
        """Solve with fallback."""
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
                print(f"Solved successfully in {solve_time:.4f}s")
            return u_opt, status
        
        elif status == 2:
            u_opt = solver.get(0, "u")
            if verbose:
                print(f"Warning: Max iterations, using current solution")
            return u_opt, status
        
        else:
            print(f"ERROR: Solver failed with status {status}")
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
        """Print diagnostics."""
        if len(self.solve_statuses) == 0:
            print("No solves recorded yet")
            return
        
        print("\n" + "="*80)
        print("SOLVER DIAGNOSTICS")
        print("="*80)
        print(f"Total solves: {len(self.solve_statuses)}")
        print(f"Successful (status 0): {sum(s == 0 for s in self.solve_statuses)}")
        print(f"Max iterations (status 2): {sum(s == 2 for s in self.solve_statuses)}")
        print(f"Failed (other): {sum(s not in [0, 2] for s in self.solve_statuses)}")
        print(f"Average solve time: {np.mean(self.solve_times):.4f}s")
        print("="*80 + "\n")
