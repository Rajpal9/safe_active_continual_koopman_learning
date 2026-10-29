# nmpc_osqp_safety_filter.py

import time
import numpy as np
import osqp
from scipy import sparse


class ObstacleConstraint:
    """
    System-independent obstacle constraint
    Works for any system with 2D or 3D position in state space
    """
    
    def __init__(self, center, radius, safety_margin=0.2, position_indices=[0, 1]):
        """
        Args:
            center: obstacle center position (2D or 3D)
            radius: obstacle radius
            safety_margin: additional safety buffer
            position_indices: indices in state vector corresponding to position
                             e.g., [0, 1] for 2D quadrotor [y, z, ...]
                             e.g., [0, 1, 2] for 3D quadrotor [x, y, z, ...]
        """
        self.center = np.array(center)
        self.radius = radius
        self.safety_margin = safety_margin
        self.total_radius = radius + safety_margin
        self.position_indices = np.array(position_indices)
        self.dim = len(position_indices)
    
    def get_position_from_state(self, x):
        """Extract position from full state vector"""
        return x[self.position_indices]
    
    def distance_to(self, x):
        """Compute distance from state to obstacle center"""
        pos = self.get_position_from_state(x)
        return np.linalg.norm(pos - self.center)
    
    def is_violated(self, x):
        """Check if constraint is violated"""
        return self.distance_to(x) < self.total_radius
    
    def linearize_constraint(self, x_ref):
        """
        Linearize obstacle constraint around reference state
        
        Constraint: ||p - p_obs||^2 >= r_safe^2
        Linearization: 2*(p_ref - p_obs)^T * (p - p_ref) >= r_safe^2 - ||p_ref - p_obs||^2
        
        Returns:
            gradient: gradient w.r.t. full state
            offset: RHS of linearized constraint
        """
        p_ref = self.get_position_from_state(x_ref)
        diff = p_ref - self.center
        dist_ref = np.linalg.norm(diff)
        
        # Gradient (only non-zero for position states)
        gradient = np.zeros_like(x_ref)
        
        if dist_ref > 1e-6:
            # Normal direction from obstacle to reference point
            normal = diff / dist_ref
            gradient[self.position_indices] = 2 * normal
            
            # RHS of linearized constraint
            offset = self.total_radius**2 - dist_ref**2
        else:
            # Reference is at obstacle center - use large penalty
            gradient[self.position_indices] = 1.0
            offset = self.total_radius**2
        
        return gradient, offset


class NonlinearMPCSafetyFilter:
    """
    System-independent NMPC-based safety filter
    Works with any control-affine system
    """

    def __init__(self, state_dim, control_dim, observation_matrix, 
                 N, dt, umin, umax, xmin, xmax, 
                 Q, R, QN, solver_settings):
        """
        Args:
            state_dim: dimension of lifted/full state
            control_dim: dimension of control input
            observation_matrix: C matrix mapping state to observable quantities
            N: prediction horizon
            dt: timestep
            umin, umax: control bounds (control_dim,)
            xmin, xmax: state bounds (observable_dim,)
            Q, R, QN: cost matrices
            solver_settings: OSQP solver settings
        """
        self.nz = state_dim
        self.nu = control_dim
        self.C = observation_matrix
        self.nx = observation_matrix.shape[0]  # Observable state dimension
        
        self.N = N
        self.dt = dt
        self.umin = umin
        self.umax = umax
        self.xmin = xmin
        self.xmax = xmax
        
        self.Q = Q
        self.R = R
        self.QN = QN
        
        self.solver_settings = solver_settings
        
        # Obstacle constraints
        self.obstacle_constraints = []
        
        # Timing and metrics
        self.prep_time = []
        self.qp_time = []
        self.comp_time = []
        self.safety_violations = []
        self.min_obstacle_distances = []

    def add_obstacle(self, center, radius, safety_margin=0.2, position_indices=None):
        """
        Add obstacle constraint (system-independent)
        
        Args:
            center: obstacle center
            radius: obstacle radius
            safety_margin: safety buffer
            position_indices: which state indices represent position
                            If None, assumes first len(center) states are position
        """
        if position_indices is None:
            position_indices = list(range(len(center)))
        
        obs = ObstacleConstraint(center, radius, safety_margin, position_indices)
        self.obstacle_constraints.append(obs)
        print(f"Added obstacle at {center} with radius {radius}m + {safety_margin}m margin")

    def construct_objective_(self, x_ref):
        """
        Construct MPC objective function
        Tracks reference trajectory
        """
        # Quadratic objective
        self._osqp_P = sparse.block_diag([
            sparse.kron(sparse.eye(self.N), self.C.T @ self.Q @ self.C),
            self.C.T @ self.QN @ self.C,
            sparse.kron(sparse.eye(self.N), self.R)
        ], format='csc')

        # Linear objective
        self._osqp_q = np.hstack([
            (self.C.T @ self.Q @ (self.C @ self.z_init[:-1, :].T - x_ref.reshape(-1, 1))).flatten(order='F'),
            self.C.T @ self.QN @ (self.C @ self.z_init[-1, :] - x_ref),
            (self.R @ (self.u_init.T)).flatten(order='F')
        ])

    def update_objective_(self, xr, u_lqr):
        """
        Update objective to track LQR solution (warm start)
        """
        self._osqp_q[:self.nz * (self.N + 1) + self.nu * self.N] = np.hstack([
            (self.C.T @ self.Q @ (self.x_init[:, :-1] - xr[:, :-1])).flatten(order='F'),
            self.C.T @ self.QN @ (self.x_init[:, -1] - xr[:, -1]),
            (self.R @ (self.u_init.T - u_lqr)).flatten(order='F')
        ])

    def construct_constraint_matrix_(self, A_lst, B_lst):
        """
        Construct constraint matrix (system-independent)
        """
        # ===== DYNAMICS CONSTRAINTS =====
        A_dyn = sparse.vstack((
            sparse.csc_matrix((self.nz, (self.N + 1) * self.nz)),
            sparse.hstack((sparse.block_diag(A_lst), 
                          sparse.csc_matrix((self.N * self.nz, self.nz))))
        ))
        Ax = -sparse.eye((self.N + 1) * self.nz) + A_dyn
        Bu = sparse.vstack((
            sparse.csc_matrix((self.nz, self.N * self.nu)),
            sparse.block_diag(B_lst)
        ))
        Aeq = sparse.hstack([Ax, Bu])

        # ===== INPUT CONSTRAINTS =====
        Aineq_u = sparse.hstack([
            sparse.csc_matrix((self.N * self.nu, (self.N + 1) * self.nz)),
            sparse.eye(self.N * self.nu)
        ])

        # ===== STATE CONSTRAINTS =====
        Aineq_x = sparse.hstack([
            sparse.kron(sparse.eye(self.N + 1), self.C),
            sparse.csc_matrix(((self.N + 1) * self.nx, self.N * self.nu))
        ])

        # ===== OBSTACLE CONSTRAINTS =====
        # Each obstacle, each timestep: gradient^T * z >= offset
        if len(self.obstacle_constraints) > 0:
            n_obs_constraints = len(self.obstacle_constraints) * (self.N + 1)
            Aineq_obs_rows = []
            
            for t in range(self.N + 1):
                for obs in self.obstacle_constraints:
                    # Row for this obstacle at this timestep
                    # gradient is w.r.t. observable state, need to map through C
                    row = sparse.lil_matrix((1, (self.N + 1) * self.nz + self.N * self.nu))
                    # Placeholder - will be updated in construct_constraint_vecs_
                    # based on linearization point
                    Aineq_obs_rows.append(row)
            
            Aineq_obs = sparse.vstack(Aineq_obs_rows) if len(Aineq_obs_rows) > 0 else \
                       sparse.csc_matrix((0, (self.N + 1) * self.nz + self.N * self.nu))
            
            self._osqp_A = sparse.vstack([Aeq, Aineq_u, Aineq_x, Aineq_obs], format='csc')
        else:
            self._osqp_A = sparse.vstack([Aeq, Aineq_u, Aineq_x], format='csc')

        self._osqp_A.eliminate_zeros()

    def construct_constraint_vecs_(self, z):
        """
        Construct constraint vectors (system-independent)
        Handles obstacle constraints via linearization
        """
        self.n_opt_x = self.nz * (self.N + 1)
        self.n_opt_x_u = self.nz * (self.N + 1) + self.nu * self.N

        # ===== DYNAMICS CONSTRAINTS =====
        dz0 = z - self.z_init[0, :]
        leq = np.hstack([-dz0, -self.r_vec])
        ueq = leq

        # ===== INPUT CONSTRAINTS =====
        u_init_flat = self.u_init.flatten()
        self.umin_tiled = np.tile(self.umin, self.N)
        self.umax_tiled = np.tile(self.umax, self.N)
        lineq_u = self.umin_tiled - u_init_flat
        uineq_u = self.umax_tiled - u_init_flat

        # ===== STATE CONSTRAINTS =====
        x_init_flat = self.x_init.flatten(order='F')
        self.xmin_tiled = np.tile(self.xmin, self.N + 1)
        self.xmax_tiled = np.tile(self.xmax, self.N + 1)
        lineq_x = self.xmin_tiled - x_init_flat
        uineq_x = self.xmax_tiled - x_init_flat

        # ===== OBSTACLE CONSTRAINTS =====
        if len(self.obstacle_constraints) > 0:
            lineq_obs = []
            uineq_obs = []
            
            for t in range(self.N + 1):
                x_ref_t = self.x_init[:, t]  # Observable state at time t
                
                for obs in self.obstacle_constraints:
                    # Get linearized constraint
                    gradient_x, offset = obs.linearize_constraint(x_ref_t)
                    
                    # gradient is w.r.t. observable state x
                    # We need constraint on lifted state z where x = C*z
                    # gradient_x^T * x >= offset
                    # gradient_x^T * C * z >= offset
                    # So: gradient_z = C^T * gradient_x
                    
                    gradient_z = self.C.T @ gradient_x
                    
                    # Update constraint matrix for this obstacle at this time
                    # (This is a bit hacky - better to rebuild matrix, but this is more efficient)
                    
                    # Lower bound
                    lineq_obs.append(offset)
                    # Upper bound (infinity for >= constraints)
                    uineq_obs.append(np.inf)
            
            self._osqp_l = np.hstack([leq, lineq_u, lineq_x, lineq_obs])
            self._osqp_u = np.hstack([ueq, uineq_u, uineq_x, uineq_obs])
            
            # Update obstacle constraint matrix data
            self._update_obstacle_constraint_matrix()
        else:
            self._osqp_l = np.hstack([leq, lineq_u, lineq_x])
            self._osqp_u = np.hstack([ueq, uineq_u, uineq_x])

    def _update_obstacle_constraint_matrix(self):
        """Update obstacle constraint gradients in constraint matrix"""
        if len(self.obstacle_constraints) == 0:
            return
        
        # Start index of obstacle constraints in A matrix
        n_eq = self.nz * (self.N + 1)
        n_ineq_u = self.N * self.nu
        n_ineq_x = (self.N + 1) * self.nx
        start_row = n_eq + n_ineq_u + n_ineq_x
        
        row_idx = start_row
        for t in range(self.N + 1):
            x_ref_t = self.x_init[:, t]
            
            for obs in self.obstacle_constraints:
                gradient_x, _ = obs.linearize_constraint(x_ref_t)
                gradient_z = self.C.T @ gradient_x
                
                # Update row in constraint matrix
                col_start = t * self.nz
                col_end = (t + 1) * self.nz
                
                # Convert to lil format for efficient update
                self._osqp_A = self._osqp_A.tolil()
                self._osqp_A[row_idx, col_start:col_end] = gradient_z.reshape(1, -1)
                self._osqp_A = self._osqp_A.tocsc()
                
                row_idx += 1

    def construct_controller(self, z_init, u_init, x_ref):
        """
        Initialize NMPC controller
        """
        z0 = z_init[0, :]
        self.z_init = z_init
        self.u_init = u_init
        self.x_init = self.C @ z_init.T
        self.u_init_flat = self.u_init.flatten()
        self.x_init_flat = self.x_init.flatten(order='F')
        self.warm_start = np.zeros(self.nz*(self.N+1) + self.nu*self.N)

        A_lst = [np.eye(self.nz) for _ in range(self.N)]
        B_lst = [np.zeros((self.nz, self.nu)) for _ in range(self.N)]
        r_lst = [np.zeros(self.nz) for _ in range(self.N)]
        self.r_vec = np.array(r_lst).flatten()

        self.construct_objective_(x_ref)
        self.construct_constraint_vecs_(z0)
        self.construct_constraint_matrix_(A_lst, B_lst)
        self.construct_constraint_matrix_data_(A_lst, B_lst)

        # Create OSQP object
        self.prob = osqp.OSQP()
        self.prob.setup(P=self._osqp_P, q=self._osqp_q, A=self._osqp_A, 
                       l=self._osqp_l, u=self._osqp_u, verbose=False,
                       **self.solver_settings)

    def check_safety(self, x_traj):
        """
        Check if trajectory satisfies all obstacle constraints
        
        Args:
            x_traj: (nx, N+1) trajectory in observable space
            
        Returns:
            is_safe: bool
            min_distance: minimum distance to any obstacle
            violations: list of violation dictionaries
        """
        violations = []
        min_dist = float('inf')
        
        for t in range(x_traj.shape[1]):
            x_t = x_traj[:, t]
            
            for obs_idx, obs in enumerate(self.obstacle_constraints):
                dist = obs.distance_to(x_t)
                min_dist = min(min_dist, dist)
                
                if obs.is_violated(x_t):
                    violations.append({
                        'time': t,
                        'obstacle': obs_idx,
                        'distance': dist,
                        'violation': obs.total_radius - dist
                    })
        
        is_safe = len(violations) == 0
        return is_safe, min_dist, violations

    def solve_to_convergence(self, xr, u_lqr, z, z_init_0, u_init_0, 
                            max_iter=1, eps=1e-3):
        """
        Solve NMPC to convergence (safety filter mode)
        """
        iter = 0
        self.cur_z = z_init_0
        self.cur_u = u_init_0
        u_prev = np.zeros_like(u_init_0)

        while (iter == 0 or np.linalg.norm(u_prev - self.cur_u) / (np.linalg.norm(u_prev) + 1e-6) > eps) and iter < max_iter:
            t0 = time.time()
            u_prev = self.cur_u.copy()
            self.z_init = self.cur_z.copy()
            self.x_init = (self.C @ self.z_init.T)
            self.u_init = self.cur_u.copy()

            # Update linearization (from dynamics model)
            A_lst, B_lst = self.update_linearization_()

            # Update objective and constraints
            self.update_objective_(xr, u_lqr)
            self.construct_constraint_vecs_(z)
            self.update_constraint_matrix_data_(A_lst, B_lst)
            
            t_prep = time.time() - t0

            # Solve QP
            self.solve_mpc_()
            dz = self.dz_flat.reshape(self.N + 1, self.nz)
            du = self.du_flat.reshape(self.N, self.nu)

            alpha = 1.0
            self.cur_z = self.z_init + alpha * dz
            self.cur_u = self.u_init + alpha * du
            self.u_init_flat = self.u_init_flat + alpha * self.du_flat

            iter += 1
            self.comp_time.append(time.time() - t0)
            self.prep_time.append(t_prep)
            self.qp_time.append(self.comp_time[-1] - t_prep)

        # Safety check
        x_pred = self.C @ self.cur_z.T
        is_safe, min_dist, violations = self.check_safety(x_pred)
        
        if not is_safe:
            self.safety_violations.append(violations)
            print(f"⚠️  Safety filter found {len(violations)} violations in prediction")
        
        self.min_obstacle_distances.append(min_dist)
        
        self.z_N0 = self.cur_z[1, :]
        self.x_N0 = self.C @ self.z_N0.T

    def construct_constraint_matrix_data_(self, A_lst, B_lst):
        """Build constraint matrix data arrays for efficient updates"""
        C_data = [np.atleast_1d(self.C[np.nonzero(self.C[:, i]), i].squeeze()).tolist() 
                  for i in range(self.nz)]

        # State variables
        data = []
        A_inds = []
        start_ind_A = 1
        for t in range(self.N):
            for i in range(self.nz):
                data.append(np.hstack((-np.ones(1), A_lst[t][:, i], np.array(C_data[i]))))
                A_inds.append(np.arange(start_ind_A, start_ind_A + self.nz))
                start_ind_A += self.nz + 1 + len(C_data[i])

        for i in range(self.nz):
            data.append(np.hstack((-np.ones(1), np.array(C_data[i]))))

        # Input variables
        B_inds = []
        start_ind_B = start_ind_A + self.nz + np.nonzero(self.C)[0].size - 1
        for t in range(self.N):
            for i in range(self.nu):
                data.append(np.hstack((B_lst[t][:, i], np.ones(1))))
                B_inds.append(np.arange(start_ind_B, start_ind_B + self.nz))
                start_ind_B += self.nz + 1

        flat_data = []
        for arr in data:
            for d in arr:
                flat_data.append(d)

        self._osqp_A_data = np.array(flat_data)
        self._osqp_A_data_A_inds = np.array(A_inds).flatten().tolist()
        self._osqp_A_data_B_inds = np.array(B_inds).flatten().tolist()

    def update_constraint_matrix_data_(self, A_lst, B_lst):
        """Update constraint matrix efficiently"""
        self._osqp_A_data[self._osqp_A_data_A_inds] = np.hstack(A_lst).flatten(order='F')
        self._osqp_A_data[self._osqp_A_data_B_inds] = np.hstack(B_lst).flatten(order='F')

    def solve_mpc_(self):
        """Solve the MPC QP problem"""
        self.prob.update(q=self._osqp_q, Ax=self._osqp_A_data, 
                        l=self._osqp_l, u=self._osqp_u)
        self.res = self.prob.solve()
        self.dz_flat = self.res.x[:(self.N + 1) * self.nz]
        self.du_flat = self.res.x[(self.N + 1) * self.nz:(self.N + 1) * self.nz + self.nu * self.N]
        
        if self.res.info.status != 'solved':
            raise ValueError('OSQP did not solve the problem!')

    def update_initial_guess_(self):
        """Shift solution for next timestep"""
        z_last = self.cur_z[-1, :]
        u_new = self.cur_u[-1, :]
        z_new = self.dynamics_object.eval_dot(z_last, u_new, None)

        self.z_init[:-1, :] = self.cur_z[1:, :]
        self.z_init[-1, :] = z_new

        self.u_init[:-1, :] = self.cur_u[1:, :]
        self.u_init[-1, :] = u_new
        self.u_init_flat[:-self.nu] = self.u_init_flat[self.nu:]
        self.u_init_flat[-self.nu:] = u_new

        self.x_init = self.C @ self.z_init.T
        self.x_init_flat = self.x_init.flatten(order='F')

    def update_linearization_(self):
        """Get linearization from dynamics model"""
        A_lst, B_lst, r_lst = [], [], []
        for z, z_next, u in zip(self.z_init[:-1, :], self.z_init[1:, :], self.u_init):
            a, b, r = self.dynamics_object.get_linearization(z, z_next, u)
            A_lst.append(a)
            B_lst.append(b)
            r_lst.append(r)

        self.r_vec = np.array(r_lst).flatten()
        return A_lst, B_lst

    def get_state_prediction(self):
        """Get predicted state trajectory"""
        return self.cur_z

    def get_control_prediction(self):
        """Get predicted control trajectory"""
        return self.cur_u


# ============ WRAPPER FOR YOUR EXISTING CODE ============

def constrained_ctrl_filter(controller_nmpc, u_lqr, x_lqr, z0):
    """
    System-independent safety filter wrapper
    
    Args:
        controller_nmpc: NonlinearMPCSafetyFilter instance
        u_lqr: (H, nu) desired control from LQR
        x_lqr: (H, nx) desired trajectory from LQR
        z0: current lifted state
        
    Returns:
        u_safe: (nu,) safe control action
    """
    controller_nmpc.solve_to_convergence(
        x_lqr, u_lqr, z0, 
        controller_nmpc.z_init, 
        controller_nmpc.u_init, 
        max_iter=1, 
        eps=1e-3
    )
    controller_nmpc.update_initial_guess_()
    u_safe = controller_nmpc.cur_u[0, :]
    
    return u_safe
