import os
import math
import random

import pyquaternion
import numpy as np
import casadi as cs
from scipy.interpolate import interp1d
from control_files.koopman_active_mpc_acados import KoopmanMPCInfoFirstOrder, KoopmanMPCInfoFirstOrderExact, KoopmanMPCInfoFirstOrderExactSmooth, KoopmanMPCInfo
from control_files.koopman_mpc_acados_obs_avoid_cbf import KoopmanMPCAcadosCBF, KoopmanActiveMPCWithCBF

# from adapt_drones.controller.mpc.quad_3d import Quadrotor3D


def quaternion_to_euler(q):
    q = pyquaternion.Quaternion(w=q[0], x=q[1], y=q[2], z=q[3])
    yaw, pitch, roll = q.yaw_pitch_roll
    return [roll, pitch, yaw]


def skew_symmetric(v):
    """
    Computes the skew-symmetric matrix of a 3D vector (PAMPC version)

    :param v: 3D numpy vector or CasADi MX
    :return: the corresponding skew-symmetric matrix of v with the same data type as v
    """

    if isinstance(v, np.ndarray):
        return np.array(
            [
                [0, -v[0], -v[1], -v[2]],
                [v[0], 0, v[2], -v[1]],
                [v[1], -v[2], 0, v[0]],
                [v[2], v[1], -v[0], 0],
            ]
        )

    return cs.vertcat(
        cs.horzcat(0, -v[0], -v[1], -v[2]),
        cs.horzcat(v[0], 0, v[2], -v[1]),
        cs.horzcat(v[1], -v[2], 0, v[0]),
        cs.horzcat(v[2], v[1], -v[0], 0),
    )


def v_dot_q(v, q):
    rot_mat = q_to_rot_mat(q)
    if isinstance(q, np.ndarray):
        return rot_mat.dot(v)

    return cs.mtimes(rot_mat, v)


def q_to_rot_mat(q):
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    if isinstance(q, np.ndarray):
        rot_mat = np.array(
            [
                [
                    1 - 2 * (qy**2 + qz**2),
                    2 * (qx * qy - qw * qz),
                    2 * (qx * qz + qw * qy),
                ],
                [
                    2 * (qx * qy + qw * qz),
                    1 - 2 * (qx**2 + qz**2),
                    2 * (qy * qz - qw * qx),
                ],
                [
                    2 * (qx * qz - qw * qy),
                    2 * (qy * qz + qw * qx),
                    1 - 2 * (qx**2 + qy**2),
                ],
            ]
        )

    else:
        rot_mat = cs.vertcat(
            cs.horzcat(
                1 - 2 * (qy**2 + qz**2),
                2 * (qx * qy - qw * qz),
                2 * (qx * qz + qw * qy),
            ),
            cs.horzcat(
                2 * (qx * qy + qw * qz),
                1 - 2 * (qx**2 + qz**2),
                2 * (qy * qz - qw * qx),
            ),
            cs.horzcat(
                2 * (qx * qz - qw * qy),
                2 * (qy * qz + qw * qx),
                1 - 2 * (qx**2 + qy**2),
            ),
        )

    return rot_mat


def unit_quat(q):
    """
    Normalizes a quaternion to be unit modulus.
    :param q: 4-dimensional numpy array or CasADi object
    :return: the unit quaternion in the same data format as the original one
    """

    if isinstance(q, np.ndarray):
        # if (q == np.zeros(4)).all():
        #     q = np.array([1, 0, 0, 0])
        q_norm = np.sqrt(np.sum(q**2))
    else:
        q_norm = cs.sqrt(cs.sumsqr(q))
    return 1 / q_norm * q


def quaternion_inverse(q):
    w, x, y, z = q[0], q[1], q[2], q[3]

    if isinstance(q, np.ndarray):
        return np.array([w, -x, -y, -z])
    else:
        return cs.vertcat(w, -x, -y, -z)


def safe_mkdir_recursive(directory, overwrite=False):
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as exc:
            if exc.errno == errno.EEXIST and os.path.isdir(directory):
                pass
            else:
                raise
    else:
        if overwrite:
            try:
                shutil.rmtree(directory)
            except:
                print("Error while removing directory: {0}".format(directory))


def discretize_dynamics_and_cost(
    t_horizon, n_points, m_steps_per_point, x, u, dynamics_f, cost_f, ind
):
    """
    Integrates the symbolic dynamics and cost equations until the time horizon using a RK4 method.
    :param t_horizon: time horizon in seconds
    :param n_points: number of control input points until time horizon
    :param m_steps_per_point: number of integrations steps per control input
    :param x: 4-element list with symbolic vectors for position (3D), angle (4D), velocity (3D) and rate (3D)
    :param u: 4-element symbolic vector for control input
    :param dynamics_f: symbolic dynamics function written in CasADi symbolic syntax.
    :param cost_f: symbolic cost function written in CasADi symbolic syntax. If None, then cost 0 is returned.
    :param ind: Only used for trajectory tracking. Index of cost function to use.
    :return: a symbolic function that computes the dynamics integration and the cost function at n_control_inputs
    points until the time horizon given an initial state and
    """

    if isinstance(cost_f, list):
        # Select the list of cost functions
        cost_f = cost_f[ind * m_steps_per_point : (ind + 1) * m_steps_per_point]
    else:
        cost_f = [cost_f]

    # Fixed step Runge-Kutta 4 integrator
    dt = t_horizon / n_points / m_steps_per_point
    x0 = x
    q = 0

    for j in range(m_steps_per_point):
        k1 = dynamics_f(x=x, u=u)["x_dot"]
        k2 = dynamics_f(x=x + dt / 2 * k1, u=u)["x_dot"]
        k3 = dynamics_f(x=x + dt / 2 * k2, u=u)["x_dot"]
        k4 = dynamics_f(x=x + dt * k3, u=u)["x_dot"]
        x_out = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        x = x_out

        if cost_f and cost_f[j] is not None:
            q = q + cost_f[j](x=x, u=u)["q"]

    return cs.Function("F", [x0, u], [x, q], ["x0", "p"], ["xf", "qf"])


def simulate_plant(
    quad,
    wopt,
    simulation_dt,
    simulate_func,
    t_horizon=None,
    dt_vec=None,
    progress_bar=False,
):
    # Default_parameters
    if t_horizon is None and dt_vec is None:
        raise ValueError("At least the t_horizon or dt should be provided")

    if t_horizon is None:
        t_horizon = np.sum(dt_vec)

    state_safe = quad.get_state(quaternion=True, stacked=True)

    # Compute true simulated trajectory
    total_sim_time = t_horizon
    sim_traj = []

    if dt_vec is None:
        change_control_input = np.arange(0, t_horizon, t_horizon / (w_opt.shape[0]))[1:]
        first_dt = t_horizon / w_opt.shape[0]
        sim_traj.append(quad.get_state(quaternion=True, stacked=True))
    else:
        change_control_input = np.cumsum(dt_vec)
        first_dt = dt_vec[0]

    t_start_ep = 1e-6
    int_range = (
        tqdm(np.arange(t_start_ep, total_sim_time, simulation_dt))
        if progress_bar
        else np.arange(t_start_ep, total_sim_time, simulation_dt)
    )

    current_ind = 0
    past_ind = 0
    for t_elapsed in int_range:
        ref_u = w_opt[current_ind, :].T
        simulate_func(ref_u)
        if t_elapsed + simulation_dt >= first_dt:
            current_ind = (
                np.argwhere(change_control_input <= t_elapsed + simulation_dt)[-1, 0]
                + 1
            )
            if past_ind != current_ind:
                sim_traj.append(quad.get_state(quaternion=True, stacked=True))
                past_ind = current_ind

    if dt_vec is None:
        sim_traj.append(quad.get_state(quaternion=True, stacked=True))
    sim_traj = np.squeeze(sim_traj)

    quad.set_state(state_safe)

    return sim_traj


def separate_variables(traj):
    """
    Reshapes a trajectory into expected format.

    :param traj: N x 13 array representing the reference trajectory
    :return: A list with the components: Nx3 position trajectory array, Nx4 quaternion trajectory array, Nx3 velocity
    trajectory array, Nx3 body rate trajectory array
    """

    p_traj = traj[:, :3]
    a_traj = traj[:, 3:7]
    v_traj = traj[:, 7:10]
    r_traj = traj[:, 10:]
    return [p_traj, a_traj, v_traj, r_traj]


def get_reference_chunk(
    reference_traj, reference_u, current_idx, n_mpc_nodes, reference_over_sampling
):
    """
    Extracts the reference states and controls for the current MPC optimization given the over-sampled counterparts.

    :param reference_traj: The reference trajectory, which has been finely over-sampled by a factor of
    reference_over_sampling. It should be a vector of shape (Nx13), where N is the length of the trajectory in samples.
    :param reference_u: The reference controls, following the same requirements as reference_traj. Should be a vector
    of shape (Nx4).
    :param current_idx: Current index of the trajectory tracking. Should be an integer number between 0 and N-1.
    :param n_mpc_nodes: Number of MPC nodes considered in the optimization.
    :param reference_over_sampling: The over-sampling factor of the reference trajectories. Should be a positive
    integer.
    :return: Returns the chunks of reference selected for the current MPC iteration. Two numpy arrays will be returned:
        - An ((N+1)x13) array, corresponding to the reference trajectory. The first row is the state of current_idx.
        - An (Nx4) array, corresponding to the reference controls.
    """

    # Dense references
    ref_traj_chunk = reference_traj[
        current_idx : current_idx + (n_mpc_nodes + 1) * reference_over_sampling, :
    ]
    ref_u_chunk = reference_u[
        current_idx : current_idx + n_mpc_nodes * reference_over_sampling, :
    ]

    # Indices for down-sampling the reference to number of MPC nodes
    downsample_ref_ind = np.arange(
        0,
        min(reference_over_sampling * (n_mpc_nodes + 1), ref_traj_chunk.shape[0]),
        reference_over_sampling,
        dtype=int,
    )

    ref_traj_chunk = ref_traj_chunk[downsample_ref_ind, :]
    ref_u_chunk = ref_u_chunk[
        downsample_ref_ind[: max(len(downsample_ref_ind) - 1, 1)], :
    ]

    return ref_traj_chunk, ref_u_chunk


def get_reference_trajectory(eval_npz, idx, control_dt):
    """
    Gives the position and velocity reference as accurate.
    Orientation and Angular velocity are set to zero.
    Control reference is also set to 0.
    """

    eval_traj = eval_npz[idx]
    rows_not_nan = sum(~np.isnan(eval_traj[:, 1]))
    eval_traj = eval_traj[:rows_not_nan]

    trajectory_dt = eval_traj[1, 0] - eval_traj[0, 0]
    T = eval_traj[-1, 0]

    resampled_dt = control_dt
    resampled_t = np.arange(0, T, resampled_dt)

    interp = interp1d(eval_traj[:, 0], eval_traj[:, 1:], axis=0)
    resampled_traj = interp(resampled_t)
    resampled_traj = np.hstack((resampled_t.reshape(-1, 1), resampled_traj))

    assert resampled_traj.shape[1] == eval_traj.shape[1]
    # print("Resampled trajectory shape:", resampled_traj.shape)

    # Position, Quaternion, Velocity, Angular Velocity
    reference_trajectory = np.zeros((resampled_traj.shape[0], 13))
    reference_trajectory[:] = np.nan

    reference_inputs = np.zeros((resampled_traj.shape[0], 4))

    # position
    reference_trajectory[:, 0:3] = resampled_traj[:, 1:4]
    reference_trajectory[:, 3:7] = resampled_traj[:, 7:11]
    reference_trajectory[:, 7:10] = resampled_traj[:, 4:7]
    reference_trajectory[:, 10:] = resampled_traj[:, 11:]

    # print(reference_trajectory[10:12,3:7])
    reference_timestamps = resampled_t

    return reference_trajectory, reference_inputs, reference_timestamps


def fluid_force_model(mass, inertia, wind, pos, rot, vel, rho, beta):

    factor = 3 / (2 * mass)

    r_x = np.sqrt(factor * (inertia[1] + inertia[2] - inertia[0]))
    r_y = np.sqrt(factor * (inertia[2] + inertia[0] - inertia[1]))
    r_z = np.sqrt(factor * (inertia[0] + inertia[1] - inertia[2]))

    # check if the radii are real numbers
    assert np.all(np.isreal([r_x, r_y, r_z]))
    r = np.array([r_x, r_y, r_z])

    local_vel = object_velocity(pos, rot, vel)

    wind6 = np.zeros(6)
    wind6[3:] = wind
    local_wind = transform_spatial(wind6, 0, pos, pos, rot)
    # print(local_wind)

    local_vel[3:] -= local_wind[3:]

    wind_force = np.zeros(3)
    wind_torque = np.zeros(3)

    # viscous force

    r_eq = np.sum(r) / 3
    wind_force += -6 * beta * np.pi * r_eq * local_vel[3:]
    wind_torque += -8 * beta * np.pi * r_eq**3 * local_vel[:3]

    # drag force
    prod_r = np.prod(r)
    wind_force += -2 * rho * (prod_r / r) * np.abs(local_vel[3:]) * local_vel[3:]
    sum_r_4 = np.sum(r**4)
    wind_torque += (
        (-1 / 2) * rho * r * (sum_r_4 - r**4) * np.abs(local_vel[:3]) * local_vel[:3]
    )

    force_world = np.dot(rot, wind_force)
    torque_world = np.dot(rot, wind_torque)

    force_torque_world = np.concatenate([force_world, torque_world])

    return force_torque_world


###=========== ROTATION UTILS THAT ARE DIRECT TRANSLATION OF MUJOCO CODE TO AID IN THE MPC IMPLEMENTATION ===========###


# equivalent to mju_transformSpatial
def transform_spatial(vec, flg_force, newpos, oldpos, rotnew2old=None):
    # Create output and intermediate arrays
    res = np.zeros(6)
    cros = np.zeros(3)
    dif = np.zeros(3)
    tran = np.copy(vec)

    # Compute difference between newpos and oldpos
    dif = newpos - oldpos

    # Apply translation
    if flg_force:
        # Cross product of dif and vec[3:6]
        cros = np.cross(dif, vec[3:6])
        tran[0:3] = vec[0:3] - cros
    else:
        # Cross product of dif and vec[0:3]
        cros = np.cross(dif, vec[0:3])
        tran[3:6] = vec[3:6] - cros

    # Apply rotation if provided
    if rotnew2old is not None:
        # Apply rotation to angular part (first 3 elements) and linear part (next 3 elements)
        res[0:3] = np.dot(rotnew2old.T, tran[0:3])
        res[3:6] = np.dot(rotnew2old.T, tran[3:6])
    else:
        # If no rotation is provided, just copy the translated vector
        res = np.copy(tran)

    return res


# equivalent to mj_object velocity only for the types and condition we care about
def object_velocity(pos, rot, vel):

    return transform_spatial(vel, 0, pos, pos, rot)



###############################################################################################################
###############################################################################################################
#######################      ACTIVE LEARNINGS UTILS                     #######################################
###############################################################################################################
################################################################################################################


class CostMonitor:
    """
    Monitor and analyze costs during MPC execution
    
    Automatically detects whether using quadratic or first-order formulation
    """
    
    def __init__(self, controller):
        """
        Initialize cost monitor
        
        Parameters:
        -----------
        controller : KoopmanMPCInfo or KoopmanMPCInfoFirstOrder
            The MPC controller instance
        """
        self.controller = controller
        
        self.is_first_order = not isinstance(controller, KoopmanMPCInfo)
        # Storage for costs
        self.tracking_costs = []
        self.info_costs = []
        self.total_costs = []
        self.stage_costs = []  # List of arrays, one per time step
        
        # Storage for cost components
        self.state_errors = []
        self.control_efforts = []
        self.info_gains = []
        
        # Gramian metrics (computed differently for each formulation)
        self.gramian_conds = []
        self.gramian_traces = []
        
    def compute_stage_cost(self, z, u, x_ref, info_param):
        """
        Compute the stage cost for a single (z, u) pair
        
        Works with BOTH formulations!
        
        Parameters:
        -----------
        z : np.ndarray
            Lifted state
        u : np.ndarray
            Control input
        x_ref : np.ndarray
            Reference state
        info_param : np.ndarray
            Either G_inv matrix (flattened) or gradient vector w
            
        Returns:
        --------
        tracking_cost : float
        info_cost : float
        total_cost : float
        state_cost : float
        control_cost : float
        """
        # Physical state
        x = self.controller.C @ z
        
        # State error
        e_x = x - x_ref
        
        # Tracking cost components
        state_cost = e_x.T @ self.controller.Q @ e_x
        control_cost = u.T @ self.controller.R @ u
        tracking_cost = state_cost + control_cost
        
        # Information cost - depends on formulation
        v = np.concatenate([z, u])
        
        if self.is_first_order:
            # First-order: -β·w^T·v (LINEAR)
            w = info_param  # This is a vector
            info_cost = -self.controller.beta * np.dot(w, v)
            info_gain = np.dot(w, v)  # Linear gain measure
        else:
            # Quadratic: -β·v^T·G_inv·v (QUADRATIC)
            G_inv = info_param.reshape(self.controller.nv, self.controller.nv)
            info_cost = -self.controller.beta * (v.T @ G_inv @ v)
            info_gain = v.T @ G_inv @ v  # Quadratic gain measure
        
        # Total stage cost
        total_cost = tracking_cost + info_cost
        
        return float(tracking_cost), float(info_cost), float(total_cost), float(state_cost), float(control_cost), float(info_gain)
    
    def record_step(self, z, u, x_ref, info_param_list, Z_horizon=None, U_horizon=None):
        """
        Record costs for current time step
        
        Parameters:
        -----------
        z : np.ndarray
            Current lifted state
        u : np.ndarray
            Applied control
        x_ref : np.ndarray
            Current reference
        info_param_list : list of np.ndarray
            Either list of G_inv matrices (quadratic) or gradient vectors (first-order)
        Z_horizon : np.ndarray, optional
            Predicted state trajectory (N+1, nz)
        U_horizon : np.ndarray, optional
            Predicted control trajectory (N, nu)
        """
        # Current stage cost
        info_param_current = info_param_list[0]
        tracking, info, total, state, control, info_gain = self.compute_stage_cost(
            z, u, x_ref, info_param_current
        )
        
        self.tracking_costs.append(tracking)
        self.info_costs.append(info)
        self.total_costs.append(total)
        self.info_gains.append(info_gain)
        
        # Store components
        x = self.controller.C @ z
        e_x = x - x_ref
        self.state_errors.append(np.linalg.norm(e_x))
        self.control_efforts.append(np.linalg.norm(u))
        
        # Gramian metrics - compute differently for each formulation
        if self.is_first_order:
            # For first-order, we don't have G_inv directly
            # We can reconstruct G from historical data if needed,
            # or just track gradient norm
            w = info_param_current
            grad_norm = np.linalg.norm(w)
            self.gramian_conds.append(grad_norm)  # Use gradient norm as proxy
            self.gramian_traces.append(np.dot(w, w))  # Gradient energy
        else:
            # For quadratic, we have full G_inv
            G_inv = info_param_current.reshape(self.controller.nv, self.controller.nv)
            try:
                G = np.linalg.pinv(G_inv)
                self.gramian_conds.append(np.linalg.cond(G))
                self.gramian_traces.append(np.trace(G))
            except:
                self.gramian_conds.append(np.nan)
                self.gramian_traces.append(np.nan)
        
        # If horizon is provided, compute predicted costs
        if Z_horizon is not None and U_horizon is not None:
            horizon_costs = []
            for k in range(len(U_horizon)):
                info_param_k = info_param_list[k]
                track_k, info_k, total_k, _, _, _ = self.compute_stage_cost(
                    Z_horizon[k], U_horizon[k], x_ref, info_param_k
                )
                horizon_costs.append({
                    'tracking': track_k,
                    'info': info_k,
                    'total': total_k
                })
            self.stage_costs.append(horizon_costs)
    
    def print_current_costs(self, step, detailed=False):
        """
        Print current cost information
        
        Parameters:
        -----------
        step : int
            Current time step
        detailed : bool
            If True, print detailed breakdown
        """
        if len(self.total_costs) == 0:
            print("No costs recorded yet")
            return
        
        idx = -1  # Most recent
        
        formulation = "First-Order Linear" if self.is_first_order else "Quadratic"
        
        print(f"\n{'='*80}")
        print(f"COST BREAKDOWN - Step {step} ({formulation} Formulation)")
        print(f"{'='*80}")
        print(f"Tracking Cost:     {self.tracking_costs[idx]:12.6f}")
        print(f"Information Cost:  {self.info_costs[idx]:12.6f}")
        print(f"Total Stage Cost:  {self.total_costs[idx]:12.6f}")
        
        if detailed:
            print(f"\nComponents:")
            print(f"  State Error Norm:    {self.state_errors[idx]:12.6f}")
            print(f"  Control Effort Norm: {self.control_efforts[idx]:12.6f}")
            if self.is_first_order:
                print(f"  Information Gain (w^T v): {self.info_gains[idx]:12.6f}")
            else:
                print(f"  Information Gain (v^T G^{{-1}} v): {self.info_gains[idx]:12.6f}")
            
            print(f"\nInformation Metrics:")
            if self.is_first_order:
                print(f"  Gradient Norm:       {self.gramian_conds[idx]:12.6f}")
                print(f"  Gradient Energy:     {self.gramian_traces[idx]:12.6f}")
            else:
                print(f"  Gramian Cond Number: {self.gramian_conds[idx]:12.2e}")
                print(f"  Gramian Trace:       {self.gramian_traces[idx]:12.6f}")
        
        print(f"{'='*80}\n")
    
    def print_summary_statistics(self):
        """
        Print summary statistics of all costs
        """
        if len(self.total_costs) == 0:
            print("No costs recorded yet")
            return
        
        formulation = "First-Order Linear" if self.is_first_order else "Quadratic"
        
        print(f"\n{'='*80}")
        print(f"COST SUMMARY STATISTICS ({formulation} Formulation)")
        print(f"{'='*80}")
        
        print(f"\nTracking Cost:")
        print(f"  Mean:   {np.mean(self.tracking_costs):12.6f}")
        print(f"  Std:    {np.std(self.tracking_costs):12.6f}")
        print(f"  Min:    {np.min(self.tracking_costs):12.6f}")
        print(f"  Max:    {np.max(self.tracking_costs):12.6f}")
        print(f"  Total:  {np.sum(self.tracking_costs):12.6f}")
        
        print(f"\nInformation Cost:")
        print(f"  Mean:   {np.mean(self.info_costs):12.6f}")
        print(f"  Std:    {np.std(self.info_costs):12.6f}")
        print(f"  Min:    {np.min(self.info_costs):12.6f}")
        print(f"  Max:    {np.max(self.info_costs):12.6f}")
        print(f"  Total:  {np.sum(self.info_costs):12.6f}")
        
        print(f"\nTotal Cost:")
        print(f"  Mean:   {np.mean(self.total_costs):12.6f}")
        print(f"  Std:    {np.std(self.total_costs):12.6f}")
        print(f"  Min:    {np.min(self.total_costs):12.6f}")
        print(f"  Max:    {np.max(self.total_costs):12.6f}")
        print(f"  Total:  {np.sum(self.total_costs):12.6f}")
        
        print(f"\nInformation Gain:")
        print(f"  Mean:   {np.mean(self.info_gains):12.6f}")
        print(f"  Std:    {np.std(self.info_gains):12.6f}")
        
        if self.is_first_order:
            print(f"\nGradient Metrics:")
            print(f"  Mean Norm:   {np.mean(self.gramian_conds):12.6f}")
            print(f"  Max Norm:    {np.max(self.gramian_conds):12.6f}")
            print(f"  Mean Energy: {np.mean(self.gramian_traces):12.6f}")
        else:
            print(f"\nGramian Condition Number:")
            valid_conds = [c for c in self.gramian_conds if not np.isnan(c)]
            if valid_conds:
                print(f"  Mean:   {np.mean(valid_conds):12.2e}")
                print(f"  Max:    {np.max(valid_conds):12.2e}")
        
        # Cost ratio
        if np.mean(self.tracking_costs) > 0:
            ratio = np.abs(np.mean(self.info_costs)) / np.mean(self.tracking_costs)
            print(f"\nInfo/Tracking Ratio: {ratio:.4f}")
            print(f"  (Shows relative importance of information term)")
        
        print(f"{'='*80}\n")
    
    def plot_costs(self, save_path=None, show_horizon=False):
        """
        Plot cost evolution over time
        
        Parameters:
        -----------
        save_path : str, optional
            Path to save figure
        show_horizon : bool
            If True, show predicted horizon costs (if available)
        """
        if len(self.total_costs) == 0:
            print("No costs to plot")
            return
        
        formulation = "First-Order" if self.is_first_order else "Quadratic"
        
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        
        steps = np.arange(len(self.total_costs))
        
        # Row 1: Main costs
        axes[0, 0].plot(steps, self.tracking_costs, label='Tracking', linewidth=2)
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Cost')
        axes[0, 0].set_title(f'Tracking Cost ({formulation})')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        axes[0, 1].plot(steps, self.info_costs, label='Information', color='orange', linewidth=2)
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Cost')
        axes[0, 1].set_title(f'Information Cost ({formulation})')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Row 2: Combined and components
        axes[1, 0].plot(steps, self.total_costs, label='Total', color='purple', linewidth=2)
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Cost')
        axes[1, 0].set_title('Total Stage Cost')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        axes[1, 1].plot(steps, self.state_errors, label='State Error', linewidth=2)
        axes[1, 1].plot(steps, self.control_efforts, label='Control Effort', linewidth=2)
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('Norm')
        axes[1, 1].set_title('Error and Control Norms')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        # Row 3: Information metrics
        axes[2, 0].plot(steps, self.info_gains, color='green', linewidth=2)
        axes[2, 0].set_xlabel('Time Step')
        axes[2, 0].set_ylabel('Information Gain')
        if self.is_first_order:
            axes[2, 0].set_title('Information Gain (w^T v)')
        else:
            axes[2, 0].set_title('Information Gain (v^T G^{-1} v)')
        axes[2, 0].grid(True, alpha=0.3)
        
        if self.is_first_order:
            axes[2, 1].plot(steps, self.gramian_conds, color='red', linewidth=2)
            axes[2, 1].set_xlabel('Time Step')
            axes[2, 1].set_ylabel('Gradient Norm')
            axes[2, 1].set_title('Information Gradient Norm ||w||')
        else:
            axes[2, 1].semilogy(steps, self.gramian_conds, color='red', linewidth=2)
            axes[2, 1].set_xlabel('Time Step')
            axes[2, 1].set_ylabel('Condition Number')
            axes[2, 1].set_title('Gramian Condition Number')
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Cost plot saved to {save_path}")
        
        plt.show()
    
    def plot_cost_comparison(self, save_path=None):
        """
        Plot stacked/comparison view of costs
        """
        if len(self.total_costs) == 0:
            print("No costs to plot")
            return
        
        formulation = "First-Order" if self.is_first_order else "Quadratic"
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        steps = np.arange(len(self.total_costs))
        
        # Stacked area plot
        axes[0].fill_between(steps, 0, self.tracking_costs, 
                            label='Tracking', alpha=0.7)
        axes[0].fill_between(steps, np.array(self.tracking_costs), 
                            np.array(self.tracking_costs) + np.array(self.info_costs),
                            label='Information', alpha=0.7)
        axes[0].set_xlabel('Time Step')
        axes[0].set_ylabel('Cost')
        axes[0].set_title(f'Stacked Cost Components ({formulation})')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Ratio plot
        tracking_array = np.array(self.tracking_costs)
        info_array = np.abs(np.array(self.info_costs))
        
        # Avoid division by zero
        ratio = np.divide(info_array, tracking_array, 
                         out=np.zeros_like(info_array), 
                         where=tracking_array!=0)
        
        axes[1].plot(steps, ratio, linewidth=2)
        axes[1].axhline(y=1.0, color='r', linestyle='--', label='Equal importance')
        axes[1].set_xlabel('Time Step')
        axes[1].set_ylabel('Ratio')
        axes[1].set_title('Information/Tracking Cost Ratio')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Comparison plot saved to {save_path}")
        
        plt.show()
    
    def export_to_csv(self, filename='costs.csv'):
        """
        Export cost data to CSV file
        """
        import csv
        
        metric1_name = 'gradient_norm' if self.is_first_order else 'gramian_cond'
        metric2_name = 'gradient_energy' if self.is_first_order else 'gramian_trace'
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'step', 'tracking_cost', 'info_cost', 'total_cost',
                'state_error', 'control_effort', 'info_gain',
                metric1_name, metric2_name
            ])
            
            for i in range(len(self.total_costs)):
                writer.writerow([
                    i,
                    self.tracking_costs[i],
                    self.info_costs[i],
                    self.total_costs[i],
                    self.state_errors[i],
                    self.control_efforts[i],
                    self.info_gains[i],
                    self.gramian_conds[i],
                    self.gramian_traces[i]
                ])
        
        print(f"Cost data exported to {filename}")



"""
Additional debugging utilities for Koopman Active MPC
"""
import numpy as np
import matplotlib.pyplot as plt


def check_solver_health(controller, Z_obs, U_obs, del_A, del_B, z_current):
    """
    Comprehensive health check for the MPC solver
    
    Parameters:
    -----------
    controller : KoopmanMPCInfo
    Z_obs, U_obs : np.ndarray
        Observation data
    del_A, del_B : np.ndarray
        Model adaptation matrices
    z_current : np.ndarray
        Current lifted state
    """
    print("\n" + "="*80)
    print("SOLVER HEALTH CHECK")
    print("="*80)
    
    # 1. Check model adaptation
    print("\n1. MODEL ADAPTATION:")
    print(f"   del_A norm: {np.linalg.norm(del_A):.6f}")
    print(f"   del_B norm: {np.linalg.norm(del_B):.6f}")
    print(f"   del_A max: {np.max(np.abs(del_A)):.6f}")
    print(f"   del_B max: {np.max(np.abs(del_B)):.6f}")
    
    A_adapted = controller.A + del_A
    B_adapted = controller.B + del_B
    
    # Check stability of adapted dynamics
    eig_A = np.linalg.eigvals(A_adapted)
    max_eig_A = np.max(np.abs(eig_A))
    print(f"   Adapted A max eigenvalue: {max_eig_A:.6f}")
    if max_eig_A >= 1.0:
        print("   ⚠️  WARNING: Adapted dynamics may be unstable!")
    
    # 2. Check Gramian conditioning
    if Z_obs is not None and U_obs is not None:
        print("\n2. GRAMIAN CONDITIONING:")
        V_obs = np.vstack([Z_obs.T, U_obs.T])
        G = V_obs.T @ V_obs
        
        eig_G = np.linalg.eigvals(G)
        cond_G = np.linalg.cond(G)
        rank_G = np.linalg.matrix_rank(G)
        
        print(f"   Gramian condition number: {cond_G:.2e}")
        print(f"   Gramian rank: {rank_G}/{G.shape[0]}")
        print(f"   Gramian min eigenvalue: {np.min(eig_G):.2e}")
        print(f"   Gramian max eigenvalue: {np.max(eig_G):.2e}")
        
        if cond_G > 1e8:
            print("   ⚠️  WARNING: Gramian is poorly conditioned!")
        if rank_G < G.shape[0]:
            print("   ⚠️  WARNING: Gramian is rank deficient!")
    
    # 3. Check current state
    print("\n3. CURRENT STATE:")
    print(f"   z norm: {np.linalg.norm(z_current):.6f}")
    print(f"   z max: {np.max(np.abs(z_current)):.6f}")
    x_current = controller.C @ z_current
    print(f"   x norm: {np.linalg.norm(x_current):.6f}")
    print(f"   x: {x_current}")
    
    # Check if state is within bounds
    x_in_bounds = np.all(x_current >= controller.x_min) and np.all(x_current <= controller.x_max)
    print(f"   State in bounds: {x_in_bounds}")
    if not x_in_bounds:
        violations = []
        for i in range(len(x_current)):
            if x_current[i] < controller.x_min[i]:
                violations.append(f"x[{i}] = {x_current[i]:.4f} < {controller.x_min[i]:.4f}")
            elif x_current[i] > controller.x_max[i]:
                violations.append(f"x[{i}] = {x_current[i]:.4f} > {controller.x_max[i]:.4f}")
        print("   ⚠️  CONSTRAINT VIOLATIONS:")
        for v in violations:
            print(f"      {v}")
    
    # 4. Check cost matrices
    print("\n4. COST MATRICES:")
    print(f"   Q condition number: {np.linalg.cond(controller.Q):.2e}")
    print(f"   QN condition number: {np.linalg.cond(controller.QN):.2e}")
    print(f"   R condition number: {np.linalg.cond(controller.R):.2e}")
    print(f"   beta (info weight): {controller.beta}")
    
    print("="*80 + "\n")


def plot_solver_diagnostics(controller, save_path=None):
    """
    Plot solver performance over time
    """
    if len(controller.solve_statuses) == 0:
        print("No solve data available")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Solve times
    axes[0, 0].plot(controller.solve_times)
    axes[0, 0].set_xlabel('MPC Step')
    axes[0, 0].set_ylabel('Solve Time (s)')
    axes[0, 0].set_title('Solver Time per Step')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Solve status
    statuses = np.array(controller.solve_statuses)
    axes[0, 1].plot(statuses, 'o', markersize=2)
    axes[0, 1].set_xlabel('MPC Step')
    axes[0, 1].set_ylabel('Status Code')
    axes[0, 1].set_title('Solver Status (0=success, 2=max_iter)')
    axes[0, 1].set_ylim([-0.5, max(statuses) + 0.5])
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative statistics
    success_rate = np.cumsum(statuses == 0) / np.arange(1, len(statuses) + 1)
    axes[1, 0].plot(success_rate * 100)
    axes[1, 0].set_xlabel('MPC Step')
    axes[1, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].set_title('Cumulative Success Rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Histogram of solve times
    axes[1, 1].hist(controller.solve_times, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(np.mean(controller.solve_times), color='r', 
                       linestyle='--', label=f'Mean: {np.mean(controller.solve_times):.4f}s')
    axes[1, 1].set_xlabel('Solve Time (s)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Solve Time Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Diagnostics plot saved to {save_path}")
    
    plt.show()


def suggest_solver_fixes(controller):
    """
    Analyze solver performance and suggest fixes
    """
    if len(controller.solve_statuses) == 0:
        print("No solve data available for analysis")
        return
    
    print("\n" + "="*80)
    print("SOLVER TUNING SUGGESTIONS")
    print("="*80)
    
    statuses = np.array(controller.solve_statuses)
    times = np.array(controller.solve_times)
    
    success_rate = np.mean(statuses == 0)
    max_iter_rate = np.mean(statuses == 2)
    fail_rate = np.mean((statuses != 0) & (statuses != 2))
    
    print(f"\nPerformance Summary:")
    print(f"  Success rate: {success_rate*100:.1f}%")
    print(f"  Max iter rate: {max_iter_rate*100:.1f}%")
    print(f"  Failure rate: {fail_rate*100:.1f}%")
    print(f"  Avg solve time: {np.mean(times):.4f}s")
    
    print("\nRecommendations:")
    
    if success_rate < 0.8:
        print("\n⚠️  LOW SUCCESS RATE (<80%):")
        print("  1. Increase epsilon for Gramian regularization")
        print(f"     Current: {controller.epsilon:.2e}, Try: {controller.epsilon*10:.2e}")
        print("  2. Reduce information weight beta")
        print(f"     Current: {controller.beta}, Try: {controller.beta*0.5}")
        print("  3. Increase QP iteration limit")
        print("     Try: qp_solver_iter_max = 300")
    
    if max_iter_rate > 0.3:
        print("\n⚠️  HIGH MAX ITERATION RATE (>30%):")
        print("  1. Relax solver tolerances")
        print("     Try: nlp_solver_tol_* = 1e-3")
        print("  2. Increase max NLP iterations")
        print("     Try: nlp_solver_max_iter = 150")
        print("  3. Increase Levenberg-Marquardt regularization")
        print("     Try: levenberg_marquardt = 1e-1")
    
    if np.mean(times) > 0.1:
        print("\n⚠️  SLOW SOLVE TIMES (>0.1s):")
        print("  1. Reduce horizon length N if possible")
        print(f"     Current: {controller.N_horizon}")
        print("  2. Consider using 'GAUSS_NEWTON' hessian approximation")
        print("  3. Reduce gramian window size")
        print(f"     Current: {controller.gramian_window_size}")
    
    if fail_rate > 0.05:
        print("\n🚨 HIGH FAILURE RATE (>5%) - CRITICAL:")
        print("  1. Check model adaptation bounds")
        print("  2. Verify state constraints are feasible")
        print("  3. Consider warm-starting with previous solution")
        print("  4. Debug specific failure cases with check_solver_health()")
    
    print("="*80 + "\n")



##########################################################################################################################
######################## Utilities for Bound Tightening #################################################################
#########################################################################################################################

def collect_test_residuals(test_Z, test_U, A, B):
    """
    Collect prediction residuals d_k = z_{k+1} - (A z_k + B u_k).
 
    Handles both:
      single trajectory : test_Z (T+1, nz), test_U (T, nu)
      multi trajectory  : test_Z (N, T+1, nz), test_U (N, T, nu)
 
    Returns
    -------
    residuals : (T_total, nz) array
    """
    if test_Z.ndim == 3:
        all_residuals = []
        for i in range(test_Z.shape[0]):
            for k in range(test_U.shape[1]):
                z_pred = A @ test_Z[i, k] + B @ test_U[i, k]
                d_k    = test_Z[i, k+1] - z_pred
                all_residuals.append(d_k)
        return np.array(all_residuals)
    else:
        residuals = []
        for k in range(len(test_U)):
            z_pred = A @ test_Z[k] + B @ test_U[k]
            d_k    = test_Z[k+1] - z_pred
            residuals.append(d_k)
        return np.array(residuals)
    

def estimate_v_max(test_Z, test_U):
    """Handles both single and multi trajectory inputs."""
    nz = test_Z.shape[-1]
    nu = test_U.shape[-1]

    if test_Z.ndim == 3:
        Z_flat = test_Z[:, :-1].reshape(-1, nz)  # drop last state to match U length
        U_flat = test_U.reshape(-1, nu)
    else:
        Z_flat = test_Z[:-1]
        U_flat = test_U

    norms = [np.linalg.norm(np.concatenate([Z_flat[k], U_flat[k]]))
             for k in range(len(U_flat))]
    return float(np.max(norms))
 


def estimate_nu(test_Z, test_U, window_size, percentile=95):
    """
    Estimate operator drift nu = ||W*_{k+1} - W*_k||_F.
 
    Correction vs original:
      The original computed ||d_{k+1} - d_k|| which is residual variation,
      NOT operator drift. Residual variation mixes operator drift, regressor
      magnitude changes, and nominal model mismatch.
 
      The correct approach estimates a local operator W*_k over a sliding
      window via least squares, then measures how fast it changes:
          W*_k = Z_{k+1:k+w} @ pinv(V_{k:k+w-1})
          nu   = percentile_k ||W*_{k+1} - W*_k||_F
 
    Parameters
    ----------
    test_Z      : (T+1, nz) or (N, T+1, nz)
    test_U      : (T, nu)   or (N, T, nu)
    window_size : int  -- local window for operator estimation
    percentile  : int  -- which percentile to use (95 recommended)
 
    Returns
    -------
    nu : float
    """
    nz = test_Z.shape[-1]
    nu_u = test_U.shape[-1]
    nv   = nz + nu_u
 
    # Ensure 3D
    if test_Z.ndim == 2:
        test_Z = test_Z[np.newaxis]
        test_U = test_U[np.newaxis]
 
    all_drifts = []
 
    for i in range(test_Z.shape[0]):
        Z_i = test_Z[i]   # (T+1, nz)
        U_i = test_U[i]   # (T, nu)
        T   = len(U_i)
 
        W_prev = None
 
        for k in range(window_size, T - window_size):
            # Local operator estimate at window k
            Z_w    = Z_i[k : k + window_size]         # (w, nz)
            U_w    = U_i[k : k + window_size]         # (w, nu)
            V_w    = np.vstack([Z_w.T, U_w.T])        # (nv, w)
            Z_next = Z_i[k+1 : k + window_size + 1].T # (nz, w)
 
            # Regularised pseudoinverse for numerical stability
            try:
                W_k = Z_next @ np.linalg.pinv(V_w)    # (nz, nv)
            except np.linalg.LinAlgError:
                continue
 
            if W_prev is not None:
                drift = np.linalg.norm(W_k - W_prev, 'fro')
                all_drifts.append(drift)
 
            W_prev = W_k
 
    if len(all_drifts) == 0:
        print("[estimate_nu] No valid windows -- returning 0")
        return 0.0
 
    all_drifts = np.array(all_drifts)
 
    print(f"[estimate_nu] {len(all_drifts)} drift estimates across "
          f"{test_Z.shape[0]} trajectories")
    print(f"  ||W*_{{k+1}} - W*_k||_F: "
          f"mean={all_drifts.mean():.6f}, "
          f"95th={np.percentile(all_drifts, 95):.6f}, "
          f"max={all_drifts.max():.6f}")
 
    return float(np.percentile(all_drifts, percentile))



def estimate_E0_norm(test_Z, test_U, A, B, window, rcond=1e-10):
    """
    Estimate E0 = ||W*_0 - W_hat||_F where W_hat = [A, B].
 
    Unchanged in approach but now:
      - Reports mean / max / percentile instead of just mean
      - Uses rcond in pinv to handle ill-conditioned windows
      - Checks condition number and warns if pseudoinverse is unreliable
 
    Parameters
    ----------
    test_Z  : (T+1, nz) or (N, T+1, nz)
    test_U  : (T, nu)   or (N, T, nu)
    A, B    : nominal Koopman matrices
    window  : int  -- number of steps to use for local least squares
    rcond   : float -- regularisation threshold for pinv
 
    Returns
    -------
    E0_norm : float  -- mean across trajectories (use for delta_ana)
    """
    nz   = test_Z.shape[-1]
    nu_u = test_U.shape[-1]
 
    W_hat = np.hstack([A, B])   # (nz, nv)
 
    # Ensure 3D
    if test_Z.ndim == 2:
        test_Z = test_Z[np.newaxis]
        test_U = test_U[np.newaxis]
 
    norms = []
 
    for i in range(test_Z.shape[0]):
        Z_i = test_Z[i]
        U_i = test_U[i]
 
        V      = np.vstack([Z_i[:window].T, U_i[:window].T])  # (nv, window)
        Z_next = Z_i[1:window+1].T                             # (nz, window)
 
        # Check conditioning
        cond = np.linalg.cond(V)
        if cond > 1e10:
            print(f"  [estimate_E0_norm] trajectory {i}: "
                  f"ill-conditioned V (cond={cond:.2e}), "
                  f"pinv may be unreliable")
 
        W_star = Z_next @ np.linalg.pinv(V, rcond=rcond)
        norms.append(np.linalg.norm(W_star - W_hat, 'fro'))
 
    norms = np.array(norms)
 
    print(f"[estimate_E0_norm] across {len(norms)} trajectories:")
    print(f"  ||E0||_F: mean={norms.mean():.4f}, "
          f"95th={np.percentile(norms, 95):.4f}, "
          f"max={norms.max():.4f}")
 
    return float(norms.mean())
 




"""
estimate_tightening_params.py
==============================
Corrected estimation functions for the analytical CBF tightening parameters.

Summary of corrections vs original:
  - estimate_nu      : now estimates local operator drift ||W*_{k+1} - W*_k||_F
                       NOT residual differences ||d_{k+1} - d_k||
  - estimate_rho     : no trajectory flattening, per-trajectory windows,
                       uses max (deterministic) or high percentile (practical)
  - estimate_E0_norm : kept but now reports mean/max/percentile + checks conditioning
  - collect_test_residuals : unchanged, fine as-is
  - estimate_v_max   : unchanged, fine as-is
"""

import numpy as np


# ---------------------------------------------------------------------------
# Unchanged -- these are correct
# ---------------------------------------------------------------------------

def collect_test_residuals(test_Z, test_U, A, B):
    """
    Collect prediction residuals d_k = z_{k+1} - (A z_k + B u_k).

    Handles both:
      single trajectory : test_Z (T+1, nz), test_U (T, nu)
      multi trajectory  : test_Z (N, T+1, nz), test_U (N, T, nu)

    Returns
    -------
    residuals : (T_total, nz) array
    """
    if test_Z.ndim == 3:
        all_residuals = []
        for i in range(test_Z.shape[0]):
            for k in range(test_U.shape[1]):
                z_pred = A @ test_Z[i, k] + B @ test_U[i, k]
                d_k    = test_Z[i, k+1] - z_pred
                all_residuals.append(d_k)
        return np.array(all_residuals)
    else:
        residuals = []
        for k in range(len(test_U)):
            z_pred = A @ test_Z[k] + B @ test_U[k]
            d_k    = test_Z[k+1] - z_pred
            residuals.append(d_k)
        return np.array(residuals)


def estimate_v_max(test_Z, test_U):
    """
    Estimate v_max = sup_k ||[z_k; u_k]||_2.

    Uses the maximum observed regressor norm over all trajectories.
    Consistent with the theorem since the guarantee must hold for all k.

    Handles both single (T, nz) and multi (N, T, nz) inputs.
    """
    nz = test_Z.shape[-1]
    nu = test_U.shape[-1]

    if test_Z.ndim == 3:
        Z_flat = test_Z[:, :-1].reshape(-1, nz)
        U_flat = test_U.reshape(-1, nu)
    else:
        Z_flat = test_Z[:-1]
        U_flat = test_U

    norms = [np.linalg.norm(np.concatenate([Z_flat[k], U_flat[k]]))
             for k in range(len(U_flat))]
    return float(np.max(norms))


# ---------------------------------------------------------------------------
# Corrected
# ---------------------------------------------------------------------------

def estimate_rho(test_Z, test_U, eta, window_size, mode='max'):
    """
    Estimate contraction rate rho = ||I - eta * G_k||_2.

    Corrections vs original:
      - No trajectory flattening -- windows are computed WITHIN each trajectory
        separately to avoid fake cross-trajectory windows
      - mode='max'        : sup_k ||I - eta*G_k||_2  (valid for deterministic bound)
      - mode='percentile' : 95th percentile            (practical approximation)
      - mode='mean'       : mean                       (NOT valid for theorem, kept
                                                        for comparison only)

    Parameters
    ----------
    test_Z      : (T+1, nz) or (N, T+1, nz)
    test_U      : (T, nu)   or (N, T, nu)
    eta         : float  -- adaptation step size
    window_size : int    -- same window used in the adaptation loop
    mode        : str    -- 'max', 'percentile', or 'mean'

    Returns
    -------
    rho : float
    """
    nz = test_Z.shape[-1]
    nu = test_U.shape[-1]
    nv = nz + nu

    # Ensure 3D for unified processing
    if test_Z.ndim == 2:
        test_Z = test_Z[np.newaxis]   # (1, T+1, nz)
        test_U = test_U[np.newaxis]   # (1, T, nu)

    all_rhos = []

    for i in range(test_Z.shape[0]):
        Z_i = test_Z[i]   # (T+1, nz)
        U_i = test_U[i]   # (T, nu)
        T   = len(U_i)

        # Windows entirely within this trajectory
        for k in range(window_size, T):
            Z_w = Z_i[k - window_size : k]   # (window, nz)
            U_w = U_i[k - window_size : k]   # (window, nu)
            V_w = np.vstack([Z_w.T, U_w.T])  # (nv, window)
            G_k = V_w @ V_w.T                # (nv, nv)
            rho_k = np.linalg.norm(np.eye(nv) - eta * G_k, ord=2)
            all_rhos.append(rho_k)

    all_rhos = np.array(all_rhos)

    print(f"[estimate_rho] {len(all_rhos)} windows across "
          f"{test_Z.shape[0]} trajectories")
    print(f"  rho: mean={all_rhos.mean():.6f}, "
          f"95th={np.percentile(all_rhos, 95):.6f}, "
          f"max={all_rhos.max():.6f}")

    if mode == 'max':
        return float(all_rhos.max())
    elif mode == 'percentile':
        return float(np.percentile(all_rhos, 95))
    else:
        return float(all_rhos.mean())


def estimate_nu(test_Z, test_U, window_size, percentile=95):
    """
    Estimate operator drift nu = ||W*_{k+1} - W*_k||_F.

    Correction vs original:
      The original computed ||d_{k+1} - d_k|| which is residual variation,
      NOT operator drift. Residual variation mixes operator drift, regressor
      magnitude changes, and nominal model mismatch.

      The correct approach estimates a local operator W*_k over a sliding
      window via least squares, then measures how fast it changes:
          W*_k = Z_{k+1:k+w} @ pinv(V_{k:k+w-1})
          nu   = percentile_k ||W*_{k+1} - W*_k||_F

    Parameters
    ----------
    test_Z      : (T+1, nz) or (N, T+1, nz)
    test_U      : (T, nu)   or (N, T, nu)
    window_size : int  -- local window for operator estimation
    percentile  : int  -- which percentile to use (95 recommended)

    Returns
    -------
    nu : float
    """
    nz = test_Z.shape[-1]
    nu_u = test_U.shape[-1]
    nv   = nz + nu_u

    # Ensure 3D
    if test_Z.ndim == 2:
        test_Z = test_Z[np.newaxis]
        test_U = test_U[np.newaxis]

    all_drifts = []

    for i in range(test_Z.shape[0]):
        Z_i = test_Z[i]   # (T+1, nz)
        U_i = test_U[i]   # (T, nu)
        T   = len(U_i)

        W_prev = None

        for k in range(window_size, T - window_size):
            # Local operator estimate at window k
            Z_w    = Z_i[k : k + window_size]         # (w, nz)
            U_w    = U_i[k : k + window_size]         # (w, nu)
            V_w    = np.vstack([Z_w.T, U_w.T])        # (nv, w)
            Z_next = Z_i[k+1 : k + window_size + 1].T # (nz, w)

            # Regularised pseudoinverse for numerical stability
            try:
                W_k = Z_next @ np.linalg.pinv(V_w)    # (nz, nv)
            except np.linalg.LinAlgError:
                continue

            if W_prev is not None:
                drift = np.linalg.norm(W_k - W_prev, 'fro')
                all_drifts.append(drift)

            W_prev = W_k

    if len(all_drifts) == 0:
        print("[estimate_nu] No valid windows -- returning 0")
        return 0.0

    all_drifts = np.array(all_drifts)

    print(f"[estimate_nu] {len(all_drifts)} drift estimates across "
          f"{test_Z.shape[0]} trajectories")
    print(f"  ||W*_{{k+1}} - W*_k||_F: "
          f"mean={all_drifts.mean():.6f}, "
          f"95th={np.percentile(all_drifts, 95):.6f}, "
          f"max={all_drifts.max():.6f}")

    return float(np.percentile(all_drifts, percentile))


def estimate_E0_norm(test_Z, test_U, A, B, window, rcond=1e-10):
    """
    Estimate E0 = ||W*_0 - W_hat||_F where W_hat = [A, B].

    Unchanged in approach but now:
      - Reports mean / max / percentile instead of just mean
      - Uses rcond in pinv to handle ill-conditioned windows
      - Checks condition number and warns if pseudoinverse is unreliable

    Parameters
    ----------
    test_Z  : (T+1, nz) or (N, T+1, nz)
    test_U  : (T, nu)   or (N, T, nu)
    A, B    : nominal Koopman matrices
    window  : int  -- number of steps to use for local least squares
    rcond   : float -- regularisation threshold for pinv

    Returns
    -------
    E0_norm : float  -- mean across trajectories (use for delta_ana)
    """
    nz   = test_Z.shape[-1]
    nu_u = test_U.shape[-1]

    W_hat = np.hstack([A, B])   # (nz, nv)

    # Ensure 3D
    if test_Z.ndim == 2:
        test_Z = test_Z[np.newaxis]
        test_U = test_U[np.newaxis]

    norms = []

    for i in range(test_Z.shape[0]):
        Z_i = test_Z[i]
        U_i = test_U[i]

        V      = np.vstack([Z_i[:window].T, U_i[:window].T])  # (nv, window)
        Z_next = Z_i[1:window+1].T                             # (nz, window)

        # Check conditioning
        cond = np.linalg.cond(V)
        if cond > 1e10:
            print(f"  [estimate_E0_norm] trajectory {i}: "
                  f"ill-conditioned V (cond={cond:.2e}), "
                  f"pinv may be unreliable")

        W_star = Z_next @ np.linalg.pinv(V, rcond=rcond)
        norms.append(np.linalg.norm(W_star - W_hat, 'fro'))

    norms = np.array(norms)

    print(f"[estimate_E0_norm] across {len(norms)} trajectories:")
    print(f"  ||E0||_F: mean={norms.mean():.4f}, "
          f"95th={np.percentile(norms, 95):.4f}, "
          f"max={norms.max():.4f}")

    return float(norms.mean())


def estimate_rho_from_adaptation(test_Z, test_U, A, B,
                                 adapt_window, forget_factor=1.0):
    nz, nu_u = A.shape[0], B.shape[1]
    n_traj   = test_Z.shape[0]
    T        = test_U.shape[1]
    nv       = nz + nu_u

    ratios = []

    for i in range(n_traj):
        del_A = np.zeros_like(A)
        del_B = np.zeros_like(B)

        for k in range(adapt_window + 1, T - adapt_window):

            # -------------------------------------------------------
            # Step 1: estimate W*_k from a local window BEFORE update
            # -------------------------------------------------------
            Z_w    = test_Z[i, k : k + adapt_window]       # (w, nz)
            U_w    = test_U[i, k : k + adapt_window]       # (w, nu)
            V_w    = np.vstack([Z_w.T, U_w.T])             # (nv, w)
            Z_next = test_Z[i, k+1 : k + adapt_window + 1].T
            if np.linalg.matrix_rank(V_w) < min(V_w.shape):
                continue
            W_star_k = Z_next @ np.linalg.pinv(V_w)       # (nz, nv)

            # Current estimate
            W_hat_k  = np.hstack([A + del_A, B + del_B])

            # True parameter error before update
            E_before = np.linalg.norm(W_star_k - W_hat_k, 'fro')

            # -------------------------------------------------------
            # Step 2: run the actual adaptive update
            # -------------------------------------------------------
            Z_obs = test_Z[i, k - adapt_window : k].T
            U_obs = test_U[i, k - adapt_window : k].T

            del_Z_prime = np.zeros((nz, adapt_window))
            for j in range(adapt_window):
                z_pred = (A + del_A) @ test_Z[i, k - adapt_window + j] \
                       + (B + del_B) @ test_U[i, k - adapt_window + j]
                del_Z_prime[:, j] = (
                    forget_factor ** (adapt_window - j - 1)
                    * (test_Z[i, k - adapt_window + j + 1] - z_pred)
                )

            VV      = np.vstack([Z_obs, U_obs])
            eigs    = np.linalg.eigvals(VV.T @ VV)
            max_eig = np.max(np.abs(eigs))
            if max_eig < 1e-10:
                continue
            alpha_k = 0.5 / max_eig

            del_A += alpha_k * del_Z_prime @ Z_obs.T
            del_B += alpha_k * del_Z_prime @ U_obs.T

            # -------------------------------------------------------
            # Step 3: estimate W*_{k+1} and error AFTER update
            # -------------------------------------------------------
            Z_w2    = test_Z[i, k+1 : k + adapt_window + 1]
            U_w2    = test_U[i, k+1 : k + adapt_window + 1]
            V_w2    = np.vstack([Z_w2.T, U_w2.T])
            Z_next2 = test_Z[i, k+2 : k + adapt_window + 2].T
            if Z_next2.shape[1] < adapt_window:
                continue
            W_star_k1 = Z_next2 @ np.linalg.pinv(V_w2)

            W_hat_k1  = np.hstack([A + del_A, B + del_B])
            E_after   = np.linalg.norm(W_star_k1 - W_hat_k1, 'fro')

            if E_before > 1e-6:
                ratios.append(E_after / E_before)

    if not ratios:
        print("WARNING: No valid ratios -- returning 0.99")
        return 0.99

    ratios = np.array(ratios)
    print(f"  Empirical rho from adaptation:")
    print(f"    mean={ratios.mean():.4f}, median={np.median(ratios):.4f}")
    print(f"    75th={np.percentile(ratios, 75):.4f}, "
          f"95th={np.percentile(ratios, 95):.4f}, "
          f"max={ratios.max():.4f}")

    # Use 95th percentile for a valid near-worst-case bound
    rho = float(np.percentile(ratios, 95))
    rho = min(rho, 0.9999)
    return rho



def compute_L_h(obstacles, workspace_bounds):
    """
    L_h for h(x) = ||x - c||^2 - d^2  is  2 * max_{x in workspace} ||x - c||.
    This is purely a function of the workspace and each obstacle center.
    Dynamic obstacle centers are excluded -- their L_h is bounded the same way,
    using their nominal center as the reference point.
    """
    y_min, y_max, z_min, z_max = workspace_bounds
    corners = [(y_min, z_min), (y_min, z_max), (y_max, z_min), (y_max, z_max)]

    max_dist = 0.0
    for obs in obstacles:          # static + dynamic -- using FIXED nominal centers
        cy, cz = obs['center']
        for (wy, wz) in corners:
            d = np.sqrt((wy - cy)**2 + (wz - cz)**2)
            max_dist = max(max_dist, d)

    return 2.0 * max_dist