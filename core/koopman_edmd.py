from scipy.spatial.transform import Rotation as Rot
import numpy as np

def lifting_quad(x):
    """
    Euler case:
        x = [pos(3), euler(3), vel(3), omega(3)]   -> dim 12
    Quaternion case:
        x = [pos(3), quat(4), vel(3), omega(3)]    -> dim 13
    """
    x = np.asarray(x).ravel()
    n = x.shape[0]
    e = np.array([0,0,1])  # unit vector in z-direction

    if n == 12:
        # -------- Euler representation --------
        pos   = x[0:3]
        euler = x[3:6]
        vel   = x[6:9]
        omega = x[9:12]

        rot = Rot.from_euler("zyx", euler).as_matrix()

        angle_feat = np.concatenate([np.sin(euler), np.cos(euler)])
        body_feat = np.concatenate([rot @ e, rot.T @ vel, rot.T @ omega])

    elif n == 13:
        # -------- Quaternion representation --------
        pos   = x[0:3]
        quat  = x[3:7]
        vel   = x[7:10]
        omega = x[10:13]

        # Defensive normalization
        quat = quat / np.linalg.norm(quat)

        rot = Rot.from_quat(quat).as_matrix()

        omega_skew = np.array([
            [0, -omega[2], omega[1]],
            [omega[2], 0, -omega[0]],
            [-omega[1], omega[0], 0]
        ])

        Rw = rot @ omega_skew
        Rw2  = Rw@omega_skew
        Rw3  = Rw2@omega_skew
        Rw4  = Rw3@omega_skew
        Rw5  = Rw4@omega_skew
        
        rot_feat = np.concatenate([
            Rw.reshape(-1, order='F'),
            Rw2.reshape(-1, order='F'),
            Rw3.reshape(-1, order='F'),
            Rw4.reshape(-1, order='F'),
            Rw5.reshape(-1, order='F'),
        ])

        angle_feat = np.empty(0)  # no trig lift for quaternions
        body_feat = np.concatenate([rot_feat, rot @ e, rot.T @ vel, rot.T @ omega])

    elif n == 15:
        # -------- Trigonometric Euler --------
        pos   = x[0:3]
        sin_e = x[3:6]
        cos_e = x[6:9]
        vel   = x[9:12]
        omega = x[12:15]

        # reconstruct angles safely
        euler = np.arctan2(sin_e, cos_e)

        rot = Rot.from_euler("zyx", euler).as_matrix()
        angle_feat = np.empty(0)  # no trig lift for quaternions
        body_feat = np.concatenate([rot @ e, rot.T @ vel, rot.T @ omega])

    elif n == 18:
        # -------- Rotation Matrix --------
        pos   = x[0:3]
        R_flat= x[3:12]
        vel   = x[12:15]
        omega = x[15:18]
        rot = np.zeros((3,3))
        omega_skew = np.array([
            [0, -omega[2], omega[1]],
            [omega[2], 0, -omega[0]],
            [-omega[1], omega[0], 0]
        ])
        
        for i in range(3):
            rot[i,:] = R_flat[3*i:3*(i+1)]

        Rw = rot @ omega_skew
        Rw2  = Rw@omega_skew
        Rw3  = Rw2@omega_skew
        Rw4  = Rw3@omega_skew
        Rw5  = Rw4@omega_skew
        
        rot_feat = np.concatenate([
            Rw.reshape(-1, order='F'),
            Rw2.reshape(-1, order='F'),
            Rw3.reshape(-1, order='F'),
            Rw4.reshape(-1, order='F'),
            Rw5.reshape(-1, order='F'),
        ])

        angle_feat = np.empty(0)  # no trig lift for rotation matrix
        body_feat = np.concatenate([rot_feat, rot @ e, rot.T @ vel, rot.T @ omega])

    else:
        raise ValueError(f"Unexpected state dimension {n}")
    
    
    
    z = np.concatenate([
        np.array([1.0]),

        # raw state
        x,

        # angle embedding (Euler only)
        angle_feat,

        # body-frame quantities
        body_feat,

        # energy-like invariants
        np.array([
            vel @ vel,
            omega @ omega,
            vel @ omega
        ]),

        # cross-product structure
        np.cross(vel, omega)
    ], axis=0)

    

    return z


def lifting_tb3(state):
    """
    state = [x , y, theta, vx, vy, om]
    """
    state = np.asarray(state).ravel()
    x, y, th, vx, vy, om = state

    z = [
        # --- Constant ---
        1.0,

        # --- Original states ---
        x, y, th, vx, vy, om,

        # --- Trig of heading (THE most important for unicycle) ---
        np.cos(th),
        np.sin(th),

        # --- Products capturing kinematic coupling ---
        vx * np.cos(th),    # forward velocity in x
        vx * np.sin(th),    # forward velocity in y
        vy * np.cos(th),
        vy * np.sin(th),
        om * np.cos(th),
        om * np.sin(th),

        # --- Quadratic state terms ---
        x**2, y**2, th**2,
        vx**2, vy**2, om**2,
        x*y, x*th, y*th,
        vx*om, vy*om,

        # --- Cross terms heading x velocity ---
        np.cos(2*th),
        np.sin(2*th),
        vx * np.cos(2*th),
        vx * np.sin(2*th),

        # --- Speed magnitude ---
        np.sqrt(vx**2 + vy**2),
        om**2 * np.cos(th),
        om**2 * np.sin(th),
    ]

    return np.array(z)

def build_edmd_dataset(
    X,                 # (num_traj, T, state_dim)
    U,                 # (num_traj, T-1, input_dim)
    lifting_fn,        # base lift φ(x)
    use_delays=False,
    n_delays=3,
    delay_structure='full',  # 'full' or 'dynamics_only'
):
    """
    Build dataset for EDMD with optional delay embeddings.
    
    Parameters:
    -----------
    delay_structure : str
        - 'full': Return full augmented state (z_k, z_{k-1}, ...) for both current and next
                  Learns full A matrix including identity shifts
        - 'dynamics_only': Return augmented state for current, but only base z_{k+1} for next
                          Only learns dynamics block A_dyn, structure is enforced manually
    """
    num_traj, T, _ = X.shape
    input_dim = U.shape[2]

    # infer base lift dimension
    z0 = lifting_fn(X[0, 0])
    z_base_dim = z0.shape[0]

    if use_delays:
        z_aug_dim = z_base_dim * (n_delays + 1)
        start_k = n_delays
    else:
        z_aug_dim = z_base_dim
        start_k = 0

    # total samples
    samples_per_traj = (T - 1) - start_k
    N = num_traj * samples_per_traj

    # ---- preallocate ----
    Z_flat  = np.empty((N, z_aug_dim))
    U_flat  = np.empty((N, input_dim))
    
    # For dynamics_only mode, Zp is just base dimension
    if use_delays and delay_structure == 'dynamics_only':
        Zp_flat = np.empty((N, z_base_dim))
    else:
        Zp_flat = np.empty((N, z_aug_dim))

    idx = 0

    for traj in range(num_traj):

        # ---- base lifts for entire trajectory ----
        Z_base = np.stack(
            [lifting_fn(X[traj, k]) for k in range(T)],
            axis=0
        )  # (T, z_base_dim)

        if not use_delays:
            Z_flat[idx:idx+samples_per_traj]  = Z_base[start_k:T-1]
            Zp_flat[idx:idx+samples_per_traj] = Z_base[start_k+1:T]
            
        else:
            # sliding windows for current state: (samples_per_traj, n_delays+1, z_base_dim)
            Z_blocks = np.stack(
                [Z_base[start_k-d : T-1-d] for d in range(n_delays + 1)],
                axis=1
            )
            # flatten delays: [z_k, z_{k-1}, ..., z_{k-d}]
            Z_flat[idx:idx+samples_per_traj] = Z_blocks.reshape(samples_per_traj, -1)

            if delay_structure == 'dynamics_only':
                # Only return base lifted state for next timestep
                Zp_flat[idx:idx+samples_per_traj] = Z_base[start_k+1:T]
                
            elif delay_structure == 'full':
                # Return full augmented next state: [z_{k+1}, z_k, ..., z_{k-d+1}]
                Zp_blocks = np.stack(
                    [Z_base[start_k+1-d : T-d] for d in range(n_delays + 1)],
                    axis=1
                )
                Zp_flat[idx:idx+samples_per_traj] = Zp_blocks.reshape(samples_per_traj, -1)
            
            else:
                raise ValueError(f"Unknown delay_structure: {delay_structure}. Use 'full' or 'dynamics_only'")

        U_flat[idx:idx+samples_per_traj] = U[traj, start_k:T-1]

        idx += samples_per_traj

    return Z_flat, Zp_flat, U_flat


    # z = np.concatenate([
    #     np.array([1.0]),

    #     # raw state
    #     x,

    #     # mild polynomial nonlinearity (safe)
    #     2.0 * pos**2 - 1.0,

    #     # angle embedding (Euler only)
    #     angle_feat,

    #     # body-frame quantities
    #     rot @ e,
    #     rot.T @ vel,
    #     rot.T @ omega,

    #     # energy-like invariants
    #     np.array([
    #         vel @ vel,
    #         omega @ omega,
    #         vel @ omega
    #     ]),

    #     # cross-product structure
    #     np.cross(pos, vel),
    #     np.cross(pos, omega),
    #     np.cross(vel, omega),
    #     np.cross(omega, rot@e)
    # ], axis=0)



# z = np.concatenate([
#                     np.array([1.0]),
#                     x,
#                     2.0 * x**2 - 1.0,
#                     np.sin(pos),
#                     np.cos(pos),
#                     rot.T @ vel,
#                     np.array([vel @ vel]),
#                     np.array([omega @ omega]),
#                     np.array([vel@omega]),
#                     np.cross(pos, vel),
#                     np.cross(pos, omega),
#                     np.cross(vel, omega)
#                     ], axis=0)