"""
Manipulator corridor constraint management.
Converts Cartesian corridors to joint space bounds externally.
"""

import numpy as np

from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt




def generate_manipulator_corridors(end_effector_trajectory, 
                                   corridor_half_width=0.05,
                                   segment_length=15,
                                   overlap_ratio=0.5):
    """
    Generate Cartesian corridors around end-effector trajectory.
    
    Args:
        end_effector_trajectory: (N x 3) array of [x, y, z] positions
        corridor_half_width: Half-width of corridor tube
        segment_length: Points per corridor
        overlap_ratio: Overlap between corridors
    
    Returns:
        corridors: List of corridor dicts
    """
    
    corridors = []
    N = len(end_effector_trajectory)
    step_size = max(1, int(segment_length * (1 - overlap_ratio)))
    
    print(f"Generating corridors: N={N}, segment={segment_length}, step={step_size}")
    
    for i in range(0, N, step_size):
        end_idx = min(i + segment_length, N)
        segment = end_effector_trajectory[i:end_idx]
        
        if len(segment) < 2:
            break
        
        # Tube around trajectory
        x_min = np.min(segment[:, 0]) - corridor_half_width
        x_max = np.max(segment[:, 0]) + corridor_half_width
        y_min = np.min(segment[:, 1]) - corridor_half_width
        y_max = np.max(segment[:, 1]) + corridor_half_width
        z_min = np.min(segment[:, 2]) - corridor_half_width
        z_max = np.max(segment[:, 2]) + corridor_half_width
        
        corridors.append({
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'z_min': z_min, 'z_max': z_max,
            'start_idx': i, 'end_idx': end_idx,
            'center': np.mean(segment, axis=0)
        })
    
    print(f"✓ Generated {len(corridors)} corridors")
    return corridors


def get_cartesian_corridor_for_stage(corridors, trajectory_idx, mpc_stage, 
                                     trajectory_velocity=1.0):
    """
    Get Cartesian corridor bounds for a specific MPC stage.
    
    Args:
        corridors: List of corridor dicts
        trajectory_idx: Current trajectory index
        mpc_stage: Stage in MPC horizon
        trajectory_velocity: Points per time step
    
    Returns:
        x_min, x_max, y_min, y_max, z_min, z_max
    """
    
    future_idx = int(trajectory_idx + mpc_stage * trajectory_velocity)
    
    # Find active corridors
    active_corridors = []
    for corridor in corridors:
        if (future_idx >= corridor['start_idx'] and 
            future_idx < corridor['end_idx']):
            active_corridors.append(corridor)
    
    if not active_corridors:
        active_corridors = [corridors[-1]]
    
    # Union of overlapping corridors
    x_min = min(c['x_min'] for c in active_corridors)
    x_max = max(c['x_max'] for c in active_corridors)
    y_min = min(c['y_min'] for c in active_corridors)
    y_max = max(c['y_max'] for c in active_corridors)
    z_min = min(c['z_min'] for c in active_corridors)
    z_max = max(c['z_max'] for c in active_corridors)
    
    return x_min, x_max, y_min, y_max, z_min, z_max


def cartesian_to_joint_bounds_linear(x_min_cart, x_max_cart, 
                                     y_min_cart, y_max_cart,
                                     z_min_cart, z_max_cart,
                                     robot, q_nominal, num_joints,
                                     x_min_global, x_max_global,
                                     delta_q_max=0.5):
    """
    Convert Cartesian corridor to FULL STATE bounds (positions + velocities).
    
    Args:
        x_min_cart, etc: Cartesian bounds
        robot: Robot object
        q_nominal: Nominal state (num_states,) including velocities
        num_joints: Number of joints
        x_min_global: Global state bounds (num_states,)
        x_max_global: Global state bounds (num_states,)
        delta_q_max: Max joint deviation
    
    Returns:
        q_min, q_max: Full state bounds (num_states,)
    """
    
    num_states = len(q_nominal)
    
    # End-effector position at nominal
    T_ref = robot.fkine(q_nominal[:num_joints])
    p_ref = np.array(T_ref)[:3, 3]
    
    # Jacobian at nominal
    J = robot.jacob0(q_nominal[:num_joints], half='trans')  # 3 x num_joints
    
    # Cartesian bounds relative to reference
    p_min = np.array([x_min_cart, y_min_cart, z_min_cart]) - p_ref
    p_max = np.array([x_max_cart, y_max_cart, z_max_cart]) - p_ref
    
    # Conservative joint POSITION bounds
    dq_min = np.full(num_joints, -delta_q_max)
    dq_max = np.full(num_joints, delta_q_max)
    
    for j in range(num_joints):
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
    
    # IMPORTANT: Create bounds for FULL state (positions + velocities)
    q_min = x_min_global.copy()  # Start with global bounds
    q_max = x_max_global.copy()
    
    # Update only POSITION bounds (first num_joints states)
    q_min[:num_joints] = q_nominal[:num_joints] + dq_min
    q_max[:num_joints] = q_nominal[:num_joints] + dq_max
    
    # Velocities use global bounds (states num_joints to 2*num_joints)
    # Already set from x_min_global, x_max_global
    
    # Clip to global limits
    q_min = np.maximum(q_min, x_min_global)
    q_max = np.minimum(q_max, x_max_global)
    
    return q_min, q_max


def update_mpc_with_corridors(solver, mpc, corridors, current_traj_idx,
                              q_ref_trajectory, robot, num_joints,
                              x_min_global, x_max_global):
    """
    Update MPC constraints with corridor-derived bounds.
    
    FIXED: Properly handles full state vector (positions + velocities).
    """
    
    num_states = len(x_min_global)
    
    try:
        for stage in range(mpc.N_horizon):
            # Get reference for this stage
            ref_idx = min(current_traj_idx + stage, q_ref_trajectory.shape[1] - 1)
            q_nominal = q_ref_trajectory[:, ref_idx]
            
            # Get Cartesian corridor bounds
            x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c = \
                get_cartesian_corridor_for_stage(corridors, current_traj_idx, stage)
            
            # Convert to FULL STATE bounds (positions + velocities)
            q_min_stage, q_max_stage = cartesian_to_joint_bounds_linear(
                x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c,
                robot, q_nominal, num_joints,
                x_min_global, x_max_global  # Pass global bounds
            )
            
            # Verify bounds are valid
            if np.any(q_min_stage >= q_max_stage):
                print(f"⚠ Warning: Invalid bounds at stage {stage}")
                print(f"   Using global bounds instead")
                q_min_stage = x_min_global
                q_max_stage = x_max_global
            
            # Update in MPC (this applies C @ z constraints)
            mpc.update_stage_constraints(solver, stage, q_min_stage, q_max_stage)
        
        return True
        
    except Exception as e:
        print(f"⚠ Error updating corridors: {e}")
        import traceback
        traceback.print_exc()
        return False
    



"""
###############################################################################################################
---------------------------------------------Visulaization Functions---------------------------------------------------
###############################################################################################################
 """
def visualize_manipulator_corridors_3d(end_effector_trajectory, corridors,
                                       robot=None, q_trajectory=None,
                                       title="Manipulator End-Effector Corridors",
                                       save_path=None, 
                                       joint_obs=None,
                                       show=True):
    """
    3D visualization of corridors around end-effector path.
    
    Args:
        end_effector_trajectory: (N, 3) array of [x, y, z] positions
        corridors: List of corridor dicts
        robot: Optional robot object to plot manipulator
        q_trajectory: Optional joint trajectory to plot manipulator poses
        title: Plot title
        save_path: Optional save path
        show: Whether to display
    """
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot end-effector trajectory
    ax.plot(end_effector_trajectory[:, 0], 
            end_effector_trajectory[:, 1], 
            end_effector_trajectory[:, 2],
            'b-', linewidth=3, label='Desired Path', alpha=0.8)
    
    # Mark start and goal
    ax.scatter(end_effector_trajectory[0, 0], 
              end_effector_trajectory[0, 1], 
              end_effector_trajectory[0, 2],
              c='green', s=200, marker='o', label='Start', 
              edgecolors='darkgreen', linewidth=2)
    
    ax.scatter(end_effector_trajectory[-1, 0], 
              end_effector_trajectory[-1, 1], 
              end_effector_trajectory[-1, 2],
              c='red', s=300, marker='*', label='Goal', 
              edgecolors='darkred', linewidth=2)
    
    if robot is not None and joint_obs is not None:
        for obs in joint_obs:
            cart_pos = np.array(robot.fkine(obs['center']))[:3, 3]
            ax.scatter(cart_pos[0], cart_pos[1], cart_pos[2],
                       c='magenta', s=150, marker='X', label='Joint Obstacle',
                       edgecolors='darkmagenta', linewidth=1.5)
    
    # Plot corridors as transparent boxes
    for i, corridor in enumerate(corridors):
        # Alternate colors
        color = 'cyan' if i % 2 == 0 else 'lightgreen'
        alpha = 0.15
        
        # Define box vertices
        x_min, x_max = corridor['x_min'], corridor['x_max']
        y_min, y_max = corridor['y_min'], corridor['y_max']
        z_min, z_max = corridor['z_min'], corridor['z_max']
        
        # Create box faces
        vertices = [
            # Bottom face
            [[x_min, y_min, z_min], [x_max, y_min, z_min], 
             [x_max, y_max, z_min], [x_min, y_max, z_min]],
            # Top face
            [[x_min, y_min, z_max], [x_max, y_min, z_max], 
             [x_max, y_max, z_max], [x_min, y_max, z_max]],
            # Front face
            [[x_min, y_min, z_min], [x_max, y_min, z_min], 
             [x_max, y_min, z_max], [x_min, y_min, z_max]],
            # Back face
            [[x_min, y_max, z_min], [x_max, y_max, z_min], 
             [x_max, y_max, z_max], [x_min, y_max, z_max]],
            # Left face
            [[x_min, y_min, z_min], [x_min, y_max, z_min], 
             [x_min, y_max, z_max], [x_min, y_min, z_max]],
            # Right face
            [[x_max, y_min, z_min], [x_max, y_max, z_min], 
             [x_max, y_max, z_max], [x_max, y_min, z_max]],
        ]
        
        # Add to plot
        poly = Poly3DCollection(vertices, alpha=alpha, facecolor=color, 
                               edgecolor='blue' if i % 2 == 0 else 'green',
                               linewidth=0.5)
        ax.add_collection3d(poly)
    
    # Optional: Plot manipulator at certain poses
    if robot is not None and q_trajectory is not None:
        # Plot manipulator at a few poses along trajectory
        num_poses = min(10, q_trajectory.shape[1])
        pose_indices = np.linspace(0, q_trajectory.shape[1]-1, num_poses, dtype=int)
        
        for idx in pose_indices:
            q = q_trajectory[:, idx]
            plot_manipulator_links(ax, robot, q, alpha=0.3, color='gray')
    
    ax.set_xlabel('X Position (m)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=11, fontweight='bold')
    ax.set_zlabel('Z Position (m)', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Set equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    # Add info text
    info_text = (
        f"Trajectory points: {len(end_effector_trajectory)}\n"
        f"Corridors: {len(corridors)}"
    )
    ax.text2D(0.02, 0.95, info_text, transform=ax.transAxes,
              fontsize=10, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def plot_manipulator_links(ax, robot, q, alpha=0.5, color='gray'):
    """Helper to plot manipulator configuration."""
    num_joints = len(q)
    
    # Get link positions
    positions = [np.array([0, 0, 0])]  # Base
    
    for i in range(num_joints):
        T = robot.fkine(q[:i+1])
        pos = np.array(T)[:3, 3]
        positions.append(pos)
    
    positions = np.array(positions)
    
    # Plot links
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
            'o-', color=color, alpha=alpha, linewidth=2, markersize=4)


def visualize_manipulator_corridors_2d(end_effector_trajectory, corridors,
                                      projection='xy',
                                      robot=None,
                                      joint_obs=None,
                                      title="End-Effector Corridors (2D Projection)",
                                      save_path=None, show=True):
    """
    2D projection visualization (simpler, faster).
    
    Args:
        end_effector_trajectory: (N, 3) array
        corridors: List of corridor dicts
        projection: 'xy', 'xz', or 'yz'
        title: Plot title
        save_path: Optional save path
        show: Whether to display
    """
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Select projection axes
    if projection == 'xy':
        idx1, idx2 = 0, 1
        label1, label2 = 'X', 'Y'
        key1_min, key1_max = 'x_min', 'x_max'
        key2_min, key2_max = 'y_min', 'y_max'
    elif projection == 'xz':
        idx1, idx2 = 0, 2
        label1, label2 = 'X', 'Z'
        key1_min, key1_max = 'x_min', 'x_max'
        key2_min, key2_max = 'z_min', 'z_max'
    else:  # 'yz'
        idx1, idx2 = 1, 2
        label1, label2 = 'Y', 'Z'
        key1_min, key1_max = 'y_min', 'y_max'
        key2_min, key2_max = 'z_min', 'z_max'
    
    # Plot corridors as rectangles
    for i, corridor in enumerate(corridors):
        color = 'lightblue' if i % 2 == 0 else 'lightgreen'
        edge_color = 'blue' if i % 2 == 0 else 'green'
        
        width = corridor[key1_max] - corridor[key1_min]
        height = corridor[key2_max] - corridor[key2_min]
        
        rect = plt.Rectangle((corridor[key1_min], corridor[key2_min]),
                            width, height,
                            facecolor=color, edgecolor=edge_color,
                            alpha=0.3, linewidth=2, linestyle='--',
                            label='Corridor' if i == 0 else '')
        ax.add_patch(rect)
    
    # Plot trajectory
    ax.plot(end_effector_trajectory[:, idx1], 
            end_effector_trajectory[:, idx2],
            'b-', linewidth=3, label='Desired Path', alpha=0.8)
    
    # Mark waypoints
    n_waypoints = min(20, len(end_effector_trajectory))
    waypoint_indices = np.linspace(0, len(end_effector_trajectory)-1, 
                                   n_waypoints, dtype=int)
    ax.plot(end_effector_trajectory[waypoint_indices, idx1],
            end_effector_trajectory[waypoint_indices, idx2],
            'bo', markersize=5, alpha=0.6)
    
    # Mark start and goal
    ax.plot(end_effector_trajectory[0, idx1], 
            end_effector_trajectory[0, idx2],
            'go', markersize=15, label='Start', 
            markeredgecolor='darkgreen', markeredgewidth=2, zorder=10)
    
    ax.plot(end_effector_trajectory[-1, idx1], 
            end_effector_trajectory[-1, idx2],
            'r*', markersize=20, label='Goal', 
            markeredgecolor='darkred', markeredgewidth=2, zorder=10)
    
    if robot is not None and joint_obs is not None:
        for obs in joint_obs:
            cart_pos = np.array(robot.fkine(obs['center']))[:3, 3]
            ax.scatter(cart_pos[idx1], cart_pos[idx2],
                       c='magenta', s=150, marker='X', label='Joint Obstacle',
                       edgecolors='darkmagenta', linewidth=1.5)
    
    ax.set_xlabel(f'{label1} Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{label2} Position (m)', fontsize=12, fontweight='bold')
    ax.set_title(f'{title} ({projection.upper()} plane)', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Info box
    info_text = (
        f"Path points: {len(end_effector_trajectory)}\n"
        f"Corridors: {len(corridors)}"
    )
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def visualize_all_projections(end_effector_trajectory, corridors,robot=None,
                            joint_obs=None,
                              save_dir=None):
    """
    Create all three 2D projections in one figure.
    """
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    projections = [('xy', 0, 1), ('xz', 0, 2), ('yz', 1, 2)]
    labels = [('X', 'Y'), ('X', 'Z'), ('Y', 'Z')]
    keys = [
        ('x_min', 'x_max', 'y_min', 'y_max'),
        ('x_min', 'x_max', 'z_min', 'z_max'),
        ('y_min', 'y_max', 'z_min', 'z_max')
    ]
    
    for ax, (proj, idx1, idx2), (lab1, lab2), key_set in zip(
            axes, projections, labels, keys):
        
        # Plot corridors
        for i, corridor in enumerate(corridors):
            color = 'lightblue' if i % 2 == 0 else 'lightgreen'
            edge = 'blue' if i % 2 == 0 else 'green'
            
            width = corridor[key_set[1]] - corridor[key_set[0]]
            height = corridor[key_set[3]] - corridor[key_set[2]]
            
            rect = plt.Rectangle(
                (corridor[key_set[0]], corridor[key_set[2]]),
                width, height,
                facecolor=color, edgecolor=edge,
                alpha=0.25, linewidth=1.5, linestyle='--'
            )
            ax.add_patch(rect)
        
        # Plot trajectory
        ax.plot(end_effector_trajectory[:, idx1],
                end_effector_trajectory[:, idx2],
                'b-', linewidth=2.5, alpha=0.7)
        
        # Start and goal
        ax.plot(end_effector_trajectory[0, idx1],
                end_effector_trajectory[0, idx2],
                'go', markersize=12, markeredgecolor='darkgreen', 
                markeredgewidth=2)
        ax.plot(end_effector_trajectory[-1, idx1],
                end_effector_trajectory[-1, idx2],
                'r*', markersize=18, markeredgecolor='darkred', 
                markeredgewidth=1.5)
        
        if robot is not None and joint_obs is not None:
            for obs in joint_obs:
                cart_pos = np.array(robot.fkine(obs['center']))[:3, 3]
                ax.scatter(cart_pos[idx1], cart_pos[idx2],
                        c='magenta', s=150, marker='X', label='Joint Obstacle',
                        edgecolors='darkmagenta', linewidth=1.5)
        
        ax.set_xlabel(f'{lab1} (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'{lab2} (m)', fontsize=11, fontweight='bold')
        ax.set_title(f'{proj.upper()} Projection', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    plt.suptitle('Manipulator End-Effector Corridors - All Projections',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_dir:
        save_path = f"{save_dir}/corridors_all_projections.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    plt.show()
    
    return fig, axes




"""
###############################################################################################################
---------------------------------------------Visulaization Functions---------------------------------------------------
###############################################################################################################
 """
"""
Visualize trajectory with corridor violations highlighted + reference trajectory.
"""

"""
Visualize trajectory with corridor violations highlighted + reference trajectory.
"""




def check_trajectory_violations(end_effector_trajectory, corridors):
    """
    Check which trajectory points violate corridor constraints.
    
    Args:
        end_effector_trajectory: (N, 3) array of [x, y, z] positions
        corridors: List of corridor dicts
    
    Returns:
        violations: (N,) boolean array, True where trajectory violates
        violation_info: List of dicts with violation details
    """
    
    N = len(end_effector_trajectory)
    violations = np.zeros(N, dtype=bool)
    violation_info = []
    
    for i in range(N):
        p = end_effector_trajectory[i]
        
        # Find which corridor(s) should contain this point
        active_corridors = []
        for corridor in corridors:
            if corridor['start_idx'] <= i < corridor['end_idx']:
                active_corridors.append(corridor)
        
        if not active_corridors:
            violations[i] = True
            violation_info.append({
                'index': i,
                'position': p,
                'reason': 'No corridor coverage'
            })
            continue
        
        # Check if point is in ANY active corridor (union)
        in_any_corridor = False
        for corridor in active_corridors:
            in_corridor = (corridor['x_min'] <= p[0] <= corridor['x_max'] and
                          corridor['y_min'] <= p[1] <= corridor['y_max'] and
                          corridor['z_min'] <= p[2] <= corridor['z_max'])
            if in_corridor:
                in_any_corridor = True
                break
        
        if not in_any_corridor:
            violations[i] = True
            
            c = active_corridors[0]
            x_viol = max(0, c['x_min'] - p[0], p[0] - c['x_max'])
            y_viol = max(0, c['y_min'] - p[1], p[1] - c['y_max'])
            z_viol = max(0, c['z_min'] - p[2], p[2] - c['z_max'])
            
            violation_info.append({
                'index': i,
                'position': p,
                'reason': 'Outside corridor bounds',
                'x_violation': x_viol,
                'y_violation': y_viol,
                'z_violation': z_viol,
                'total_violation': np.sqrt(x_viol**2 + y_viol**2 + z_viol**2)
            })
    
    return violations, violation_info


def plot_trajectory_with_violations_3d(actual_trajectory, reference_trajectory, corridors,
                                       title="Trajectory with Corridor Violations",
                                       save_path=None, show=True):
    """
    3D plot showing actual trajectory violations in red + reference trajectory.
    
    Args:
        actual_trajectory: (N, 3) array of actual [x, y, z] positions
        reference_trajectory: (N, 3) array of reference [x, y, z] positions
        corridors: List of corridor dicts
        title: Plot title
        save_path: Optional save path
        show: Whether to display
    """
    
    # Check violations
    violations, violation_info = check_trajectory_violations(
        actual_trajectory, corridors
    )
    
    num_violations = np.sum(violations)
    print(f"\n{'='*70}")
    print(f"TRAJECTORY VIOLATION CHECK")
    print(f"{'='*70}")
    print(f"Total points: {len(actual_trajectory)}")
    print(f"Violations: {num_violations} ({100*num_violations/len(violations):.1f}%)")
    
    if num_violations > 0:
        print(f"\nFirst 5 violations:")
        for info in violation_info[:5]:
            print(f"  Index {info['index']}: {info['reason']}")
            if 'total_violation' in info:
                print(f"    Distance: {info['total_violation']:.4f}m")
    else:
        print("✓ No violations detected!")
    print(f"{'='*70}\n")
    
    # Create plot
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot corridors (semi-transparent)
    for i, corridor in enumerate(corridors):
        color = 'cyan' if i % 2 == 0 else 'lightgreen'
        alpha = 0.08
        
        x_min, x_max = corridor['x_min'], corridor['x_max']
        y_min, y_max = corridor['y_min'], corridor['y_max']
        z_min, z_max = corridor['z_min'], corridor['z_max']
        
        vertices = [
            [[x_min, y_min, z_min], [x_max, y_min, z_min], 
             [x_max, y_max, z_min], [x_min, y_max, z_min]],
            [[x_min, y_min, z_max], [x_max, y_min, z_max], 
             [x_max, y_max, z_max], [x_min, y_max, z_max]],
            [[x_min, y_min, z_min], [x_max, y_min, z_min], 
             [x_max, y_min, z_max], [x_min, y_min, z_max]],
            [[x_min, y_max, z_min], [x_max, y_max, z_min], 
             [x_max, y_max, z_max], [x_min, y_max, z_max]],
            [[x_min, y_min, z_min], [x_min, y_max, z_min], 
             [x_min, y_max, z_max], [x_min, y_min, z_max]],
            [[x_max, y_min, z_min], [x_max, y_max, z_min], 
             [x_max, y_max, z_max], [x_max, y_min, z_max]],
        ]
        
        poly = Poly3DCollection(vertices, alpha=alpha, facecolor=color, 
                               edgecolor='blue' if i % 2 == 0 else 'green',
                               linewidth=0.3)
        ax.add_collection3d(poly)
    
    # Plot REFERENCE trajectory (dashed gray, background)
    ax.plot(reference_trajectory[:, 0],
            reference_trajectory[:, 1],
            reference_trajectory[:, 2],
            'k--', linewidth=2, alpha=0.5, label='Reference', zorder=1)
    
    # Mark reference waypoints
    n_waypoints = min(15, len(reference_trajectory))
    waypoint_indices = np.linspace(0, len(reference_trajectory)-1, n_waypoints, dtype=int)
    ax.scatter(reference_trajectory[waypoint_indices, 0],
               reference_trajectory[waypoint_indices, 1],
               reference_trajectory[waypoint_indices, 2],
               c='gray', s=30, marker='o', alpha=0.4, zorder=2)
    
    # Plot ACTUAL trajectory - split into valid and violation segments
    valid_mask = ~violations
    
    # Plot valid segments (green)
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        segments = np.split(valid_indices, np.where(np.diff(valid_indices) != 1)[0] + 1)
        
        for seg in segments:
            if len(seg) > 0:
                ax.plot(actual_trajectory[seg, 0],
                       actual_trajectory[seg, 1],
                       actual_trajectory[seg, 2],
                       'g-', linewidth=3.5, alpha=0.9, 
                       label='Actual (Valid)' if seg is segments[0] else '', zorder=8)
    
    # Plot violation segments (RED - prominent)
    if np.any(violations):
        violation_indices = np.where(violations)[0]
        segments = np.split(violation_indices, np.where(np.diff(violation_indices) != 1)[0] + 1)
        
        for seg in segments:
            if len(seg) > 0:
                ax.plot(actual_trajectory[seg, 0],
                       actual_trajectory[seg, 1],
                       actual_trajectory[seg, 2],
                       'r-', linewidth=5, alpha=1.0, 
                       label='Actual (VIOLATION)' if seg is segments[0] else '', zorder=10)
                
                # Mark violation points with X
                ax.scatter(actual_trajectory[seg, 0],
                          actual_trajectory[seg, 1],
                          actual_trajectory[seg, 2],
                          c='red', s=100, marker='x', linewidths=3,
                          alpha=0.9, zorder=11)
    
    # Mark start and goal
    ax.scatter(actual_trajectory[0, 0],
              actual_trajectory[0, 1],
              actual_trajectory[0, 2],
              c='blue', s=300, marker='o', label='Start',
              edgecolors='darkblue', linewidth=3, zorder=15)
    
    ax.scatter(actual_trajectory[-1, 0],
              actual_trajectory[-1, 1],
              actual_trajectory[-1, 2],
              c='purple', s=400, marker='*', label='Goal',
              edgecolors='indigo', linewidth=3, zorder=15)
    
    ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z Position (m)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_box_aspect([1, 1, 1])
    
    # Add violation statistics
    stats_text = (
        f"Total Points: {len(actual_trajectory)}\n"
        f"Violations: {num_violations} ({100*num_violations/len(violations):.1f}%)\n"
        f"Valid: {len(violations) - num_violations} ({100*(1-num_violations/len(violations)):.1f}%)"
    )
    
    color = 'red' if num_violations > 0 else 'green'
    ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes,
              fontsize=11, verticalalignment='top', fontweight='bold',
              bbox=dict(boxstyle='round', facecolor=color, alpha=0.3, 
                       edgecolor=color, linewidth=2))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax, violations, violation_info


"""
plot_trajectory_violations_2d
==============================
Extended version that visualises:
  1. Cartesian corridor boxes (existing)
  2. Joint space obstacles projected to Cartesian via FK (new)
  3. Colour-coded trajectory: green=safe, red=corridor violation,
     orange=joint obstacle violation
  4. Separate violation counts for corridor vs joint obstacles
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_trajectory_violations(actual_trajectory, corridors):
    """
    Check if each trajectory point violates any corridor.

    Parameters
    ----------
    actual_trajectory : (T, 3) Cartesian positions
    corridors         : list of corridor dicts

    Returns
    -------
    violations      : (T,) bool array
    violation_info  : list of dicts
    """
    T          = len(actual_trajectory)
    violations = np.zeros(T, dtype=bool)
    info       = []

    for t in range(T):
        p = actual_trajectory[t]
        in_any = False

        for c in corridors:
            if (c['x_min'] <= p[0] <= c['x_max'] and
                c['y_min'] <= p[1] <= c['y_max'] and
                c['z_min'] <= p[2] <= c['z_max']):
                in_any = True
                break

        if not in_any:
            violations[t] = True
            info.append({'trajectory_idx': t,
                         'position': p.copy(),
                         'type': 'corridor'})

    return violations, info


def check_joint_obstacle_violations(joint_trajectory, joint_obstacles):
    """
    Check if each joint configuration violates any joint space obstacle.

    Parameters
    ----------
    joint_trajectory  : (T, num_joints) joint position arrays
    joint_obstacles   : list of obstacle dicts with 'center', 'radius',
                        'safety_margin'

    Returns
    -------
    violations      : (T,) bool array
    min_margins     : (T,) float array -- signed clearance per timestep
    """
    T          = len(joint_trajectory)
    violations = np.zeros(T, dtype=bool)
    min_margins = np.full(T, np.inf)

    for t in range(T):
        q = joint_trajectory[t]
        for obs in joint_obstacles:
            c      = np.array(obs['center'])
            nj     = min(len(c), len(q))
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            dist   = np.linalg.norm(q[:nj] - c[:nj])
            margin = dist - d_safe
            min_margins[t] = min(min_margins[t], margin)
            if margin < 0:
                violations[t] = True

    return violations, min_margins


def fkine_trajectory(joint_trajectory, robot_wrapper):
    """
    Compute Cartesian EE positions for a joint trajectory.

    Parameters
    ----------
    joint_trajectory : (T, num_joints)
    robot_wrapper    : object with fkine(q) -> 4x4 transform

    Returns
    -------
    cart_traj : (T, 3) EE positions
    """
    T         = len(joint_trajectory)
    cart_traj = np.zeros((T, 3))
    for t in range(T):
        T_ee = robot_wrapper.fkine(joint_trajectory[t])
        cart_traj[t] = T_ee[:3, 3]
    return cart_traj


def project_joint_obstacle_to_cartesian(obs, robot_wrapper, projection='xy'):
    """
    Project a joint space obstacle to an approximate Cartesian circle.
    Handles both Robotics Toolbox robots and PinocchioRobotWrapper.
    """
    c_joint = np.array(obs['center'])
    d_safe  = obs['radius'] + obs.get('safety_margin', 0.0)

    T_ee = robot_wrapper.fkine(c_joint)

    # Handle Robotics Toolbox SE3 object vs numpy 4x4 array
    if hasattr(T_ee, 'A'):
        # Robotics Toolbox SE3 -- .A gives the underlying numpy array
        p_cart = T_ee.A[:3, 3]
        J      = robot_wrapper.jacob0(c_joint)
        # RTB jacob0 returns (6, nj) -- take translational rows
        if J.shape[0] == 6:
            J = J[:3, :]
    else:
        # PinocchioRobotWrapper or plain numpy 4x4
        p_cart = np.array(T_ee)[:3, 3]
        J      = robot_wrapper.jacob0(c_joint, half='trans')

    sigma  = np.linalg.norm(J, ord=2)
    r_cart = sigma * d_safe

    if projection == 'xy':
        return np.array([p_cart[0], p_cart[1]]), r_cart
    elif projection == 'xz':
        return np.array([p_cart[0], p_cart[2]]), r_cart
    else:   # yz
        return np.array([p_cart[1], p_cart[2]]), r_cart
    

def project_joint_obstacle_to_cartesian_3d(obs, robot_wrapper):
    """
    Project a joint space obstacle to an approximate Cartesian circle.
    Handles both Robotics Toolbox robots and PinocchioRobotWrapper.
    """
    c_joint = np.array(obs['center'])
    d_safe  = obs['radius'] + obs.get('safety_margin', 0.0)

    T_ee = robot_wrapper.fkine(c_joint)

    # Handle Robotics Toolbox SE3 object vs numpy 4x4 array
    if hasattr(T_ee, 'A'):
        # Robotics Toolbox SE3 -- .A gives the underlying numpy array
        p_cart = T_ee.A[:3, 3]
        J      = robot_wrapper.jacob0(c_joint)
        # RTB jacob0 returns (6, nj) -- take translational rows
        if J.shape[0] == 6:
            J = J[:3, :]
    else:
        # PinocchioRobotWrapper or plain numpy 4x4
        p_cart = np.array(T_ee)[:3, 3]
        J      = robot_wrapper.jacob0(c_joint, half='trans')

    sigma  = np.linalg.norm(J, ord=2)
    r_cart = sigma * d_safe


    return np.array([p_cart[0], p_cart[1], p_cart[2]] ), r_cart


# ---------------------------------------------------------------------------
# Main plot function
# ---------------------------------------------------------------------------

def plot_trajectory_violations_2d(actual_trajectory,
                                   reference_trajectory,
                                   corridors,
                                   projection='xy',
                                   joint_obstacles=None,
                                   robot_wrapper=None,
                                   joint_trajectory=None,
                                   title="Trajectory Violations (2D)",
                                   save_path=None,
                                   show=True):
    """
    2D projection showing corridor and joint obstacle violations.

    Parameters
    ----------
    actual_trajectory   : (T, 3) Cartesian EE positions
    reference_trajectory: (T, 3) Cartesian reference positions
    corridors           : list of corridor dicts
    projection          : 'xy', 'xz', or 'yz'
    joint_obstacles     : list of joint obstacle dicts (optional)
                          Requires robot_wrapper to project to Cartesian.
    robot_wrapper       : object with fkine() and jacob0() (optional)
                          Required if joint_obstacles is provided.
    joint_trajectory    : (T, num_joints) array (optional)
                          If provided, joint obstacle violations are checked
                          directly in joint space (more accurate than
                          projecting the Cartesian trajectory).
    title               : figure title
    save_path           : optional save path
    show                : whether to call plt.show()

    Returns
    -------
    fig, ax, corridor_violations, joint_violations
    """
    joint_obstacles = joint_obstacles or []
    has_joint_obs   = len(joint_obstacles) > 0 and robot_wrapper is not None

    # ------------------------------------------------------------------
    # Projection axis mapping
    # ------------------------------------------------------------------
    if projection == 'xy':
        idx1, idx2           = 0, 1
        label1, label2       = 'X', 'Y'
        key1_min, key1_max   = 'x_min', 'x_max'
        key2_min, key2_max   = 'y_min', 'y_max'
    elif projection == 'xz':
        idx1, idx2           = 0, 2
        label1, label2       = 'X', 'Z'
        key1_min, key1_max   = 'x_min', 'x_max'
        key2_min, key2_max   = 'z_min', 'z_max'
    else:   # yz
        idx1, idx2           = 1, 2
        label1, label2       = 'Y', 'Z'
        key1_min, key1_max   = 'y_min', 'y_max'
        key2_min, key2_max   = 'z_min', 'z_max'

    # ------------------------------------------------------------------
    # Violation checks
    # ------------------------------------------------------------------
    corridor_violations, corridor_info = check_trajectory_violations(
        actual_trajectory, corridors)

    joint_violations   = np.zeros(len(actual_trajectory), dtype=bool)
    joint_min_margins  = np.full(len(actual_trajectory), np.inf)

    if has_joint_obs and joint_trajectory is not None:
        joint_violations, joint_min_margins = \
            check_joint_obstacle_violations(joint_trajectory,
                                            joint_obstacles)

    # Combined: any violation
    any_violation = corridor_violations | joint_violations

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    T             = len(actual_trajectory)
    n_corr_viol   = int(np.sum(corridor_violations))
    n_joint_viol  = int(np.sum(joint_violations))
    n_any         = int(np.sum(any_violation))

    print(f"\n{'='*60}")
    print(f"TRAJECTORY VIOLATION SUMMARY  [{projection.upper()} projection]")
    print(f"{'='*60}")
    print(f"  Total points         : {T}")
    print(f"  Corridor violations  : {n_corr_viol} "
          f"({100*n_corr_viol/T:.1f}%)")
    print(f"  Joint obs violations : {n_joint_viol} "
          f"({100*n_joint_viol/T:.1f}%)")
    print(f"  Any violation        : {n_any} ({100*n_any/T:.1f}%)")
    if n_any == 0:
        print("  ✓ Fully safe trajectory")
    else:
        print("  ✗ Violations detected")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 9))

    # ------------------------------------------------------------------
    # 1. Corridor boxes
    # ------------------------------------------------------------------
    for i, corridor in enumerate(corridors):
        color = 'lightblue'  if i % 2 == 0 else 'lightgreen'
        edge  = 'steelblue'  if i % 2 == 0 else 'seagreen'

        w = corridor[key1_max] - corridor[key1_min]
        h = corridor[key2_max] - corridor[key2_min]

        rect = Rectangle(
            (corridor[key1_min], corridor[key2_min]), w, h,
            facecolor=color, edgecolor=edge,
            alpha=0.20, linewidth=1.5, linestyle='--',
            label='Corridor' if i == 0 else '', zorder=1)
        ax.add_patch(rect)

    # ------------------------------------------------------------------
    # 2. Joint space obstacles (projected to Cartesian)
    # ------------------------------------------------------------------
    if has_joint_obs:
        for k, obs in enumerate(joint_obstacles):
            centre_2d, radius_2d = project_joint_obstacle_to_cartesian(
                obs, robot_wrapper, projection)

            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)

            # Outer ring: full projected exclusion zone
            outer = Circle(
                centre_2d, radius_2d,
                facecolor='orangered', edgecolor='darkred',
                alpha=0.20, linewidth=0,
                label='Joint obstacle (projected)' if k == 0 else '',
                zorder=3)
            ax.add_patch(outer)

            # Inner marker at FK centre
            inner = Circle(
                centre_2d, radius_2d * 0.15,
                facecolor='darkred', edgecolor='darkred',
                alpha=0.85, linewidth=0, zorder=5)
            ax.add_patch(inner)

            # Dashed safety boundary
            boundary = Circle(
                centre_2d, radius_2d,
                facecolor='none', edgecolor='red',
                alpha=0.7, linewidth=2, linestyle='--', zorder=4)
            ax.add_patch(boundary)

            # Label
            ax.annotate(
                f'J-Obs {k+1}\n'
                f'r={d_safe:.3f}rad\n'
                f'≈{radius_2d:.3f}m',
                xy=centre_2d,
                xytext=(centre_2d[0] + radius_2d + 0.02,
                        centre_2d[1] + radius_2d + 0.02),
                fontsize=8, color='darkred', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2),
                zorder=20
            )

    # ------------------------------------------------------------------
    # 3. Reference trajectory
    # ------------------------------------------------------------------
    ax.plot(reference_trajectory[:, idx1],
            reference_trajectory[:, idx2],
            'k--', linewidth=2.5, alpha=0.55,
            label='Reference', zorder=6)

    n_wp  = min(20, len(reference_trajectory))
    wp_idx = np.linspace(0, len(reference_trajectory)-1, n_wp, dtype=int)
    ax.plot(reference_trajectory[wp_idx, idx1],
            reference_trajectory[wp_idx, idx2],
            'ko', markersize=4, alpha=0.35, zorder=7)

    # ------------------------------------------------------------------
    # 4. Actual trajectory -- three colours
    #    green  : fully safe
    #    orange : joint obstacle violation only
    #    red    : corridor violation (or both)
    # ------------------------------------------------------------------

    def _plot_coloured_segments(mask, colour, label, lw=3.5, zorder=10):
        """Plot contiguous segments of True entries in mask."""
        indices = np.where(mask)[0]
        if len(indices) == 0:
            return
        segs = np.split(indices,
                        np.where(np.diff(indices) != 1)[0] + 1)
        first = True
        for seg in segs:
            if len(seg) >= 1:
                # Connect to neighbours for visual continuity
                seg_ext = seg
                ax.plot(actual_trajectory[seg_ext, idx1],
                        actual_trajectory[seg_ext, idx2],
                        '-', color=colour, linewidth=lw, alpha=0.92,
                        label=label if first else '', zorder=zorder)
                first = False

    safe_mask        = ~any_violation
    joint_only_mask  = joint_violations & ~corridor_violations
    corr_viol_mask   = corridor_violations

    _plot_coloured_segments(safe_mask,
                            'seagreen', 'Actual (Safe)', lw=3.5, zorder=10)
    _plot_coloured_segments(joint_only_mask,
                            'darkorange',
                            'Actual (Joint obs violation)',
                            lw=4.5, zorder=11)
    _plot_coloured_segments(corr_viol_mask,
                            'crimson',
                            'Actual (Corridor violation)',
                            lw=5.0, zorder=12)

    # Scatter markers on violations
    if n_joint_viol > 0:
        jv_idx = np.where(joint_violations)[0]
        ax.scatter(actual_trajectory[jv_idx, idx1],
                   actual_trajectory[jv_idx, idx2],
                   c='darkorange', s=80, marker='x', linewidths=3,
                   alpha=0.85, zorder=14)

    if n_corr_viol > 0:
        cv_idx = np.where(corridor_violations)[0]
        ax.scatter(actual_trajectory[cv_idx, idx1],
                   actual_trajectory[cv_idx, idx2],
                   c='crimson', s=120, marker='x', linewidths=4,
                   alpha=0.95, zorder=15)

    # ------------------------------------------------------------------
    # 5. Start / Goal
    # ------------------------------------------------------------------
    ax.plot(actual_trajectory[0, idx1],
            actual_trajectory[0, idx2],
            'o', color='royalblue', markersize=16,
            markeredgecolor='navy', markeredgewidth=3,
            label='Start', zorder=18)

    ax.plot(actual_trajectory[-1, idx1],
            actual_trajectory[-1, idx2],
            '*', color='mediumpurple', markersize=22,
            markeredgecolor='indigo', markeredgewidth=3,
            label='Goal', zorder=18)

    # ------------------------------------------------------------------
    # 6. Formatting
    # ------------------------------------------------------------------
    ax.set_xlabel(f'{label1} Position (m)', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'{label2} Position (m)', fontsize=13, fontweight='bold')
    ax.set_title(f'{title} ({projection.upper()} plane)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best', framealpha=0.92, ncol=2)
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.set_aspect('equal')

    # Stats box
    box_color = 'green' if n_any == 0 else 'red'
    stats_text = (
        f"Points: {T}\n"
        f"Corridor violations: {n_corr_viol} "
        f"({100*n_corr_viol/T:.1f}%)\n"
        f"Joint obs violations: {n_joint_viol} "
        f"({100*n_joint_viol/T:.1f}%)"
    )
    if has_joint_obs:
        stats_text += (
            f"\nMin joint clearance: "
            f"{joint_min_margins[joint_min_margins < np.inf].min():.4f}rad"
            if np.any(joint_min_margins < np.inf) else ""
        )

    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.25,
                      edgecolor=box_color, linewidth=2),
            zorder=22)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")

    if show:
        plt.show()

    return fig, ax, corridor_violations, joint_violations

def plot_trajectory_and_delta_2d(
    actual_trajectory,
    reference_trajectory,
    corridors,
    delta_history,
    projection='xy',
    title="Trajectory Violations and Disturbance Tightening",
    save_path=None,
    show=True,
    warmup_steps=None,
    delta_full_history=None,
    delta_conf_history=None,
    delta_ana_history=None,
):
    """
    2D trajectory plot + delta_k visualization.

    Parameters
    ----------
    actual_trajectory : (N, 3)
    reference_trajectory : (N, 3)
    corridors : list of dict
    delta_history : (N,) or (N-1,) array
        Main delta used in MPC / CBF.
    projection : {'xy', 'xz', 'yz'}
    warmup_steps : int or None
        Optional vertical line for warmup end.
    delta_full_history : optional array
        Warmup/full-disturbance bound history.
    delta_conf_history : optional array
        Conformal bound history.
    delta_ana_history : optional array
        Analytical bound history.
    """
    violations, violation_info = check_trajectory_violations(actual_trajectory, corridors)

    fig, (ax, axd) = plt.subplots(
        1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1.35, 1]}
    )

    # ---------------------------
    # Select projection
    # ---------------------------
    if projection == 'xy':
        idx1, idx2 = 0, 1
        label1, label2 = 'X', 'Y'
        key1_min, key1_max = 'x_min', 'x_max'
        key2_min, key2_max = 'y_min', 'y_max'
    elif projection == 'xz':
        idx1, idx2 = 0, 2
        label1, label2 = 'X', 'Z'
        key1_min, key1_max = 'x_min', 'x_max'
        key2_min, key2_max = 'z_min', 'z_max'
    else:  # yz
        idx1, idx2 = 1, 2
        label1, label2 = 'Y', 'Z'
        key1_min, key1_max = 'y_min', 'y_max'
        key2_min, key2_max = 'z_min', 'z_max'

    # ---------------------------
    # LEFT: trajectory / violations
    # ---------------------------
    for i, corridor in enumerate(corridors):
        color = 'lightblue' if i % 2 == 0 else 'lightgreen'
        edge = 'blue' if i % 2 == 0 else 'green'

        width = corridor[key1_max] - corridor[key1_min]
        height = corridor[key2_max] - corridor[key2_min]

        rect = plt.Rectangle(
            (corridor[key1_min], corridor[key2_min]),
            width, height,
            facecolor=color, edgecolor=edge,
            alpha=0.2, linewidth=2, linestyle='--',
            label='Corridor' if i == 0 else '', zorder=1
        )
        ax.add_patch(rect)

    ax.plot(
        reference_trajectory[:, idx1],
        reference_trajectory[:, idx2],
        'k--', linewidth=2.5, alpha=0.6, label='Reference', zorder=3
    )

    n_waypoints = min(20, len(reference_trajectory))
    waypoint_indices = np.linspace(0, len(reference_trajectory) - 1, n_waypoints, dtype=int)
    ax.plot(
        reference_trajectory[waypoint_indices, idx1],
        reference_trajectory[waypoint_indices, idx2],
        'ko', markersize=5, alpha=0.4, zorder=4
    )

    valid_mask = ~violations
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        segments = np.split(valid_indices, np.where(np.diff(valid_indices) != 1)[0] + 1)

        for si, seg in enumerate(segments):
            if len(seg) > 1:
                ax.plot(
                    actual_trajectory[seg, idx1],
                    actual_trajectory[seg, idx2],
                    'g-', linewidth=3.5, alpha=0.9,
                    label='Actual (Valid)' if si == 0 else '',
                    zorder=6
                )

    if np.any(violations):
        violation_indices = np.where(violations)[0]
        segments = np.split(violation_indices, np.where(np.diff(violation_indices) != 1)[0] + 1)

        for si, seg in enumerate(segments):
            if len(seg) > 1:
                ax.plot(
                    actual_trajectory[seg, idx1],
                    actual_trajectory[seg, idx2],
                    'r-', linewidth=5, alpha=1.0,
                    label='Actual (Violation)' if si == 0 else '',
                    zorder=8
                )

            ax.scatter(
                actual_trajectory[seg, idx1],
                actual_trajectory[seg, idx2],
                c='red', s=120, marker='x', linewidths=4,
                alpha=0.9, zorder=10
            )

    ax.plot(
        actual_trajectory[0, idx1], actual_trajectory[0, idx2],
        'o', color='blue', markersize=16, label='Start',
        markeredgecolor='darkblue', markeredgewidth=3, zorder=15
    )
    ax.plot(
        actual_trajectory[-1, idx1], actual_trajectory[-1, idx2],
        '*', color='purple', markersize=22, label='Goal',
        markeredgecolor='indigo', markeredgewidth=2.5, zorder=15
    )

    num_violations = np.sum(violations)
    stats_text = (
        f"Points: {len(actual_trajectory)}\n"
        f"Violations: {num_violations} ({100*num_violations/len(violations):.1f}%)"
    )
    box_color = 'red' if num_violations > 0 else 'green'
    ax.text(
        0.02, 0.98, stats_text, transform=ax.transAxes,
        fontsize=11, verticalalignment='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.25,
                  edgecolor=box_color, linewidth=2)
    )

    ax.set_xlabel(f'{label1} Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{label2} Position (m)', fontsize=12, fontweight='bold')
    ax.set_title(f'{title} ({projection.upper()} plane)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # ---------------------------
    # RIGHT: delta visualization
    # ---------------------------
    delta_history = np.asarray(delta_history).flatten()
    t = np.arange(len(delta_history))

    axd.plot(t, delta_history, linewidth=2.8, label=r'$\delta_k$ used in MPC')

    if delta_full_history is not None:
        delta_full_history = np.asarray(delta_full_history).flatten()
        axd.plot(
            np.arange(len(delta_full_history)),
            delta_full_history,
            '--', linewidth=2, alpha=0.85,
            label=r'Warmup / $\delta_k^{full}$'
        )

    if delta_conf_history is not None:
        delta_conf_history = np.asarray(delta_conf_history).flatten()
        axd.plot(
            np.arange(len(delta_conf_history)),
            delta_conf_history,
            ':', linewidth=2.5, alpha=0.9,
            label=r'Conformal / $\delta_k^{conf}$'
        )

    if delta_ana_history is not None:
        delta_ana_history = np.asarray(delta_ana_history).flatten()
        axd.plot(
            np.arange(len(delta_ana_history)),
            delta_ana_history,
            '-.', linewidth=2, alpha=0.9,
            label=r'Analytical / $\delta_k^{ana}$'
        )

    if warmup_steps is not None:
        axd.axvline(
            warmup_steps, color='k', linestyle='--', linewidth=1.5,
            alpha=0.8, label='Warmup end'
        )

    axd.set_xlabel('Time step', fontsize=12, fontweight='bold')
    axd.set_ylabel(r'Disturbance tightening $\delta_k$', fontsize=12, fontweight='bold')
    axd.set_title(r'Disturbance-tightening history', fontsize=13, fontweight='bold')
    axd.grid(True, alpha=0.3)
    axd.legend(fontsize=10, loc='best', framealpha=0.9)

    dmin = float(np.min(delta_history)) if len(delta_history) > 0 else 0.0
    dmax = float(np.max(delta_history)) if len(delta_history) > 0 else 0.0
    dfin = float(delta_history[-1]) if len(delta_history) > 0 else 0.0
    delta_text = (
        rf'$\delta_{{\min}}$ = {dmin:.4f}' '\n'
        rf'$\delta_{{\max}}$ = {dmax:.4f}' '\n'
        rf'$\delta_{{final}}$ = {dfin:.4f}'
    )
    axd.text(
        0.02, 0.98, delta_text, transform=axd.transAxes,
        fontsize=11, verticalalignment='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.35,
                  edgecolor='gray', linewidth=1.5)
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")

    if show:
        plt.show()

    return fig, (ax, axd), violations, violation_info


def plot_all_projections_with_violations(actual_trajectory, reference_trajectory, 
                                         corridors, save_dir=None):
    """
    Create all three 2D projections in one figure.
    """
    
    violations, _ = check_trajectory_violations(actual_trajectory, corridors)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    projections = [('xy', 0, 1), ('xz', 0, 2), ('yz', 1, 2)]
    labels = [('X', 'Y'), ('X', 'Z'), ('Y', 'Z')]
    keys = [
        ('x_min', 'x_max', 'y_min', 'y_max'),
        ('x_min', 'x_max', 'z_min', 'z_max'),
        ('y_min', 'y_max', 'z_min', 'z_max')
    ]
    
    for ax, (proj, idx1, idx2), (lab1, lab2), key_set in zip(
            axes, projections, labels, keys):
        
        # Plot corridors
        for i, corridor in enumerate(corridors):
            color = 'lightblue' if i % 2 == 0 else 'lightgreen'
            edge = 'blue' if i % 2 == 0 else 'green'
            
            width = corridor[key_set[1]] - corridor[key_set[0]]
            height = corridor[key_set[3]] - corridor[key_set[2]]
            
            rect = plt.Rectangle(
                (corridor[key_set[0]], corridor[key_set[2]]),
                width, height,
                facecolor=color, edgecolor=edge,
                alpha=0.2, linewidth=1.5, linestyle='--', zorder=1
            )
            ax.add_patch(rect)
        
        # Reference trajectory
        ax.plot(reference_trajectory[:, idx1],
                reference_trajectory[:, idx2],
                'k--', linewidth=2, alpha=0.5, label='Reference', zorder=3)
        
        # Valid actual trajectory
        valid_mask = ~violations
        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            segments = np.split(valid_indices, np.where(np.diff(valid_indices) != 1)[0] + 1)
            
            for seg in segments:
                if len(seg) > 1:
                    ax.plot(actual_trajectory[seg, idx1],
                           actual_trajectory[seg, idx2],
                           'g-', linewidth=3, alpha=0.8,
                           label='Valid' if seg is segments[0] else '', zorder=5)
        
        # Violations
        if np.any(violations):
            violation_indices = np.where(violations)[0]
            segments = np.split(violation_indices, np.where(np.diff(violation_indices) != 1)[0] + 1)
            
            for seg in segments:
                if len(seg) > 1:
                    ax.plot(actual_trajectory[seg, idx1],
                           actual_trajectory[seg, idx2],
                           'r-', linewidth=4, alpha=1.0,
                           label='Violation' if seg is segments[0] else '', zorder=7)
        
        # Start and goal - FIXED
        ax.plot(actual_trajectory[0, idx1],
                actual_trajectory[0, idx2],
                'o', color='blue', markersize=13, 
                markeredgecolor='darkblue', markeredgewidth=2, zorder=10)
        
        ax.plot(actual_trajectory[-1, idx1],
                actual_trajectory[-1, idx2],
                '*', color='purple', markersize=18,  # Changed from 'p*'
                markeredgecolor='indigo', markeredgewidth=2, zorder=10)
        
        ax.set_xlabel(f'{lab1} (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'{lab2} (m)', fontsize=11, fontweight='bold')
        ax.set_title(f'{proj.upper()} Projection', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    num_violations = np.sum(violations)
    suptitle = f'Trajectory Violations - All Projections ({num_violations} violations, {100*num_violations/len(violations):.1f}%)'
    plt.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_dir:
        save_path = f"{save_dir}/violations_all_projections.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    plt.show()
    
    return fig, axes


def plot_all_projections_with_violations(actual_trajectory, reference_trajectory, 
                                         corridors, save_dir=None):
    """
    Create all three 2D projections in one figure.
    """
    
    violations, _ = check_trajectory_violations(actual_trajectory, corridors)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    projections = [('xy', 0, 1), ('xz', 0, 2), ('yz', 1, 2)]
    labels = [('X', 'Y'), ('X', 'Z'), ('Y', 'Z')]
    keys = [
        ('x_min', 'x_max', 'y_min', 'y_max'),
        ('x_min', 'x_max', 'z_min', 'z_max'),
        ('y_min', 'y_max', 'z_min', 'z_max')
    ]
    
    for ax, (proj, idx1, idx2), (lab1, lab2), key_set in zip(
            axes, projections, labels, keys):
        
        # Plot corridors
        for i, corridor in enumerate(corridors):
            color = 'lightblue' if i % 2 == 0 else 'lightgreen'
            edge = 'blue' if i % 2 == 0 else 'green'
            
            width = corridor[key_set[1]] - corridor[key_set[0]]
            height = corridor[key_set[3]] - corridor[key_set[2]]
            
            rect = plt.Rectangle(
                (corridor[key_set[0]], corridor[key_set[2]]),
                width, height,
                facecolor=color, edgecolor=edge,
                alpha=0.2, linewidth=1.5, linestyle='--', zorder=1
            )
            ax.add_patch(rect)
        
        # Reference trajectory
        ax.plot(reference_trajectory[:, idx1],
                reference_trajectory[:, idx2],
                'k--', linewidth=2, alpha=0.5, label='Reference', zorder=3)
        
        # Valid actual trajectory
        valid_mask = ~violations
        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            segments = np.split(valid_indices, np.where(np.diff(valid_indices) != 1)[0] + 1)
            
            for seg in segments:
                if len(seg) > 1:
                    ax.plot(actual_trajectory[seg, idx1],
                           actual_trajectory[seg, idx2],
                           'g-', linewidth=3, alpha=0.8,
                           label='Valid' if seg is segments[0] else '', zorder=5)
        
        # Violations
        if np.any(violations):
            violation_indices = np.where(violations)[0]
            segments = np.split(violation_indices, np.where(np.diff(violation_indices) != 1)[0] + 1)
            
            for seg in segments:
                if len(seg) > 1:
                    ax.plot(actual_trajectory[seg, idx1],
                           actual_trajectory[seg, idx2],
                           'r-', linewidth=4, alpha=1.0,
                           label='Violation' if seg is segments[0] else '', zorder=7)
        
        # Start and goal
        ax.plot(actual_trajectory[0, idx1],
                actual_trajectory[0, idx2],
                'bo', markersize=13, markeredgecolor='darkblue', 
                markeredgewidth=2, zorder=10)
        ax.plot(actual_trajectory[-1, idx1],
                actual_trajectory[-1, idx2],
                '*', markersize=18, color='purple', markeredgecolor='indigo', 
                markeredgewidth=2, zorder=10)
        
        ax.set_xlabel(f'{lab1} (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'{lab2} (m)', fontsize=11, fontweight='bold')
        ax.set_title(f'{proj.upper()} Projection', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    num_violations = np.sum(violations)
    suptitle = f'Trajectory Violations - All Projections ({num_violations} violations, {100*num_violations/len(violations):.1f}%)'
    plt.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_dir:
        save_path = f"{save_dir}/violations_all_projections.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    plt.show()
    
    return fig, axes


"""
###############################################################################################################
---------------------------------------------Debug Functions---------------------------------------------------
###############################################################################################################
 """


def debug_corridor_constraints(solver, mpc, corridors, q_ref_trajectory, 
                               robot, num_joints, x_min_global, x_max_global, i=0):
    """
    Debug corridor constraints at a specific time step.
    
    Args:
        solver: Acados solver
        mpc: MPC controller
        corridors: List of corridors
        q_ref_trajectory: Reference trajectory
        robot: Robot object
        num_joints: Number of joints
        i: Time step to debug (default 0)
    """
    
    print("\n" + "="*70)
    print(f"DEBUGGING CORRIDOR CONSTRAINTS AT STEP {i}")
    print("="*70)
    
    # Current state
    q_current = q_ref_trajectory[:, i]
    print(f"\nCurrent state (first {num_joints} are joint angles):")
    print(f"  q_current: {q_current[:num_joints]}")
    
    # Current end-effector position
    T_current = robot.fkine(q_current[:num_joints])
    p_current = np.array(T_current)[:3, 3]
    print(f"\nCurrent end-effector position:")
    print(f"  p_current: {p_current}")
    
    # Check each stage
    print(f"\nChecking {mpc.N_horizon} MPC stages:")
    print("-" * 70)
    
    for stage in range(mpc.N_horizon):
        print(f"\nStage {stage}:")
        
        # Reference for this stage
        ref_idx = min(i + stage, q_ref_trajectory.shape[1] - 1)
        q_ref = q_ref_trajectory[:, ref_idx]
        
        # Get Cartesian corridor
        x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c = \
            get_cartesian_corridor_for_stage(corridors, i, stage)
        
        print(f"  Cartesian corridor:")
        print(f"    x: [{x_min_c:.4f}, {x_max_c:.4f}] (width: {x_max_c-x_min_c:.4f})")
        print(f"    y: [{y_min_c:.4f}, {y_max_c:.4f}] (width: {y_max_c-y_min_c:.4f})")
        print(f"    z: [{z_min_c:.4f}, {z_max_c:.4f}] (width: {z_max_c-z_min_c:.4f})")
        
        # Check if reference end-effector is in corridor
        T_ref = robot.fkine(q_ref[:num_joints])
        p_ref = np.array(T_ref)[:3, 3]
        
        in_corridor = (x_min_c <= p_ref[0] <= x_max_c and
                      y_min_c <= p_ref[1] <= y_max_c and
                      z_min_c <= p_ref[2] <= z_max_c)
        
        print(f"  Reference end-effector: {p_ref}")
        print(f"  In corridor: {'✓ YES' if in_corridor else '✗ NO'}")
        
        if not in_corridor:
            print(f"  ⚠ PROBLEM: Reference is outside corridor!")
            print(f"    x violation: {max(0, x_min_c - p_ref[0], p_ref[0] - x_max_c):.4f}")
            print(f"    y violation: {max(0, y_min_c - p_ref[1], p_ref[1] - y_max_c):.4f}")
            print(f"    z violation: {max(0, z_min_c - p_ref[2], p_ref[2] - z_max_c):.4f}")
        
        # Convert to joint bounds
        q_min, q_max = cartesian_to_joint_bounds_linear(
            x_min_c, x_max_c, y_min_c, y_max_c, z_min_c, z_max_c,
            robot, q_ref, num_joints,x_min_global, x_max_global
        )
        
        print(f"  Joint bounds (first {num_joints}):")
        for j in range(num_joints):
            width = q_max[j] - q_min[j]
            print(f"    Joint {j}: [{q_min[j]:+.4f}, {q_max[j]:+.4f}] "
                  f"(width: {width:.4f}, ref: {q_ref[j]:+.4f})")
            
            # Check if reference is feasible
            if not (q_min[j] <= q_ref[j] <= q_max[j]):
                print(f"      ⚠ Reference outside bounds!")
    
    print("\n" + "="*70 + "\n")


