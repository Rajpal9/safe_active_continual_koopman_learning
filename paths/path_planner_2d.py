from paths.rrt_planner import RRTStarPlanner
import numpy as np
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from dataclasses import dataclass, field
from typing import Optional, List
import os

def plan_reference_trajectory(config):
    """Plan reference trajectory using existing QuadSim trajectory generator"""
    print("\n" + "="*70)
    print("REFERENCE TRAJECTORY PLANNING")
    print("="*70)
    
    # Get waypoints from RRT if obstacles exist
    if len(config.obstacles) > 0:
        print("Planning path around obstacles...")
        
        planning_obstacles = [
            {'center': obs['center'], 
             'radius': obs['radius'] + obs['safety_margin']} 
            for obs in config.obstacles
        ]
        
        rrt_planner = RRTStarPlanner(
            start=config.start_pos,
            goal=config.goal_pos,
            obstacles=planning_obstacles,
            bounds=config.workspace_bounds,
            max_iter=3000
        )
        
        waypoints_2d = rrt_planner.plan()
        
        if waypoints_2d is None:
            print("⚠️  RRT failed, using direct line")
            waypoints_2d = np.array([config.start_pos, config.goal_pos])
        
        # Force exact endpoints
        waypoints_2d[0] = config.start_pos
        waypoints_2d[-1] = config.goal_pos
        
        print(f"  RRT found {len(waypoints_2d)} waypoints")
        
        # ===== INTERPOLATE TO ADD MORE WAYPOINTS =====
        if len(waypoints_2d) < 15:
            from scipy.interpolate import interp1d
            
            # Compute cumulative arc length
            distances = [0]
            for i in range(len(waypoints_2d) - 1):
                dist = np.linalg.norm(waypoints_2d[i+1] - waypoints_2d[i])
                distances.append(distances[-1] + dist)
            
            distances = np.array(distances)
            
            # Create interpolation functions for y and z
            interp_y = interp1d(distances, waypoints_2d[:, 0], kind='linear')
            interp_z = interp1d(distances, waypoints_2d[:, 1], kind='linear')
            
            # Sample at regular intervals along path
            n_dense = 15  # Target number of waypoints
            distances_dense = np.linspace(0, distances[-1], n_dense)
            
            waypoints_2d_dense = np.zeros((n_dense, 2))
            waypoints_2d_dense[:, 0] = interp_y(distances_dense)
            waypoints_2d_dense[:, 1] = interp_z(distances_dense)
            
            # Force exact endpoints again (interpolation might have tiny errors)
            waypoints_2d_dense[0] = config.start_pos
            waypoints_2d_dense[-1] = config.goal_pos
            
            waypoints_2d = waypoints_2d_dense
            print(f"  Interpolated to {len(waypoints_2d)} waypoints")
            print(f"\n  DEBUG: Checking interpolated waypoints")
        print(f"    First waypoint: y={waypoints_2d[0, 0]:.6f}, z={waypoints_2d[0, 1]:.6f}")
        print(f"    Expected:       y={config.start_pos[0]:.6f}, z={config.start_pos[1]:.6f}")
        print(f"    Match: {np.allclose(waypoints_2d[0], config.start_pos)}")
        
        print(f"    Last waypoint:  y={waypoints_2d[-1, 0]:.6f}, z={waypoints_2d[-1, 1]:.6f}")
        print(f"    Expected:       y={config.goal_pos[0]:.6f}, z={config.goal_pos[1]:.6f}")
        print(f"    Match: {np.allclose(waypoints_2d[-1], config.goal_pos)}")
        
        print(f"    Middle waypoint: y={waypoints_2d[12, 0]:.3f}, z={waypoints_2d[12, 1]:.3f}")
        
        # Check for any NaN or inf
        if np.any(np.isnan(waypoints_2d)) or np.any(np.isinf(waypoints_2d)):
            print("    ⚠️ WARNING: NaN or Inf detected in waypoints!")
        # ===== END DEBUG =====
        
        # Convert to 3D format: [x=0, y, z]
        n_waypoints = len(waypoints_2d)
        waypoints = np.zeros((n_waypoints, 3))
        waypoints[:, 0] = 0.0  # x = 0 (like lemniscate)
        waypoints[:, 1] = waypoints_2d[:, 0]  # y
        waypoints[:, 2] = waypoints_2d[:, 1]  # z

            # ===== ADD THIS DEBUG TOO =====
        print(f"\n  DEBUG: After converting to 3D")
        print(f"    First waypoint: x={waypoints[0, 0]:.1f}, y={waypoints[0, 1]:.6f}, z={waypoints[0, 2]:.6f}")
        print(f"    Last waypoint:  x={waypoints[-1, 0]:.1f}, y={waypoints[-1, 1]:.6f}, z={waypoints[-1, 2]:.6f}")
        # ===== END DEBUG =====
        
        print(f"✓ Found path with {len(waypoints)} waypoints")
        print(f"  Waypoints shape: {waypoints.shape}")
        print(f"  Start: x={waypoints[0, 0]:.1f}, y={waypoints[0, 1]:.3f}, z={waypoints[0, 2]:.3f}")
        print(f"  Goal: x={waypoints[-1, 0]:.1f}, y={waypoints[-1, 1]:.3f}, z={waypoints[-1, 2]:.3f}")
        
    else:
        print("No obstacles - creating direct path")
        
        # Even for direct path, add intermediate waypoints
        n_direct = 5
        waypoints_2d = np.zeros((n_direct, 2))
        waypoints_2d[:, 0] = np.linspace(config.start_pos[0], config.goal_pos[0], n_direct)
        waypoints_2d[:, 1] = np.linspace(config.start_pos[1], config.goal_pos[1], n_direct)
        
        waypoints = np.zeros((n_direct, 3))
        waypoints[:, 0] = 0.0
        waypoints[:, 1] = waypoints_2d[:, 0]
        waypoints[:, 2] = waypoints_2d[:, 1]
        
        print(f"✓ Direct path with {len(waypoints)} waypoints")
    
    print("="*70 + "\n")
    
    return waypoints

"""
Visualization for planar quadrotor obstacle avoidance.
Shows trajectory, obstacles, corridors, and collision detection.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.collections import LineCollection


def check_collision_with_obstacles(trajectory, obstacles):
    """
    Check which trajectory points collide with obstacles.
    
    Args:
        trajectory: (N, 2) array of [y, z] positions
        obstacles: List of obstacle dicts with 'center', 'radius', 'safety_margin'
    
    Returns:
        collisions: (N,) boolean array, True where collision occurs
        collision_info: List of dicts with collision details
    """
    
    N = len(trajectory)
    collisions = np.zeros(N, dtype=bool)
    collision_info = []
    
    for i in range(N):
        pos = trajectory[i]  # [y, z]
        
        for obs_idx, obstacle in enumerate(obstacles):
            center = obstacle['center']
            radius = obstacle['radius']
            safety = obstacle['safety_margin']
            total_radius = radius + safety
            
            # Distance from trajectory point to obstacle center
            distance = np.linalg.norm(pos - center)
            
            if distance < total_radius:
                collisions[i] = True
                
                penetration = total_radius - distance
                collision_info.append({
                    'trajectory_idx': i,
                    'obstacle_idx': obs_idx,
                    'position': pos,
                    'obstacle_center': center,
                    'distance': distance,
                    'penetration': penetration
                })
                break  # Only record first collision at each point
    
    return collisions, collision_info


def plot_quadrotor_obstacle_avoidance(actual_trajectory, reference_trajectory, 
                                      obstacles, corridors=None,
                                      delta_tight_history=None,
                                      title="Quadrotor Obstacle Avoidance",
                                      save_path=None, show=True):
    """
    Comprehensive 2D plot for planar quadrotor obstacle avoidance.
    
    Args:
        actual_trajectory:   (N, 2) or (N, 6) array - actual [y, z] or full state
        reference_trajectory:(N, 2) or (N, 6) array - reference [y, z] or full state
        obstacles:           List of obstacle dicts with 'center', 'radius', 'safety_margin'
        corridors:           Optional list of corridor dicts
        delta_tight_history: Optional list/array of delta_tight values (one per timestep)
                             from DisturbanceTightening.history_delta.
                             When provided, adds:
                               - Trajectory coloured by delta_tight magnitude
                               - Tightened obstacle rings at each timestep
                               - A standalone delta_tight evolution subplot
        title:               Plot title
        save_path:           Optional save path
        show:                Whether to display
    """

    # Extract positions if full state given
    if actual_trajectory.shape[1] > 2:
        actual_pos = actual_trajectory[:, :2]
    else:
        actual_pos = actual_trajectory

    if reference_trajectory.shape[1] > 2:
        ref_pos = reference_trajectory[:, :2]
    else:
        ref_pos = reference_trajectory

    # Align delta_tight_history length to trajectory length
    use_tightening = delta_tight_history is not None and len(delta_tight_history) > 0
    if use_tightening:
        dt_hist = np.array(delta_tight_history, dtype=float)
        # Trim or pad to match actual_pos length
        T = min(len(actual_pos), len(dt_hist))
        actual_pos_plot = actual_pos[:T]
        dt_hist         = dt_hist[:T]
    else:
        actual_pos_plot = actual_pos
        T               = len(actual_pos)

    # Check collisions
    collisions, collision_info = check_collision_with_obstacles(actual_pos_plot, obstacles)

    num_collisions = np.sum(collisions)
    print(f"\n{'='*70}")
    print(f"COLLISION CHECK")
    print(f"{'='*70}")
    print(f"Total points: {len(actual_pos_plot)}")
    print(f"Collisions:   {num_collisions} ({100*num_collisions/len(collisions):.1f}%)")
    if num_collisions > 0:
        print(f"\nFirst 5 collisions:")
        for info in collision_info[:5]:
            print(f"  Step {info['trajectory_idx']}: Penetration {info['penetration']:.4f}m")
    else:
        print("✓ No collisions detected!")
    print(f"{'='*70}\n")

    # -----------------------------------------------------------------------
    # Figure layout: main trajectory plot + optional delta_tight subplot
    # -----------------------------------------------------------------------
    if use_tightening:
        # Figure 1: trajectory + colorbar
        fig = plt.figure(figsize=(14, 11))
        gs  = fig.add_gridspec(2, 1, height_ratios=[1, 0.04], hspace=0.12)
        ax    = fig.add_subplot(gs[0])
        ax_cb = fig.add_subplot(gs[1])
        # Figure 2: delta_tight evolution (populated in section 7)
        fig_dt, ax_dt = plt.subplots(figsize=(14, 4))
    else:
        fig, ax = plt.subplots(figsize=(14, 10))

    # ========================================================================
    # 1. CORRIDORS
    # ========================================================================
    if corridors is not None:
        for i, corridor in enumerate(corridors):
            color = 'lightblue' if i % 2 == 0 else 'lightgreen'
            edge  = 'blue'      if i % 2 == 0 else 'green'
            width  = corridor['y_max'] - corridor['y_min']
            height = corridor['z_max'] - corridor['z_min']
            rect = Rectangle((corridor['y_min'], corridor['z_min']),
                              width, height,
                              facecolor=color, edgecolor=edge,
                              alpha=0.15, linewidth=1.5, linestyle='--',
                              label='Safe Corridor' if i == 0 else '', zorder=1)
            ax.add_patch(rect)

    # ========================================================================
    # 2. OBSTACLES — nominal rings + animated tightening envelope
    # ========================================================================
    for i, obstacle in enumerate(obstacles):
        center        = obstacle['center']
        radius        = obstacle['radius']
        safety_margin = obstacle.get('safety_margin', 0.0)
        d_nominal     = radius + safety_margin

        # Core obstacle
        ax.add_patch(Circle(center, radius,
                            facecolor='red', edgecolor='darkred',
                            alpha=0.7, linewidth=2,
                            label='Obstacle' if i == 0 else '', zorder=5))

        # Nominal safety margin
        if safety_margin > 0:
            ax.add_patch(Circle(center, d_nominal,
                                facecolor='none', edgecolor='pink',
                                alpha=0.5, linewidth=2, linestyle='--',
                                label='Safety Margin' if i == 0 else '', zorder=4))

        ax.text(center[0], center[1], f'Obs {i+1}',
                ha='center', va='center', fontsize=9, fontweight='bold',
                color='white', zorder=6)

        # --- Tightening envelope: shade between nominal and max-tightened ring
        if use_tightening:
            dt_max   = float(dt_hist.max())
            dt_final = float(dt_hist[-1])

            # Max tightening ring (start of trajectory, largest uncertainty)
            ax.add_patch(Circle(center, d_nominal + dt_max,
                                facecolor='orange', edgecolor='darkorange',
                                alpha=0.12, linewidth=1.5, linestyle=':',
                                label='Max tightening (t=0)' if i == 0 else '',
                                zorder=3))

            # Final tightening ring (end of trajectory, smallest uncertainty)
            ax.add_patch(Circle(center, d_nominal + dt_final,
                                facecolor='gold', edgecolor='goldenrod',
                                alpha=0.25, linewidth=2, linestyle='-.',
                                label='Final tightening' if i == 0 else '',
                                zorder=3))

            # Annotate shrinkage on first obstacle only
            if i == 0 and dt_max > 1e-4:
                shrink_pct = 100.0 * (dt_max - dt_final) / dt_max
                ax.annotate(
                    f'Δ shrinks {shrink_pct:.0f}%',
                    xy=(center[0] + d_nominal + dt_final, center[1]),
                    xytext=(center[0] + d_nominal + dt_max + 0.15, center[1] + 0.15),
                    fontsize=8, color='darkorange', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='darkorange', lw=1.5),
                    zorder=20
                )

    # ========================================================================
    # 3. REFERENCE TRAJECTORY
    # ========================================================================
    ax.plot(ref_pos[:, 0], ref_pos[:, 1],
            'k--', linewidth=2.5, alpha=0.6, label='Reference', zorder=7)
    n_wp = min(20, len(ref_pos))
    wp_idx = np.linspace(0, len(ref_pos)-1, n_wp, dtype=int)
    ax.plot(ref_pos[wp_idx, 0], ref_pos[wp_idx, 1],
            'ko', markersize=5, alpha=0.4, zorder=8)

    # ========================================================================
    # 4. ACTUAL TRAJECTORY
    #    - If delta_tight provided: colour by delta_tight magnitude (viridis_r)
    #    - Otherwise: green/red as before
    # ========================================================================
    if use_tightening:
        # Colour each segment by its delta_tight value
        from matplotlib.collections import LineCollection
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        points  = actual_pos_plot.reshape(-1, 1, 2)
        segs    = np.concatenate([points[:-1], points[1:]], axis=1)
        norm    = Normalize(vmin=dt_hist.min(), vmax=dt_hist.max())
        cmap    = plt.cm.plasma_r   # bright=high uncertainty, dark=low uncertainty
        lc      = LineCollection(segs, cmap=cmap, norm=norm,
                                 linewidth=4, alpha=0.9, zorder=10)
        lc.set_array(dt_hist[:-1])
        ax.add_collection(lc)

        # Colorbar in the dedicated thin axes
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = plt.colorbar(sm, cax=ax_cb, orientation='horizontal')
        cb.set_label('delta_tight  (tightening magnitude)', fontsize=10)
        cb.ax.tick_params(labelsize=9)

        # Still overlay collision markers on top
        if np.any(collisions):
            coll_idx = np.where(collisions)[0]
            ax.scatter(actual_pos_plot[coll_idx, 0], actual_pos_plot[coll_idx, 1],
                       c='red', s=150, marker='x', linewidths=4,
                       alpha=0.95, zorder=13, label='COLLISION')

    else:
        # Original green/red colouring
        valid_mask = ~collisions
        if np.any(valid_mask):
            vidx = np.where(valid_mask)[0]
            segs = np.split(vidx, np.where(np.diff(vidx) != 1)[0] + 1)
            for seg in segs:
                if len(seg) > 1:
                    ax.plot(actual_pos_plot[seg, 0], actual_pos_plot[seg, 1],
                            'g-', linewidth=4, alpha=0.9,
                            label='Actual (Safe)' if seg is segs[0] else '',
                            zorder=10)

        if np.any(collisions):
            cidx = np.where(collisions)[0]
            segs = np.split(cidx, np.where(np.diff(cidx) != 1)[0] + 1)
            for seg in segs:
                if len(seg) > 0:
                    ax.plot(actual_pos_plot[seg, 0], actual_pos_plot[seg, 1],
                            'r-', linewidth=6, alpha=1.0,
                            label='Actual (COLLISION!)' if seg is segs[0] else '',
                            zorder=12)
                    ax.scatter(actual_pos_plot[seg, 0], actual_pos_plot[seg, 1],
                               c='red', s=150, marker='x', linewidths=4,
                               alpha=0.95, zorder=13)

    # ========================================================================
    # 5. START / GOAL
    # ========================================================================
    ax.plot(actual_pos_plot[0, 0], actual_pos_plot[0, 1],
            'o', color='blue', markersize=18, label='Start',
            markeredgecolor='darkblue', markeredgewidth=3, zorder=15)
    ax.plot(actual_pos_plot[-1, 0], actual_pos_plot[-1, 1],
            '*', color='purple', markersize=24, label='Goal',
            markeredgecolor='indigo', markeredgewidth=3, zorder=15)

    # ========================================================================
    # 6. FORMATTING — main axis
    # ========================================================================
    ax.set_xlabel('Y Position (m)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Z Position (m)', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.legend(fontsize=10, loc='best', framealpha=0.95, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal')

    box_color  = 'red' if num_collisions > 0 else 'green'
    stats_text = (
        f"Trajectory Points: {len(actual_pos_plot)}\n"
        f"Obstacles: {len(obstacles)}\n"
        f"Collisions: {num_collisions} ({100*num_collisions/len(collisions):.1f}%)"
    )
    if use_tightening:
        stats_text += (
            f"\ndelta_tight init:  {dt_hist[0]:.4f} m"
            f"\ndelta_tight final: {dt_hist[-1]:.4f} m"
            f"\nShrinkage: {100*(dt_hist[0]-dt_hist[-1])/max(dt_hist[0],1e-9):.1f}%"
        )

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.3,
                      edgecolor=box_color, linewidth=3))

    # ========================================================================
    # 7. DELTA_TIGHT EVOLUTION SUBPLOT
    # ========================================================================
    if use_tightening:
        timesteps = np.arange(len(dt_hist))

        # Retrieve ana/conf histories from tightener if available
        # (passed as delta_tight_history — full object not passed here, so we
        #  just plot the combined delta_tight; caller can pass ana/conf too)
        ax_dt.plot(timesteps, dt_hist, color='darkorange', linewidth=2,
                   label='delta_tight (hybrid)', zorder=3)
        ax_dt.fill_between(timesteps, 0, dt_hist,
                           color='orange', alpha=0.2, zorder=2)

        # Mark where analytical vs conformal dominates if both available
        # (requires caller to pass them — handled gracefully if not)

        ax_dt.axhline(y=dt_hist[-1], color='goldenrod', linewidth=1,
                      linestyle='--', alpha=0.7, label=f'Final: {dt_hist[-1]:.4f}')
        ax_dt.axhline(y=dt_hist[0],  color='red',       linewidth=1,
                      linestyle='--', alpha=0.5, label=f'Init:  {dt_hist[0]:.4f}')

        # Shade adapt_window warmup region
        if len(dt_hist) > 5:
            warmup = np.argmax(dt_hist < dt_hist[0] * 0.99)
            if warmup > 0:
                ax_dt.axvspan(0, warmup, color='gray', alpha=0.1,
                              label='Warmup (conformal init)')

        ax_dt.set_xlabel('Timestep k', fontsize=11)
        ax_dt.set_ylabel('delta_tight (m)', fontsize=11)
        ax_dt.set_title('Uncertainty Envelope Evolution — CBF Tightening Decay',
                        fontsize=11, fontweight='bold')
        ax_dt.legend(fontsize=9, loc='upper right', ncol=3)
        ax_dt.grid(True, alpha=0.3, linestyle='--')
        ax_dt.set_xlim(0, len(dt_hist))
        ax_dt.set_ylim(bottom=0)

    # NEW
    fig.tight_layout()

    if save_path:
        # Trajectory figure
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Trajectory saved to {save_path}")

        # Delta-tight figure (insert _delta suffix before extension)
        if use_tightening:
            base, ext = os.path.splitext(save_path)
            dt_path = f"{base}_delta{ext}"
            fig_dt.tight_layout()
            fig_dt.savefig(dt_path, dpi=300, bbox_inches='tight')
            print(f"✓ Delta-tight saved to {dt_path}")
    elif use_tightening:
        fig_dt.tight_layout()

    if show:
        fig.show() if not plt.isinteractive() else plt.show()
        if use_tightening:
            fig_dt.show() if not plt.isinteractive() else plt.show()

    if use_tightening:
        return fig, fig_dt, ax, collisions, collision_info
    return fig, ax, collisions, collision_info



def plot_collision_timeline(actual_trajectory, obstacles, 
                            title="Collision Timeline",
                            save_path=None, show=True):
    """
    Plot collision status over time.
    
    Args:
        actual_trajectory: (N, 2) or (N, 6) trajectory
        obstacles: List of obstacle dicts
        title: Plot title
        save_path: Optional save path
        show: Whether to display
    """
    
    # Extract positions
    if actual_trajectory.shape[1] > 2:
        actual_pos = actual_trajectory[:, :2]
    else:
        actual_pos = actual_trajectory
    
    # Check collisions
    collisions, _ = check_collision_with_obstacles(actual_pos, obstacles)
    
    # Calculate distance to nearest obstacle at each point
    N = len(actual_pos)
    min_distances = np.zeros(N)
    
    for i in range(N):
        pos = actual_pos[i]
        distances = []
        
        for obstacle in obstacles:
            center = obstacle['center']
            radius = obstacle['radius']
            safety = obstacle['safety_margin']
            
            dist_to_surface = np.linalg.norm(pos - center) - (radius + safety)
            distances.append(dist_to_surface)
        
        min_distances[i] = min(distances)
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Top plot: Distance to nearest obstacle
    time_steps = np.arange(N)
    
    # Color code by collision
    colors = ['red' if c else 'green' for c in collisions]
    ax1.scatter(time_steps, min_distances, c=colors, s=10, alpha=0.6)
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=2, 
                label='Collision Boundary', alpha=0.7)
    ax1.fill_between(time_steps, -0.5, 0, color='red', alpha=0.1)
    ax1.set_ylabel('Distance to Nearest Obstacle (m)', fontsize=11, fontweight='bold')
    ax1.set_title('Minimum Clearance Over Time', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Bottom plot: Collision indicator
    collision_signal = collisions.astype(float)
    ax2.fill_between(time_steps, 0, collision_signal, 
                     color='red', alpha=0.6, label='Collision')
    ax2.set_ylabel('Collision', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Time Step', fontsize=11, fontweight='bold')
    ax2.set_ylim([-0.1, 1.1])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Safe', 'Collision'])
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig, (ax1, ax2)


def plot_quadrotor_comparison(actual_trajectory, reference_trajectory,
                              obstacles, corridors=None,
                              save_dir=None):
    """
    Create comprehensive comparison plots.
    
    Args:
        actual_trajectory: Actual trajectory
        reference_trajectory: Reference trajectory  
        obstacles: List of obstacles
        corridors: Optional corridors
        save_dir: Directory to save plots
    """
    
    # Main obstacle avoidance plot
    fig1, ax1, collisions, info = plot_quadrotor_obstacle_avoidance(
        actual_trajectory, reference_trajectory, obstacles, corridors,
        title="Quadrotor Obstacle Avoidance - Trajectory View",
        save_path=f"{save_dir}/obstacle_avoidance_main.png" if save_dir else None,
        show=False
    )
    
    # Timeline plot
    fig2, axes2 = plot_collision_timeline(
        actual_trajectory, obstacles,
        title="Collision Analysis Over Time",
        save_path=f"{save_dir}/collision_timeline.png" if save_dir else None,
        show=False
    )
    
    plt.show()
    
    return fig1, fig2


"""
plot_quadrotor_multi.py
=======================
Extended plotting utilities for multi-quadrotor scenarios with dynamic obstacles.

Extends the original single-quad static-obstacle functions to support:
  - Arbitrary number of quadrotors, each with its own trajectory and delta history
  - Dynamic obstacles with time-varying positions (trajectories over time)
  - Inter-agent distance monitoring
  - Per-agent collision timeline

Public API
----------
plot_quadrotor_multi_agent(
    quad_data,                  # list of QuadData
    static_obstacles,           # list of static obstacle dicts
    dynamic_obstacle_trajs,     # list of DynamicObstacle (optional)
    corridors=None,
    title=..., save_path=None, show=True
)

plot_collision_timeline_multi(
    quad_data,
    static_obstacles,
    dynamic_obstacle_trajs=None,
    title=..., save_path=None, show=True
)

Data structures
---------------
QuadData  -- dataclass holding one quadrotor's trajectory, reference, delta history, label, color
DynamicObstacle -- dataclass holding a moving obstacle's position history, radius, safety_margin
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from dataclasses import dataclass, field
from typing import Optional, List


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class QuadData:
    """
    All data for one quadrotor agent.

    Parameters
    ----------
    actual_trajectory   : (T, 2) or (T, 6) array  -- actual [y, z] or full state
    reference_trajectory: (T, 2) or (T, 6) array  -- reference trajectory
    label               : str                      -- e.g. 'Agent 1'
    color               : str                      -- matplotlib color
    delta_history       : list or None             -- per-step delta_tight values
    marker              : str                      -- start/goal marker style
    """
    actual_trajectory:    np.ndarray
    reference_trajectory: np.ndarray
    label:                str              = 'Agent'
    color:                str              = 'tab:blue'
    delta_history:        Optional[list]   = None
    marker:               str              = 'o'

    def get_pos(self) -> np.ndarray:
        t = np.asarray(self.actual_trajectory)
        return t[:, :2] if t.shape[1] > 2 else t

    def get_ref(self) -> np.ndarray:
        r = np.asarray(self.reference_trajectory)
        return r[:, :2] if r.shape[1] > 2 else r


@dataclass
class DynamicObstacle:
    """
    A moving obstacle described by its position history.

    Parameters
    ----------
    position_history : (T, 2) array  -- [y, z] at each timestep
    radius           : float
    safety_margin    : float
    label            : str
    color            : str
    """
    position_history: np.ndarray
    radius:           float         = 0.3
    safety_margin:    float         = 0.1
    label:            str           = 'Dynamic Obs'
    color:            str           = 'darkorange'

    def get_pos(self) -> np.ndarray:
        return np.asarray(self.position_history)[:, :2]

    def at(self, t: int) -> np.ndarray:
        """Position at timestep t (clamped to last known)."""
        pos = self.get_pos()
        t   = min(t, len(pos) - 1)
        return pos[t]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_collisions_full(pos: np.ndarray,
                           static_obstacles: list,
                           dynamic_obs: Optional[List[DynamicObstacle]] = None):
    """
    Return boolean collision array and list of info dicts.
    Checks both static and (optionally) dynamic obstacles.
    """
    N          = len(pos)
    collisions = np.zeros(N, dtype=bool)
    info       = []

    for i in range(N):
        p = pos[i]

        # Static
        for obs in static_obstacles:
            c      = np.asarray(obs['center'])
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            pen    = d_safe - np.linalg.norm(p - c)
            if pen > 0:
                collisions[i] = True
                info.append({'trajectory_idx': i,
                             'penetration': pen,
                             'type': 'static'})

        # Dynamic
        if dynamic_obs:
            for dobs in dynamic_obs:
                c      = dobs.at(i)
                d_safe = dobs.radius + dobs.safety_margin
                pen    = d_safe - np.linalg.norm(p - c)
                if pen > 0:
                    collisions[i] = True
                    info.append({'trajectory_idx': i,
                                 'penetration': pen,
                                 'type': 'dynamic'})

    return collisions, info


def _min_clearance(pos: np.ndarray,
                   static_obstacles: list,
                   dynamic_obs: Optional[List[DynamicObstacle]] = None) -> np.ndarray:
    """Return minimum signed clearance to any obstacle at each timestep."""
    N       = len(pos)
    min_cl  = np.full(N, np.inf)

    for i in range(N):
        p = pos[i]
        for obs in static_obstacles:
            c      = np.asarray(obs['center'])
            d_safe = obs['radius'] + obs.get('safety_margin', 0.0)
            cl     = np.linalg.norm(p - c) - d_safe
            min_cl[i] = min(min_cl[i], cl)

        if dynamic_obs:
            for dobs in dynamic_obs:
                c      = dobs.at(i)
                d_safe = dobs.radius + dobs.safety_margin
                cl     = np.linalg.norm(p - c) - d_safe
                min_cl[i] = min(min_cl[i], cl)

    return min_cl


def _draw_static_obstacles(ax, obstacles, use_tightening=False,
                           dt_max=0.0, dt_final=0.0):
    """Draw static obstacles with optional tightening rings."""
    for i, obs in enumerate(obstacles):
        center        = np.asarray(obs['center'])
        radius        = obs['radius']
        safety_margin = obs.get('safety_margin', 0.0)
        d_nominal     = radius + safety_margin

        ax.add_patch(Circle(center, radius,
                            facecolor='red', edgecolor='darkred',
                            alpha=0.7, linewidth=2,
                            label='Static Obstacle' if i == 0 else '',
                            zorder=5))
        if safety_margin > 0:
            ax.add_patch(Circle(center, d_nominal,
                                facecolor='none', edgecolor='salmon',
                                alpha=0.5, linewidth=1.5, linestyle='--',
                                label='Safety Margin' if i == 0 else '',
                                zorder=4))
        ax.text(center[0], center[1], f'S{i+1}',
                ha='center', va='center', fontsize=8,
                fontweight='bold', color='white', zorder=6)

        if use_tightening and dt_max > 1e-6:
            ax.add_patch(Circle(center, d_nominal + dt_max,
                                facecolor='orange', edgecolor='darkorange',
                                alpha=0.10, linewidth=1.2, linestyle=':',
                                label='Max tightening' if i == 0 else '',
                                zorder=3))
            ax.add_patch(Circle(center, d_nominal + dt_final,
                                facecolor='gold', edgecolor='goldenrod',
                                alpha=0.18, linewidth=1.5, linestyle='-.',
                                label='Final tightening' if i == 0 else '',
                                zorder=3))


def _draw_dynamic_obstacles(ax, dynamic_obs: List[DynamicObstacle],
                            T_total: int, alpha_trail=0.25):
    """
    Draw dynamic obstacles:
      - Ghost trail showing movement over time
      - Final position as solid circle
      - Arrow indicating direction of travel
    """
    for k, dobs in enumerate(dynamic_obs):
        pos    = dobs.get_pos()
        T      = min(len(pos), T_total)
        d_safe = dobs.radius + dobs.safety_margin

        # Trail: faded circles at regular intervals
        n_ghosts = min(8, T)
        ghost_idx = np.linspace(0, T - 1, n_ghosts, dtype=int)
        for gi, tidx in enumerate(ghost_idx):
            alpha = alpha_trail * (gi + 1) / n_ghosts
            ax.add_patch(Circle(pos[tidx], dobs.radius,
                                facecolor=dobs.color, edgecolor=dobs.color,
                                alpha=alpha, linewidth=0,
                                zorder=4))

        # Path line
        ax.plot(pos[:T, 0], pos[:T, 1],
                color=dobs.color, linewidth=1.5,
                linestyle=':', alpha=0.5, zorder=4)

        # Final position
        ax.add_patch(Circle(pos[T-1], dobs.radius,
                            facecolor=dobs.color, edgecolor='black',
                            alpha=0.8, linewidth=1.5,
                            label=f'{dobs.label}' if k == 0 else '',
                            zorder=6))
        ax.add_patch(Circle(pos[T-1], d_safe,
                            facecolor='none', edgecolor=dobs.color,
                            alpha=0.4, linewidth=1.2, linestyle='--',
                            zorder=5))

        # Direction arrow
        if T > 5:
            dy = pos[T-1] - pos[max(0, T-5)]
            if np.linalg.norm(dy) > 1e-4:
                dy_n = dy / np.linalg.norm(dy) * (dobs.radius * 1.8)
                ax.annotate('',
                            xy=pos[T-1] + dy_n,
                            xytext=pos[T-1],
                            arrowprops=dict(arrowstyle='->', color=dobs.color,
                                           lw=2.0),
                            zorder=7)

        ax.text(pos[T-1, 0], pos[T-1, 1], f'D{k+1}',
                ha='center', va='center', fontsize=8,
                fontweight='bold', color='white', zorder=8)


def _draw_quad_trajectory(ax, qd: QuadData,
                          collisions: np.ndarray,
                          use_delta: bool = False):
    """Draw one quadrotor's trajectory, coloured by delta if available."""
    pos = qd.get_pos()
    ref = qd.get_ref()

    # Reference
    ax.plot(ref[:, 0], ref[:, 1],
            linestyle='--', color=qd.color, linewidth=1.5,
            alpha=0.45, label=f'{qd.label} Ref', zorder=7)

    if use_delta and qd.delta_history is not None:
        dt = np.array(qd.delta_history, dtype=float)
        T  = min(len(pos), len(dt))
        pts  = pos[:T].reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        norm = Normalize(vmin=dt[:T].min(), vmax=max(dt[:T].max(), 1e-9))
        cmap = plt.cm.plasma_r
        lc   = LineCollection(segs, cmap=cmap, norm=norm,
                              linewidth=3.5, alpha=0.9, zorder=10)
        lc.set_array(dt[:T-1])
        ax.add_collection(lc)

        if np.any(collisions[:T]):
            cidx = np.where(collisions[:T])[0]
            ax.scatter(pos[cidx, 0], pos[cidx, 1],
                       c='red', s=120, marker='x', linewidths=3,
                       zorder=13)
        return lc, norm, cmap

    else:
        valid = ~collisions
        if np.any(valid):
            vidx = np.where(valid)[0]
            segs_v = np.split(vidx, np.where(np.diff(vidx) != 1)[0] + 1)
            first  = True
            for seg in segs_v:
                if len(seg) > 1:
                    ax.plot(pos[seg, 0], pos[seg, 1],
                            '-', color=qd.color, linewidth=3.5, alpha=0.9,
                            label=f'{qd.label}' if first else '',
                            zorder=10)
                    first = False

        if np.any(collisions):
            cidx = np.where(collisions)[0]
            segs_c = np.split(cidx, np.where(np.diff(cidx) != 1)[0] + 1)
            for seg in segs_c:
                if len(seg) > 0:
                    ax.plot(pos[seg, 0], pos[seg, 1],
                            '-', color='red', linewidth=5, alpha=1.0,
                            label=f'{qd.label} COLLISION' if seg is segs_c[0] else '',
                            zorder=12)
        return None, None, None


# ---------------------------------------------------------------------------
# Main multi-agent trajectory plot
# ---------------------------------------------------------------------------

# Default colour cycle for agents
_AGENT_COLORS = [
    'tab:blue', 'tab:green', 'tab:purple',
    'tab:cyan', 'tab:olive', 'deeppink'
]


def plot_quadrotor_multi_agent(
        quad_data:               List[QuadData],
        static_obstacles:        list,
        dynamic_obstacle_trajs:  Optional[List[DynamicObstacle]] = None,
        corridors:               Optional[list]                   = None,
        title:                   str                              = "Multi-Agent Quadrotor Obstacle Avoidance",
        save_path:               Optional[str]                    = None,
        show:                    bool                             = True):
    """
    Comprehensive 2D trajectory plot for multiple quadrotors with static
    and dynamic obstacles.

    Parameters
    ----------
    quad_data               : list of QuadData, one per agent
    static_obstacles        : list of dicts with 'center', 'radius', 'safety_margin'
    dynamic_obstacle_trajs  : list of DynamicObstacle (optional)
    corridors               : list of corridor dicts (optional)
    title                   : figure title
    save_path               : if given, save figure to this path
    show                    : whether to call plt.show()

    Returns
    -------
    fig, ax, all_collisions, all_info
        all_collisions : list of boolean arrays, one per agent
        all_info       : list of collision info lists, one per agent
    """
    n_agents    = len(quad_data)
    dynamic_obs = dynamic_obstacle_trajs or []

    # Assign default colours if not set
    for k, qd in enumerate(quad_data):
        if qd.color is None:
            qd.color = _AGENT_COLORS[k % len(_AGENT_COLORS)]

    # Collision check per agent
    all_collisions = []
    all_info       = []
    for qd in quad_data:
        pos  = qd.get_pos()
        col, inf = _check_collisions_full(pos, static_obstacles, dynamic_obs)
        all_collisions.append(col)
        all_info.append(inf)

    # Determine whether any agent has delta history
    any_delta = any(qd.delta_history is not None for qd in quad_data)

    # Trajectory length
    T_total = max(len(qd.get_pos()) for qd in quad_data)

    # Global delta max/final across all agents (for tightening rings)
    global_dt_max   = 0.0
    global_dt_final = 0.0
    if any_delta:
        for qd in quad_data:
            if qd.delta_history is not None:
                dt = np.array(qd.delta_history, dtype=float)
                global_dt_max   = max(global_dt_max,   float(dt.max()))
                global_dt_final = max(global_dt_final, float(dt[-1]))

    # -----------------------------------------------------------------------
    # Figure layout
    # -----------------------------------------------------------------------
    if any_delta:
        n_rows = 2 + n_agents          # traj + colorbar strip + one delta per agent
        height_ratios = [4, 0.07] + [1] * n_agents
        fig = plt.figure(figsize=(16, 5 + 2.5 * n_agents))
        gs  = fig.add_gridspec(n_rows, 1, height_ratios=height_ratios,
                               hspace=0.40)
        ax      = fig.add_subplot(gs[0])
        ax_cb   = fig.add_subplot(gs[1])
        ax_dts  = [fig.add_subplot(gs[2 + k]) for k in range(n_agents)]
    else:
        fig, ax = plt.subplots(figsize=(14, 10))
        ax_cb   = None
        ax_dts  = []

    # -----------------------------------------------------------------------
    # Corridors
    # -----------------------------------------------------------------------
    if corridors:
        for ci, corridor in enumerate(corridors):
            color = 'lightblue' if ci % 2 == 0 else 'lightgreen'
            edge  = 'steelblue' if ci % 2 == 0 else 'seagreen'
            w = corridor['y_max'] - corridor['y_min']
            h = corridor['z_max'] - corridor['z_min']
            ax.add_patch(Rectangle(
                (corridor['y_min'], corridor['z_min']), w, h,
                facecolor=color, edgecolor=edge,
                alpha=0.15, linewidth=1.5, linestyle='--',
                label='Safe Corridor' if ci == 0 else '', zorder=1))

    # -----------------------------------------------------------------------
    # Static obstacles
    # -----------------------------------------------------------------------
    _draw_static_obstacles(ax, static_obstacles,
                           use_tightening=any_delta,
                           dt_max=global_dt_max,
                           dt_final=global_dt_final)

    # -----------------------------------------------------------------------
    # Dynamic obstacles
    # -----------------------------------------------------------------------
    if dynamic_obs:
        _draw_dynamic_obstacles(ax, dynamic_obs, T_total)

    # -----------------------------------------------------------------------
    # Agent trajectories
    # -----------------------------------------------------------------------
    lc_list = []
    for k, (qd, col) in enumerate(zip(quad_data, all_collisions)):
        pos = qd.get_pos()
        lc, norm, cmap = _draw_quad_trajectory(ax, qd, col,
                                               use_delta=any_delta)
        lc_list.append((lc, norm, cmap, qd))

        # Start / Goal markers
        ax.plot(pos[0, 0], pos[0, 1],
                qd.marker, color=qd.color, markersize=14,
                markeredgecolor='black', markeredgewidth=2,
                label=f'{qd.label} Start', zorder=15)
        ax.plot(pos[-1, 0], pos[-1, 1],
                '*', color=qd.color, markersize=20,
                markeredgecolor='black', markeredgewidth=1.5,
                label=f'{qd.label} Goal', zorder=15)

    # -----------------------------------------------------------------------
    # Shared colorbar (uses last valid norm/cmap)
    # -----------------------------------------------------------------------
    if any_delta and ax_cb is not None:
        valid_lc = [(lc, norm, cmap) for lc, norm, cmap, _ in lc_list
                    if lc is not None]
        if valid_lc:
            _, norm, cmap = valid_lc[0]
            sm = ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cb = plt.colorbar(sm, cax=ax_cb, orientation='horizontal')
            cb.set_label('delta_tight  (CBF tightening)', fontsize=10)
            cb.ax.tick_params(labelsize=8)

    # -----------------------------------------------------------------------
    # Inter-agent distances (if more than one agent)
    # -----------------------------------------------------------------------
    if n_agents > 1 and len(ax_dts) == 0:
        # No delta subplots -- we can still annotate min separation
        pass

    # -----------------------------------------------------------------------
    # Main axis formatting
    # -----------------------------------------------------------------------
    # Collision summary
    total_collisions = sum(np.sum(c) for c in all_collisions)
    for k, (qd, col_arr, inf_list) in enumerate(
            zip(quad_data, all_collisions, all_info)):
        n_col = int(np.sum(col_arr))
        status = "✓ Safe" if n_col == 0 else f"✗ {n_col} collisions"
        print(f"  {qd.label}: {status}")

    ax.set_xlabel('Y Position (m)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Z Position (m)', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.legend(fontsize=9, loc='best', framealpha=0.92, ncol=3)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal')

    # Stats box
    box_color  = 'red' if total_collisions > 0 else 'green'
    stats_lines = [f"Agents: {n_agents}",
                   f"Static obstacles: {len(static_obstacles)}",
                   f"Dynamic obstacles: {len(dynamic_obs)}",
                   f"Total collisions: {total_collisions}"]
    for qd, col_arr in zip(quad_data, all_collisions):
        stats_lines.append(f"  {qd.label}: {int(np.sum(col_arr))} coll.")
    if any_delta:
        stats_lines.append(f"delta_max: {global_dt_max:.4f} m")
        stats_lines.append(f"delta_final: {global_dt_final:.4f} m")

    ax.text(0.02, 0.98, '\n'.join(stats_lines),
            transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.25,
                      edgecolor=box_color, linewidth=2),
            zorder=20)

    # -----------------------------------------------------------------------
    # Per-agent delta subplots
    # -----------------------------------------------------------------------
    for k, (ax_dt, qd) in enumerate(zip(ax_dts, quad_data)):
        if qd.delta_history is None:
            ax_dt.text(0.5, 0.5, f'{qd.label}: no delta history',
                       ha='center', va='center', transform=ax_dt.transAxes)
            continue

        dt        = np.array(qd.delta_history, dtype=float)
        timesteps = np.arange(len(dt))

        ax_dt.plot(timesteps, dt, color=qd.color, linewidth=2,
                   label=f'{qd.label} delta_tight', zorder=3)
        ax_dt.fill_between(timesteps, 0, dt,
                           color=qd.color, alpha=0.15, zorder=2)
        ax_dt.axhline(y=dt[-1], color=qd.color, linewidth=1,
                      linestyle='--', alpha=0.6,
                      label=f'Final: {dt[-1]:.4f}')
        ax_dt.axhline(y=dt[0], color='gray', linewidth=1,
                      linestyle=':', alpha=0.5,
                      label=f'Init: {dt[0]:.4f}')

        # Collision markers on delta plot
        col_arr = all_collisions[k]
        T_min   = min(len(dt), len(col_arr))
        if np.any(col_arr[:T_min]):
            cidx = np.where(col_arr[:T_min])[0]
            ax_dt.axvspan(cidx[0], cidx[-1]+1,
                          color='red', alpha=0.15, label='Collision region')

        ax_dt.set_ylabel('delta_tight (m)', fontsize=10)
        ax_dt.set_title(f'{qd.label} — CBF Tightening Evolution',
                        fontsize=10, fontweight='bold')
        ax_dt.legend(fontsize=8, loc='upper right', ncol=4)
        ax_dt.grid(True, alpha=0.3, linestyle='--')
        ax_dt.set_xlim(0, len(dt))
        ax_dt.set_ylim(bottom=0)
        if k == len(ax_dts) - 1:
            ax_dt.set_xlabel('Timestep k', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")

    if show:
        plt.show()

    return fig, ax, all_collisions, all_info


# ---------------------------------------------------------------------------
# Multi-agent collision timeline
# ---------------------------------------------------------------------------

def plot_collision_timeline_multi_agent(
        quad_data:              List[QuadData],
        static_obstacles:       list,
        dynamic_obstacle_trajs: Optional[List[DynamicObstacle]] = None,
        title:                  str                             = "Multi-Agent Collision Timeline",
        save_path:              Optional[str]                   = None,
        show:                   bool                            = True):
    """
    Collision timeline for multiple agents with static and dynamic obstacles.

    Rows (top to bottom):
      1. Minimum clearance per agent over time
      2. Inter-agent minimum separation (if > 1 agent)
      3. Per-agent binary collision indicator

    Parameters
    ----------
    quad_data               : list of QuadData
    static_obstacles        : list of static obstacle dicts
    dynamic_obstacle_trajs  : list of DynamicObstacle (optional)
    title                   : figure title
    save_path               : optional save path
    show                    : whether to call plt.show()

    Returns
    -------
    fig, axes
    """
    n_agents    = len(quad_data)
    dynamic_obs = dynamic_obstacle_trajs or []

    # Assign default colours
    for k, qd in enumerate(quad_data):
        if qd.color is None:
            qd.color = _AGENT_COLORS[k % len(_AGENT_COLORS)]

    # Compute per-agent clearances and collisions
    all_clearances  = []
    all_collisions  = []
    for qd in quad_data:
        pos  = qd.get_pos()
        cl   = _min_clearance(pos, static_obstacles, dynamic_obs)
        col, _ = _check_collisions_full(pos, static_obstacles, dynamic_obs)
        all_clearances.append(cl)
        all_collisions.append(col)

    # Inter-agent separations (all pairs)
    inter_pairs = []
    if n_agents > 1:
        for i in range(n_agents):
            for j in range(i+1, n_agents):
                pos_i = quad_data[i].get_pos()
                pos_j = quad_data[j].get_pos()
                T_ij  = min(len(pos_i), len(pos_j))
                sep   = np.linalg.norm(pos_i[:T_ij] - pos_j[:T_ij], axis=1)
                inter_pairs.append((i, j, sep))

    # -----------------------------------------------------------------------
    # Figure layout
    # -----------------------------------------------------------------------
    n_rows       = 1 + (1 if inter_pairs else 0) + n_agents
    height_ratios = [2.5] + ([1.5] if inter_pairs else []) + [1.0] * n_agents
    fig, axes    = plt.subplots(n_rows, 1,
                                figsize=(14, 2.5 * n_rows + 1),
                                sharex=True,
                                gridspec_kw={'height_ratios': height_ratios,
                                             'hspace': 0.35})
    if n_rows == 1:
        axes = [axes]

    row = 0

    # -----------------------------------------------------------------------
    # Row 0: Minimum clearance per agent
    # -----------------------------------------------------------------------
    ax_cl = axes[row]; row += 1
    T_max = max(len(cl) for cl in all_clearances)
    for qd, cl, col in zip(quad_data, all_clearances, all_collisions):
        ts = np.arange(len(cl))
        ax_cl.plot(ts, cl, color=qd.color, linewidth=2,
                   label=qd.label, alpha=0.85)
        # Shade collision regions
        if np.any(col):
            cidx = np.where(col)[0]
            segs = np.split(cidx, np.where(np.diff(cidx) != 1)[0] + 1)
            for seg in segs:
                if len(seg) > 0:
                    ax_cl.axvspan(seg[0], seg[-1]+1,
                                  color='red', alpha=0.12)

    ax_cl.axhline(y=0, color='red', linestyle='--', linewidth=1.8,
                  label='Collision boundary', alpha=0.8)
    ax_cl.fill_between(np.arange(T_max), -1.0, 0,
                       color='red', alpha=0.06)
    ax_cl.set_ylabel('Min Clearance (m)', fontsize=11, fontweight='bold')
    ax_cl.set_title('Minimum Clearance to Any Obstacle', fontsize=11,
                    fontweight='bold')
    ax_cl.legend(fontsize=9, loc='upper right', ncol=n_agents+1)
    ax_cl.grid(True, alpha=0.3, linestyle='--')

    # -----------------------------------------------------------------------
    # Row 1 (optional): Inter-agent separation
    # -----------------------------------------------------------------------
    if inter_pairs:
        ax_sep = axes[row]; row += 1
        for (i, j, sep) in inter_pairs:
            c_i = quad_data[i].color
            c_j = quad_data[j].color
            # Blend the two agent colours
            rgba_i = np.array(mcolors.to_rgba(c_i))
            rgba_j = np.array(mcolors.to_rgba(c_j))
            blend  = tuple(0.5 * (rgba_i + rgba_j))
            lbl    = f'{quad_data[i].label}–{quad_data[j].label}'
            ax_sep.plot(np.arange(len(sep)), sep,
                        color=blend, linewidth=2, label=lbl)

        # Minimum safe separation line (sum of safety margins)
        if len(static_obstacles) > 0:
            r_min = min(o['radius'] + o.get('safety_margin', 0.0)
                        for o in static_obstacles)
        else:
            r_min = 0.3
        ax_sep.axhline(y=r_min * 2, color='darkorange', linestyle='--',
                       linewidth=1.5, alpha=0.8,
                       label=f'Min safe sep ({r_min*2:.2f}m)')
        ax_sep.set_ylabel('Separation (m)', fontsize=11, fontweight='bold')
        ax_sep.set_title('Inter-Agent Separation', fontsize=11,
                         fontweight='bold')
        ax_sep.legend(fontsize=9, loc='upper right', ncol=len(inter_pairs)+1)
        ax_sep.grid(True, alpha=0.3, linestyle='--')
        ax_sep.set_ylim(bottom=0)

    # -----------------------------------------------------------------------
    # Remaining rows: per-agent binary collision indicators
    # -----------------------------------------------------------------------
    for k, (qd, col) in enumerate(zip(quad_data, all_collisions)):
        ax_ind = axes[row]; row += 1
        ts     = np.arange(len(col))
        sig    = col.astype(float)

        ax_ind.fill_between(ts, 0, sig,
                            color=qd.color, alpha=0.6,
                            label=f'{qd.label} collision')
        ax_ind.set_ylim(-0.1, 1.2)
        ax_ind.set_yticks([0, 1])
        ax_ind.set_yticklabels(['Safe', 'Collision'], fontsize=9)
        ax_ind.set_ylabel(qd.label, fontsize=10, fontweight='bold',
                          rotation=0, ha='right', va='center',
                          labelpad=50)
        ax_ind.grid(True, alpha=0.3, linestyle='--')

        n_col = int(np.sum(col))
        pct   = 100.0 * n_col / max(len(col), 1)
        status_str = f"✓ Safe" if n_col == 0 else f"✗ {n_col} ({pct:.1f}%)"
        ax_ind.text(0.99, 0.75, status_str,
                    transform=ax_ind.transAxes,
                    ha='right', va='top', fontsize=9,
                    color='red' if n_col > 0 else 'green',
                    fontweight='bold')

        if k == n_agents - 1:
            ax_ind.set_xlabel('Timestep k', fontsize=11, fontweight='bold')

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")

    if show:
        plt.show()

    return fig, axes


# ---------------------------------------------------------------------------
# Backward-compatible wrappers for single-agent static-only case
# ---------------------------------------------------------------------------

def plot_quadrotor_obstacle_avoidance_multi(actual_trajectory, reference_trajectory,
                                      obstacles, corridors=None,
                                      delta_tight_history=None,
                                      title="Quadrotor Obstacle Avoidance",
                                      save_path=None, show=True):
    """
    Single-agent wrapper — backward compatible with original signature.
    Delegates to plot_quadrotor_multi_agent.
    """
    qd = QuadData(
        actual_trajectory=np.asarray(actual_trajectory),
        reference_trajectory=np.asarray(reference_trajectory),
        label='Agent',
        color='tab:blue',
        delta_history=list(delta_tight_history) if delta_tight_history is not None else None
    )
    fig, ax, all_col, all_inf = plot_quadrotor_multi_agent(
        quad_data=[qd],
        static_obstacles=obstacles,
        dynamic_obstacle_trajs=None,
        corridors=corridors,
        title=title,
        save_path=save_path,
        show=show
    )
    return fig, ax, all_col[0], all_inf[0]


def plot_collision_timeline_multi(actual_trajectory, obstacles,
                            title="Collision Timeline",
                            save_path=None, show=True):
    """
    Single-agent wrapper — backward compatible with original signature.
    Delegates to plot_collision_timeline_multi.
    """
    qd = QuadData(
        actual_trajectory=np.asarray(actual_trajectory),
        reference_trajectory=np.asarray(actual_trajectory),  # ref not used here
        label='Agent',
        color='tab:blue'
    )
    fig, axes = plot_collision_timeline_multi_agent(
        quad_data=[qd],
        static_obstacles=obstacles,
        title=title,
        save_path=save_path,
        show=show
    )
    return fig, axes
