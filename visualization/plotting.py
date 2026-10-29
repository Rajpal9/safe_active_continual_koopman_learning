import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def plot_results(results):
    """
    Comprehensive visualization of results
    
    Args:
        results: dictionary containing simulation results
    """
    config = results['config']
    metrics = results['metrics']
    x_actual = results['x_actual']
    x_ref = results['x_ref']
    u_lqr = results['u_lqr']
    u_nmpc = results['u_nmpc']
    
    dt = config.dt
    time_vec = np.arange(len(x_actual)) * dt
    time_vec_ctrl = np.arange(len(u_nmpc)) * dt
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # ===== PLOT 1: Trajectory with Obstacles =====
    ax1 = fig.add_subplot(gs[0, :2])
    _plot_trajectory(ax1, x_actual, x_ref, config, metrics)
    
    # ===== PLOT 2: Safety Distance =====
    ax2 = fig.add_subplot(gs[0, 2])
    _plot_safety_distance(ax2, time_vec_ctrl, metrics, config)
    
    # ===== PLOT 3: Control Signals - Force =====
    ax3 = fig.add_subplot(gs[1, 0])
    _plot_force_control(ax3, time_vec_ctrl, u_lqr, u_nmpc, config)
    
    # ===== PLOT 4: Control Signals - Moment =====
    ax4 = fig.add_subplot(gs[1, 1])
    _plot_moment_control(ax4, time_vec_ctrl, u_lqr, u_nmpc, config)
    
    # ===== PLOT 5: Control Difference =====
    ax5 = fig.add_subplot(gs[1, 2])
    _plot_control_difference(ax5, time_vec_ctrl, u_lqr, u_nmpc, metrics, dt)
    
    # ===== PLOT 6: Tracking Error =====
    ax6 = fig.add_subplot(gs[2, 0])
    _plot_tracking_error(ax6, time_vec[:-1], metrics)
    
    # ===== PLOT 7: Model Adaptation =====
    ax7 = fig.add_subplot(gs[2, 1])
    _plot_adaptation(ax7, time_vec_ctrl, results)
    
    # ===== PLOT 8: Violation Statistics =====
    ax8 = fig.add_subplot(gs[2, 2])
    _plot_violations(ax8, time_vec_ctrl, metrics)
    
    plt.savefig('quadrotor_safe_learning_results.png', dpi=200, bbox_inches='tight')
    plt.show()
    
    return fig


def _plot_trajectory(ax, x_actual, x_ref, config, metrics):
    """Plot trajectory with obstacles and safety analysis"""
    ax.plot(x_ref[1, :], x_ref[2, :], 'g--', linewidth=1.5, alpha=0.5, label='Reference')
    ax.plot(x_actual[:, 0], x_actual[:, 1], 'b-', linewidth=2, label='Actual (Safe)')
    ax.plot(x_actual[0, 0], x_actual[0, 1], 'go', markersize=12, label='Start')
    ax.plot(config.goal_pos[0], config.goal_pos[1], 'r*', markersize=15, label='Goal')
    
    # Mark where LQR would have violated
    violation_steps = [i for i, v in enumerate(metrics.lqr_violations) if len(v) > 0]
    if len(violation_steps) > 0:
        ax.scatter(x_actual[violation_steps, 0], x_actual[violation_steps, 1],
                   c='red', s=50, marker='x', zorder=5, label='LQR Would Violate', alpha=0.6)
    
    # Mark safety interventions
    intervention_steps = [m['time'] for m in metrics.safety_interventions]
    if len(intervention_steps) > 0:
        ax.scatter(x_actual[intervention_steps, 0], x_actual[intervention_steps, 1],
                   c='orange', s=30, marker='o', zorder=4, label='Safety Intervention', alpha=0.5)
    
    # Draw obstacles
    for i, obs in enumerate(config.obstacles):
        circle_danger = Circle(obs['center'], obs['radius'],
                              color='red', alpha=0.4, label='Obstacle' if i == 0 else '')
        ax.add_patch(circle_danger)
        
        circle_safe = Circle(obs['center'], obs['radius'] + obs['safety_margin'],
                            color='orange', alpha=0.15, linestyle='--', fill=False,
                            linewidth=1.5, label='Safety Margin' if i == 0 else '')
        ax.add_patch(circle_safe)
    
    ax.set_xlabel('Y Position [m]', fontsize=11)
    ax.set_ylabel('Z Position [m]', fontsize=11)
    ax.set_title('Trajectory: NMPC Safety Filter Prevents Violations', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.set_xlim(config.workspace_bounds[0])
    ax.set_ylim(config.workspace_bounds[1])


def _plot_safety_distance(ax, time_vec, metrics, config):
    """Plot minimum distance to obstacles over time"""
    ax.plot(time_vec, metrics.lqr_min_dist, 'r--', linewidth=2, label='LQR (Unsafe)', alpha=0.7)
    ax.plot(time_vec, metrics.nmpc_min_dist, 'b-', linewidth=2, label='NMPC (Safe)')
    ax.plot(time_vec, metrics.actual_min_dist, 'g-', linewidth=2.5, label='Actual', alpha=0.8)
    
    min_safe_dist = min(obs['radius'] + obs['safety_margin'] for obs in config.obstacles)
    ax.axhline(min_safe_dist, color='orange', linestyle=':', linewidth=2, label='Safety Threshold')
    ax.fill_between(time_vec, 0, min_safe_dist, color='red', alpha=0.1)
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Min Distance [m]', fontsize=11)
    ax.set_title('Safety Margin Over Time', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)


def _plot_force_control(ax, time_vec, u_lqr, u_nmpc, config):
    """Plot force control signals"""
    ax.plot(time_vec, u_lqr[:, 0], 'r--', linewidth=1.5, alpha=0.6, label='LQR Force')
    ax.plot(time_vec, u_nmpc[:, 0], 'b-', linewidth=2, label='NMPC Force')
    ax.axhline(config.umax[0], color='k', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(config.umin[0], color='k', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Force [N]', fontsize=11)
    ax.set_title('Thrust Control', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def _plot_moment_control(ax, time_vec, u_lqr, u_nmpc, config):
    """Plot moment control signals"""
    ax.plot(time_vec, u_lqr[:, 1], 'r--', linewidth=1.5, alpha=0.6, label='LQR Moment')
    ax.plot(time_vec, u_nmpc[:, 1], 'b-', linewidth=2, label='NMPC Moment')
    ax.axhline(config.umax[1], color='k', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(config.umin[1], color='k', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Moment [Nm]', fontsize=11)
    ax.set_title('Moment Control', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def _plot_control_difference(ax, time_vec, u_lqr, u_nmpc, metrics, dt):
    """Plot control difference showing safety interventions"""
    control_diff = np.linalg.norm(u_lqr - u_nmpc, axis=1)
    ax.plot(time_vec, control_diff, 'b-', linewidth=1.5)
    ax.fill_between(time_vec, 0, control_diff, alpha=0.3, label='NMPC Override')
    
    intervention_steps = [m['time'] for m in metrics.safety_interventions]
    if len(intervention_steps) > 0:
        ax.scatter(np.array(intervention_steps) * dt, control_diff[intervention_steps],
                   c='red', s=60, marker='o', zorder=5, label='Major Interventions')
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('||u_LQR - u_NMPC||', fontsize=11)
    ax.set_title(f'Safety Interventions ({len(intervention_steps)} total)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def _plot_tracking_error(ax, time_vec, metrics):
    """Plot tracking error over time"""
    ax.plot(time_vec, metrics.tracking_errors, 'b-', linewidth=1.5)
    ax.axhline(np.mean(metrics.tracking_errors), color='r', linestyle='--',
               linewidth=1.5, label=f'Mean: {np.mean(metrics.tracking_errors):.3f}m')
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Position Error [m]', fontsize=11)
    ax.set_title('Tracking Performance', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def _plot_adaptation(ax, time_vec, results):
    """Plot model adaptation magnitudes"""
    ax.semilogy(time_vec, results['del_A_norm'], 'b-', linewidth=1.5, label='||ΔA||')
    ax.semilogy(time_vec, results['del_B_norm'], 'r-', linewidth=1.5, label='||ΔB||')
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Adaptation Magnitude', fontsize=11)
    ax.set_title('Model Adaptation', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')


def _plot_violations(ax, time_vec, metrics):
    """Plot violation statistics"""
    lqr_viol_count = [len(v) for v in metrics.lqr_violations]
    nmpc_viol_count = [len(v) for v in metrics.nmpc_violations]
    
    ax.plot(time_vec, lqr_viol_count, 'r-', linewidth=2, label='LQR Violations', alpha=0.7)
    ax.plot(time_vec, nmpc_viol_count, 'g-', linewidth=2, label='NMPC Violations')
    ax.fill_between(time_vec, lqr_viol_count, nmpc_viol_count,
                     color='green', alpha=0.3, label='Safety Improvement')
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Number of Violations', fontsize=11)
    ax.set_title('Constraint Violations: LQR vs NMPC', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
