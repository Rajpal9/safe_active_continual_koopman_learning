import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation

def create_animation(results, save_path='quadrotor_animation.mp4'):
    """
    Create animation of quadrotor trajectory
    
    Args:
        results: dictionary containing simulation results
        save_path: path to save animation
    """
    config = results['config']
    x_actual = results['x_actual']
    x_ref = results['x_ref']
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Setup plot
    ax.set_xlim(config.workspace_bounds[0])
    ax.set_ylim(config.workspace_bounds[1])
    ax.set_xlabel('Y Position [m]')
    ax.set_ylabel('Z Position [m]')
    ax.set_title('Quadrotor Safe Navigation')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    # Draw obstacles
    for obs in config.obstacles:
        circle_danger = Circle(obs['center'], obs['radius'], color='red', alpha=0.4)
        circle_safe = Circle(obs['center'], obs['radius'] + obs['safety_margin'],
                            color='orange', alpha=0.15, linestyle='--', fill=False)
        ax.add_patch(circle_danger)
        ax.add_patch(circle_safe)
    
    # Plot reference
    ax.plot(x_ref[1, :], x_ref[2, :], 'g--', linewidth=1, alpha=0.4, label='Reference')
    
    # Initialize animated elements
    traj_line, = ax.plot([], [], 'b-', linewidth=2, label='Actual')
    quad_marker, = ax.plot([], [], 'bo', markersize=12)
    quad_body, = ax.plot([], [], 'k-', linewidth=3)
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=10)
    
    ax.plot(config.start_pos[0], config.start_pos[1], 'go', markersize=10, label='Start')
    ax.plot(config.goal_pos[0], config.goal_pos[1], 'r*', markersize=15, label='Goal')
    ax.legend()
    
    def init():
        traj_line.set_data([], [])
        quad_marker.set_data([], [])
        quad_body.set_data([], [])
        time_text.set_text('')
        return traj_line, quad_marker, quad_body, time_text
    
    def animate(i):
        # Trajectory
        traj_line.set_data(x_actual[:i, 0], x_actual[:i, 1])
        
        # Quadrotor position
        quad_marker.set_data([x_actual[i, 0]], [x_actual[i, 1]])
        
        # Quadrotor body (show orientation)
        theta = x_actual[i, 2]
        L = 0.3
        y_left = x_actual[i, 0] - L * np.cos(theta)
        y_right = x_actual[i, 0] + L * np.cos(theta)
        z_left = x_actual[i, 1] - L * np.sin(theta)
        z_right = x_actual[i, 1] + L * np.sin(theta)
        quad_body.set_data([y_left, y_right], [z_left, z_right])
        
        # Time display
        time_text.set_text(f'Time: {i * config.dt:.2f}s')
        
        return traj_line, quad_marker, quad_body, time_text
    
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(x_actual), interval=config.dt*1000,
                        blit=True, repeat=True)
    
    # Save animation
    try:
        anim.save(save_path, writer='ffmpeg', fps=int(1/config.dt), dpi=150)
        print(f"✓ Animation saved to {save_path}")
    except Exception as e:
        print(f"⚠️  Could not save animation: {e}")
        print("    (ffmpeg may not be installed)")
    
    plt.show()
    return anim
