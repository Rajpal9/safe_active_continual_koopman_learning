import numpy as np
from scipy.interpolate import CubicSpline

class TrajectoryGenerator:
    """Generate smooth, time-parameterized trajectory from waypoints"""
    
    def __init__(self, waypoints, total_time=None, max_vel=2.0, max_acc=3.0):
        """
        Args:
            waypoints: (N, 2) array of [y, z] positions
            total_time: total trajectory duration (computed if None)
            max_vel: maximum velocity
            max_acc: maximum acceleration
        """
        self.waypoints = np.array(waypoints)
        self.max_vel = max_vel
        self.max_acc = max_acc
        
        # Compute segment times based on distance and velocity
        if total_time is None:
            self.total_time = self._compute_time()
        else:
            self.total_time = total_time
        
        self.spline = None
        self._build_spline()
    
    def _compute_time(self):
        """Compute total time based on path length and max velocity"""
        total_length = 0
        for i in range(len(self.waypoints) - 1):
            segment_length = np.linalg.norm(self.waypoints[i+1] - self.waypoints[i])
            total_length += segment_length
        
        # Time = distance / max_vel, with some margin
        return total_length / self.max_vel * 1.5
    
    def _build_spline(self):
        """Build smooth spline through waypoints"""
        # Parameterize by cumulative distance
        distances = [0]
        for i in range(len(self.waypoints) - 1):
            dist = np.linalg.norm(self.waypoints[i+1] - self.waypoints[i])
            distances.append(distances[-1] + dist)
        
        distances = np.array(distances)
        distances = distances / distances[-1]  # Normalize to [0, 1]
        
        # Create spline for each dimension
        self.spline_y = CubicSpline(distances, self.waypoints[:, 0], bc_type='clamped')
        self.spline_z = CubicSpline(distances, self.waypoints[:, 1], bc_type='clamped')
    
    def get_state(self, t):
        """
        Get desired state at time t
        Returns: [t, y, z, theta, y_dot, z_dot, theta_dot, y_ddot, z_ddot, theta_ddot]
        """
        # Clamp time to valid range
        t = np.clip(t, 0, self.total_time)
        
        # Normalized time parameter
        s = t / self.total_time
        
        # Position
        y = self.spline_y(s)
        z = self.spline_z(s)
        
        # Velocity (chain rule: ds/dt = 1/total_time)
        y_dot = self.spline_y(s, 1) / self.total_time
        z_dot = self.spline_z(s, 1) / self.total_time
        
        # Acceleration
        y_ddot = self.spline_y(s, 2) / (self.total_time ** 2)
        z_ddot = self.spline_z(s, 2) / (self.total_time ** 2)
        
        # Desired orientation (point in direction of motion)
        theta = np.arctan2(-y_dot, z_dot)  # Negative because of quadrotor convention
        
        # Angular velocity (derivative of atan2)
        theta_dot = (-y_ddot * z_dot + y_dot * z_ddot) / (y_dot**2 + z_dot**2 + 1e-6)
        
        # Angular acceleration (approximate)
        theta_ddot = 0.0
        
        return np.array([t, y, z, theta, y_dot, z_dot, theta_dot, y_ddot, z_ddot, theta_ddot])
    
    def generate_trajectory(self, dt):
        """
        Generate complete trajectory at fixed time step
        Returns: (N, 10) array of states
        """
        times = np.arange(0, self.total_time + dt, dt)
        trajectory = np.array([self.get_state(t) for t in times])
        return trajectory