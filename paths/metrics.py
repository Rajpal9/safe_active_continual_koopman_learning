import numpy as np

class SafetyMetrics:
    """Track safety and performance metrics"""
    
    def __init__(self):
        self.lqr_violations = []
        self.nmpc_violations = []
        self.lqr_min_dist = []
        self.nmpc_min_dist = []
        self.actual_min_dist = []
        self.safety_interventions = []
        self.tracking_errors = []
        self.control_effort = []
        
    def check_trajectory_safety(self, x_traj, obstacles):
        """
        Check if trajectory violates obstacle constraints
        
        Args:
            x_traj: trajectory (can be (N, 6) or (6, N))
            obstacles: list of obstacle dicts
            
        Returns:
            violations: list of violation dicts
            min_dist: minimum distance to any obstacle
        """
        if x_traj.ndim == 1:
            x_traj = x_traj.reshape(1, -1)
        
        if x_traj.shape[1] == 6:
            x_traj = x_traj.T  # Make it (6, N)
        
        violations = []
        min_dist = float('inf')
        
        for t in range(x_traj.shape[1]):
            pos = x_traj[:2, t]  # [y, z]
            
            for obs_idx, obs in enumerate(obstacles):
                dist = np.linalg.norm(pos - obs['center'])
                min_dist = min(min_dist, dist)
                safe_dist = obs['radius'] + obs['safety_margin']
                
                if dist < safe_dist:
                    violations.append({
                        'time': t,
                        'obstacle': obs_idx,
                        'distance': dist,
                        'violation_depth': safe_dist - dist
                    })
        
        return violations, min_dist
    
    def print_summary(self, traj_length):
        """Print summary of metrics"""
        total_lqr_violations = sum(len(v) for v in self.lqr_violations)
        total_nmpc_violations = sum(len(v) for v in self.nmpc_violations)
        steps_with_lqr_violations = sum(1 for v in self.lqr_violations if len(v) > 0)
        
        print("\n--- SAFETY ANALYSIS ---")
        print(f"LQR (Performance Layer - No Safety Awareness):")
        print(f"  Predicted violations: {total_lqr_violations}")
        print(f"  Steps with violations: {steps_with_lqr_violations}/{traj_length}")
        print(f"  Min distance to obstacles: {min(self.lqr_min_dist):.3f}m")
        
        print(f"\nNMPC (Safety Filter):")
        print(f"  Predicted violations: {total_nmpc_violations}")
        print(f"  Safety interventions: {len(self.safety_interventions)}")
        print(f"  Intervention rate: {len(self.safety_interventions)/traj_length*100:.1f}%")
        print(f"  Min distance to obstacles: {min(self.nmpc_min_dist):.3f}m")
        
        print(f"\nActual System:")
        print(f"  Min distance to obstacles: {min(self.actual_min_dist):.3f}m")
        violations_prevented = total_lqr_violations - total_nmpc_violations
        print(f"  Violations prevented: {violations_prevented}")
        
        print("\n--- TRACKING PERFORMANCE ---")
        print(f"Mean tracking error: {np.mean(self.tracking_errors):.3f}m")
        print(f"Max tracking error: {np.max(self.tracking_errors):.3f}m")
