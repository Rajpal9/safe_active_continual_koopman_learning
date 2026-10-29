import numpy as np
from scipy.interpolate import splprep, splev

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import matplotlib.colors as mcolors
import matplotlib
matplotlib.rcParams['mathtext.fontset'] = 'cm'  # computer modern font
matplotlib.rcParams.update({
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'axes.labelsize':  20,   # axis title size
    'axes.titlesize':  20,   # subplot title size
})

def smooth_path_bspline(waypoints, num_points=100):
    """
    Smooth path using B-spline
    
    Args:
        waypoints: (N, 2) array of waypoints
        num_points: number of points in smoothed path
        
    Returns:
        smooth_path: (num_points, 2) smoothed waypoints
    """
    waypoints = np.array(waypoints)
    
    # Remove duplicate consecutive points
    unique_waypoints = [waypoints[0]]
    for i in range(1, len(waypoints)):
        if np.linalg.norm(waypoints[i] - waypoints[i-1]) > 1e-6:
            unique_waypoints.append(waypoints[i])
    waypoints = np.array(unique_waypoints)
    
    # Need at least 2 points
    if len(waypoints) < 2:
        return waypoints
    
    # If we have very few points, just use linear interpolation
    if len(waypoints) < 4:
        # Linear interpolation between waypoints
        t = np.linspace(0, 1, num_points)
        smooth_path = []
        for ti in t:
            # Find which segment we're in
            segment_length = 1.0 / (len(waypoints) - 1)
            segment_idx = int(ti / segment_length)
            segment_idx = min(segment_idx, len(waypoints) - 2)
            
            # Local parameter within segment
            local_t = (ti - segment_idx * segment_length) / segment_length
            
            # Linear interpolation
            point = (1 - local_t) * waypoints[segment_idx] + local_t * waypoints[segment_idx + 1]
            smooth_path.append(point)
        
        return np.array(smooth_path)
    
    # For B-spline, we need the degree k to be less than the number of points
    k = min(3, len(waypoints) - 1)
    
    try:
        # Fit B-spline with smoothing parameter
        tck, u = splprep([waypoints[:, 0], waypoints[:, 1]], 
                         s=0.0,  # Smoothing factor (0 = interpolation)
                         k=k)    # Spline degree
        
        # Evaluate at many points
        u_new = np.linspace(0, 1, num_points)
        smooth_path = np.array(splev(u_new, tck)).T
        
        return smooth_path
        
    except Exception as e:
        print(f"⚠️  B-spline fitting failed: {e}")
        print(f"   Falling back to linear interpolation")
        
        # Fallback to linear interpolation
        distances = [0]
        for i in range(len(waypoints) - 1):
            dist = np.linalg.norm(waypoints[i+1] - waypoints[i])
            distances.append(distances[-1] + dist)
        
        distances = np.array(distances)
        total_distance = distances[-1]
        
        if total_distance < 1e-6:
            return waypoints
        
        # Normalize distances
        distances = distances / total_distance
        
        # Interpolate
        t = np.linspace(0, 1, num_points)
        smooth_path = []
        
        for ti in t:
            # Find the segment
            idx = np.searchsorted(distances, ti)
            idx = min(max(idx, 1), len(waypoints) - 1)
            
            # Local parameter
            t_local = (ti - distances[idx-1]) / (distances[idx] - distances[idx-1] + 1e-10)
            t_local = np.clip(t_local, 0, 1)
            
            # Interpolate
            point = (1 - t_local) * waypoints[idx-1] + t_local * waypoints[idx]
            smooth_path.append(point)
        
        return np.array(smooth_path)


def resample_path(waypoints, num_points):
    """
    Resample path to have uniform spacing
    
    Args:
        waypoints: (N, 2) array of waypoints
        num_points: desired number of points
        
    Returns:
        resampled: (num_points, 2) resampled waypoints
    """
    # Compute cumulative distances
    distances = [0]
    for i in range(len(waypoints) - 1):
        dist = np.linalg.norm(waypoints[i+1] - waypoints[i])
        distances.append(distances[-1] + dist)
    
    distances = np.array(distances)
    total_distance = distances[-1]
    
    if total_distance < 1e-6:
        return waypoints
    
    # Create uniform sampling
    sample_distances = np.linspace(0, total_distance, num_points)
    
    resampled = []
    for d in sample_distances:
        # Find segment
        idx = np.searchsorted(distances, d)
        idx = min(max(idx, 1), len(waypoints) - 1)
        
        # Interpolate within segment
        segment_start_dist = distances[idx - 1]
        segment_end_dist = distances[idx]
        segment_length = segment_end_dist - segment_start_dist
        
        if segment_length < 1e-10:
            resampled.append(waypoints[idx])
        else:
            t = (d - segment_start_dist) / segment_length
            point = (1 - t) * waypoints[idx - 1] + t * waypoints[idx]
            resampled.append(point)
    
    return np.array(resampled)


"function for generating obstacel field"
def env_layout(layout='base'):
    """
    Get environment layout configuration.
    
    Args:
        layout: str, one of ['base', 'maze', 'forest', 's-curve', 
                'narrow_passage', 'urban', 'diagonal', 'dense', 
                'slalom', 'corridor', 'chicane']
    
    Returns:
        start_pos, goal_pos, workspace_bounds, obstacles
    """
    
    if layout == 'base':
        start_pos = np.array([0.2, 1.0])
        goal_pos = np.array([2.5, 2.0])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])
        
        # Force path between obstacles
        obstacles = [
            {'center': np.array([1.0, 0.7]), 'radius': 0.15, 'safety_margin': 0.1},
            {'center': np.array([1.0, 2.3]), 'radius': 0.15, 'safety_margin': 0.1},
            {'center': np.array([1.8, 0.6]), 'radius': 0.15, 'safety_margin': 0.1},
            {'center': np.array([1.8, 2.4]), 'radius': 0.15, 'safety_margin': 0.1},
        ]
        
    elif layout == "slalom":
        # Forces zigzag path through obstacles
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.0, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Top-bottom pairs forcing weaving
            {'center': np.array([0.8, 0.6]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([0.8, 2.4]), 'radius': 0.2, 'safety_margin': 0.1},
            
            {'center': np.array([1.5, 2.3]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([1.5, 0.7]), 'radius': 0.2, 'safety_margin': 0.1},
            
            {'center': np.array([2.2, 0.6]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([2.2, 2.4]), 'radius': 0.2, 'safety_margin': 0.1},
        ]

    elif layout == "corridor":
        # Long narrow corridor with obstacles inside
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.5, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [1.0, 2.0]])

        obstacles = [

            
            # Obstacles in corridor
            {'center': np.array([1.2, 1.3]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([1.8, 1.8]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([2.4, 1.3]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([3.0, 1.8]), 'radius': 0.12, 'safety_margin': 0.08},
        ]

    elif layout == "corridor_dual":
        # Long narrow corridor with obstacles inside
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.5, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [1.0, 3.0]])

        obstacles = [

            
            # Obstacles in corridor
            {'center': np.array([1.2, 1.3]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([1.8, 2.8]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([2.4, 1.3]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([3.0, 2.8]), 'radius': 0.12, 'safety_margin': 0.08},
        ]

    elif layout == "corridor_wide":
        # Long narrow corridor with obstacles inside
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.5, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [1.0, 2.0]])

        obstacles = [
            # Top wall
            # {'center': np.array([0.5, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([1.0, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([1.5, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([2.0, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([2.5, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # # Bottom wall
            # {'center': np.array([0.5, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([1.0, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([1.5, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([2.0, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            # {'center': np.array([2.5, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Obstacles in corridor
            {'center': np.array([1.2, 1.2]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([1.8, 1.8]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([2.4, 1.2]), 'radius': 0.12, 'safety_margin': 0.08},
            {'center': np.array([3.0, 1.8]), 'radius': 0.12, 'safety_margin': 0.08},
        ]
        
    elif layout == "chicane":
        # Multiple narrow passages in sequence
        start_pos = np.array([0.3, 0.8])
        goal_pos = np.array([3.0, 2.2])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # First gate (bottom-left to top-right)
            {'center': np.array([0.8, 0.5]), 'radius': 0.22, 'safety_margin': 0.1},
            {'center': np.array([0.8, 1.7]), 'radius': 0.22, 'safety_margin': 0.1},
            
            # Second gate (offset)
            {'center': np.array([1.5, 1.2]), 'radius': 0.22, 'safety_margin': 0.1},
            {'center': np.array([1.5, 2.5]), 'radius': 0.22, 'safety_margin': 0.1},
            
            # Third gate
            {'center': np.array([2.2, 0.5]), 'radius': 0.22, 'safety_margin': 0.1},
            {'center': np.array([2.2, 1.7]), 'radius': 0.22, 'safety_margin': 0.1},
        ]

    elif layout == "narrow_passage":
        # Single very narrow passage
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.0, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Create narrow vertical passage at x=1.7
            {'center': np.array([1.7, 0.5]), 'radius': 0.3, 'safety_margin': 0.1},
            {'center': np.array([1.7, 2.5]), 'radius': 0.3, 'safety_margin': 0.1},
            
            # Side obstacles to prevent going around
            {'center': np.array([0.8, 1.5]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.6, 1.5]), 'radius': 0.15, 'safety_margin': 0.08},
        ]
        
    elif layout == "forest":
        # Dense forest forcing narrow paths between trees
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.2, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Create grid of trees with gaps
            {'center': np.array([0.8, 0.8]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([0.8, 2.2]), 'radius': 0.15, 'safety_margin': 0.08},
            
            {'center': np.array([1.3, 0.6]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([1.3, 1.5]), 'radius': 0.18, 'safety_margin': 0.08},
            {'center': np.array([1.3, 2.4]), 'radius': 0.15, 'safety_margin': 0.08},
            
            {'center': np.array([1.8, 0.8]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([1.8, 2.2]), 'radius': 0.15, 'safety_margin': 0.08},
            
            {'center': np.array([2.3, 0.6]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.3, 1.5]), 'radius': 0.18, 'safety_margin': 0.08},
            {'center': np.array([2.3, 2.4]), 'radius': 0.15, 'safety_margin': 0.08},
            
            {'center': np.array([2.8, 0.8]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.8, 2.2]), 'radius': 0.15, 'safety_margin': 0.08},
        ]

    elif layout == "s-curve":
        # S-shaped path forced between walls
        start_pos = np.array([0.3, 0.8])
        goal_pos = np.array([3.0, 2.2])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Bottom wall (forces up)
            {'center': np.array([0.8, 0.5]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([1.2, 0.5]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([1.6, 0.5]), 'radius': 0.2, 'safety_margin': 0.1},
            
            # Middle barrier
            {'center': np.array([1.5, 1.5]), 'radius': 0.25, 'safety_margin': 0.1},
            
            # Top wall (forces down)
            {'center': np.array([1.4, 2.5]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([1.8, 2.5]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([2.2, 2.5]), 'radius': 0.2, 'safety_margin': 0.1},
        ]
        
    elif layout == 'urban':
        # Buildings creating alleys
        start_pos = np.array([0.3, 0.5])
        goal_pos = np.array([3.2, 2.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Building 1 (forces right passage)
            {'center': np.array([0.9, 0.8]), 'radius': 0.28, 'safety_margin': 0.1},
            {'center': np.array([0.9, 1.8]), 'radius': 0.28, 'safety_margin': 0.1},
            
            # Building 2 (creates alley)
            {'center': np.array([1.7, 0.6]), 'radius': 0.3, 'safety_margin': 0.1},
            {'center': np.array([1.7, 2.4]), 'radius': 0.3, 'safety_margin': 0.1},
            
            # Building 3
            {'center': np.array([2.5, 1.0]), 'radius': 0.25, 'safety_margin': 0.1},
            {'center': np.array([2.5, 2.0]), 'radius': 0.25, 'safety_margin': 0.1},
        ]

    elif layout == 'diagonal':
        # Diagonal wall with gaps
        start_pos = np.array([0.3, 0.5])
        goal_pos = np.array([3.0, 2.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Diagonal wall with deliberate gaps
            {'center': np.array([0.8, 0.8]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([1.2, 1.2]), 'radius': 0.2, 'safety_margin': 0.1},
            # GAP at (1.5, 1.5)
            {'center': np.array([1.8, 1.8]), 'radius': 0.2, 'safety_margin': 0.1},
            {'center': np.array([2.2, 2.2]), 'radius': 0.2, 'safety_margin': 0.1},
        ]

    elif layout == 'dense':
        # Very dense with narrow winding paths
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.2, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Row 1
            {'center': np.array([0.8, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([0.8, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Row 2
            {'center': np.array([1.2, 1.0]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([1.2, 2.0]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Row 3
            {'center': np.array([1.6, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([1.6, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Row 4
            {'center': np.array([2.0, 1.0]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.0, 2.0]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Row 5
            {'center': np.array([2.4, 0.7]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.4, 2.3]), 'radius': 0.15, 'safety_margin': 0.08},
            
            # Row 6
            {'center': np.array([2.8, 1.0]), 'radius': 0.15, 'safety_margin': 0.08},
            {'center': np.array([2.8, 2.0]), 'radius': 0.15, 'safety_margin': 0.08},
        ]

    elif layout == 'maze':
        # Maze with forced turns
        start_pos = np.array([0.3, 0.5])
        goal_pos = np.array([3.0, 2.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])

        obstacles = [
            # Walls creating maze
            {'center': np.array([0.8, 1.2]), 'radius': 0.18, 'safety_margin': 0.1},
            {'center': np.array([1.2, 0.8]), 'radius': 0.18, 'safety_margin': 0.1},
            {'center': np.array([1.2, 2.0]), 'radius': 0.18, 'safety_margin': 0.1},
            {'center': np.array([1.8, 1.5]), 'radius': 0.22, 'safety_margin': 0.1},
            {'center': np.array([2.2, 0.9]), 'radius': 0.18, 'safety_margin': 0.1},
            {'center': np.array([2.2, 2.1]), 'radius': 0.18, 'safety_margin': 0.1},
        ]

    elif layout == 'none':
        start_pos = np.array([0.3, 1.5])
        goal_pos = np.array([3.2, 1.5])
        workspace_bounds = np.array([[-0.5, 3.5], [0.0, 3.0]])
        obstacles = []

    else:
        raise ValueError(f"Unknown layout '{layout}'. Available: "
                        "'base', 'maze', 'forest', 's-curve', 'narrow_passage', "
                        "'urban', 'diagonal', 'dense', 'slalom', 'corridor', 'chicane', 'none'")
                
    return start_pos, goal_pos, workspace_bounds, obstacles


"""
Functions for corridor generation for obsttacle avoidance
"""


import numpy as np

def generate_corridors_for_circular_obstacles(reference_trajectory, 
                                               obstacles,
                                               corridor_width=0.4,
                                               segment_length=8,
                                               overlap_ratio=0.8,
                                               min_corridor_width=0.15):  # ADD THIS
    """Generate corridors with guaranteed minimum width."""
    
    corridors = []
    N = len(reference_trajectory)
    step_size = max(1, int(segment_length * (1 - overlap_ratio)))
    
    for i in range(0, N, step_size):
        end_idx = min(i + segment_length, N)
        segment = reference_trajectory[i:end_idx]
        
        if len(segment) < 2:
            break
        
        # Initial bounds
        y_min = np.min(segment[:, 0]) - corridor_width
        y_max = np.max(segment[:, 0]) + corridor_width
        z_min = np.min(segment[:, 1]) - corridor_width
        z_max = np.max(segment[:, 1]) + corridor_width
        
        segment_center = np.mean(segment, axis=0)
        
        # Shrink to avoid obstacles
        for obs in obstacles:
            obs_center = obs['center']
            total_clearance = obs['radius'] + obs['safety_margin']
            
            obs_y_min = obs_center[0] - total_clearance
            obs_y_max = obs_center[0] + total_clearance
            obs_z_min = obs_center[1] - total_clearance
            obs_z_max = obs_center[1] + total_clearance
            
            y_overlap = not (y_max < obs_y_min or y_min > obs_y_max)
            z_overlap = not (z_max < obs_z_min or z_min > obs_z_max)
            
            if y_overlap and z_overlap:
                if segment_center[0] < obs_center[0]:
                    y_max = min(y_max, obs_y_min)
                else:
                    y_min = max(y_min, obs_y_max)
                
                if segment_center[1] < obs_center[1]:
                    z_max = min(z_max, obs_z_min)
                else:
                    z_min = max(z_min, obs_z_max)
        
        # *** NEW: Check if corridor is wide enough ***
        y_width = y_max - y_min
        z_width = z_max - z_min
        
        # If too narrow, expand symmetrically (accept some overlap with safety margin)
        if y_width < min_corridor_width:
            expand_y = (min_corridor_width - y_width) / 2
            y_min -= expand_y
            y_max += expand_y
            print(f"⚠ Expanded narrow corridor at index {i} in y-direction")
        
        if z_width < min_corridor_width:
            expand_z = (min_corridor_width - z_width) / 2
            z_min -= expand_z
            z_max += expand_z
            print(f"⚠ Expanded narrow corridor at index {i} in z-direction")
        
        # Store corridor
        center = np.mean(segment, axis=0)
        corridors.append({
            'y_min': y_min, 
            'y_max': y_max,
            'z_min': z_min, 
            'z_max': z_max,
            'start_idx': i, 
            'end_idx': end_idx,
            'center': center
        })
    
    print(f"✓ Generated {len(corridors)} corridors")
    return corridors


def find_gaps(indices):
    """Find continuous ranges in uncovered indices."""
    if len(indices) == 0:
        return []
    
    gaps = []
    start = indices[0]
    prev = indices[0]
    
    for idx in indices[1:]:
        if idx != prev + 1:
            gaps.append((start, prev))
            start = idx
        prev = idx
    gaps.append((start, prev))
    
    return gaps

def fill_corridor_gaps(corridors, trajectory, obstacles, corridor_width=0.3):
    """Fill gaps in corridor coverage."""
    
    N = len(trajectory)
    covered = np.zeros(N, dtype=bool)
    
    for corridor in corridors:
        covered[corridor['start_idx']:corridor['end_idx']] = True
    
    uncovered = np.where(~covered)[0]
    
    if len(uncovered) == 0:
        return corridors
    
    print(f"Filling {len(uncovered)} uncovered points...")
    
    # Group uncovered indices into continuous segments
    gaps = find_gaps(uncovered)
    
    for gap_start, gap_end in gaps:
        # Create corridor for gap
        segment = trajectory[gap_start:gap_end+1]
        
        y_min = np.min(segment[:, 0]) - corridor_width
        y_max = np.max(segment[:, 0]) + corridor_width
        z_min = np.min(segment[:, 1]) - corridor_width
        z_max = np.max(segment[:, 1]) + corridor_width
        
        # Shrink for obstacles (same logic as before)
        segment_center = np.mean(segment, axis=0)
        
        for obs in obstacles:
            obs_center = obs['center']
            total_clearance = obs['radius'] + obs['safety_margin']
            
            obs_y_min = obs_center[0] - total_clearance
            obs_y_max = obs_center[0] + total_clearance
            obs_z_min = obs_center[1] - total_clearance
            obs_z_max = obs_center[1] + total_clearance
            
            y_overlap = not (y_max < obs_y_min or y_min > obs_y_max)
            z_overlap = not (z_max < obs_z_min or z_min > obs_z_max)
            
            if y_overlap and z_overlap:
                if segment_center[0] < obs_center[0]:
                    y_max = min(y_max, obs_y_min)
                else:
                    y_min = max(y_min, obs_y_max)
                
                if segment_center[1] < obs_center[1]:
                    z_max = min(z_max, obs_z_min)
                else:
                    z_min = max(z_min, obs_z_max)
        
        corridors.append({
            'y_min': y_min,
            'y_max': y_max,
            'z_min': z_min,
            'z_max': z_max,
            'start_idx': gap_start,
            'end_idx': gap_end + 1,
            'center': segment_center
        })
    
    # Sort corridors by start_idx
    corridors = sorted(corridors, key=lambda c: c['start_idx'])
    
    print(f"✓ Filled gaps, now have {len(corridors)} total corridors")
    return corridors



def verify_corridor_coverage_comprehensive(corridors, trajectory_length, mpc_horizon):
    """
    Comprehensive check that verifies:
    1. Every trajectory point is covered
    2. Every MPC horizon window has valid corridors
    3. No discontinuities in corridor bounds
    """
    
    print("\n" + "="*70)
    print("COMPREHENSIVE CORRIDOR COVERAGE VERIFICATION")
    print("="*70)
    
    # Check 1: Basic coverage
    covered = np.zeros(trajectory_length, dtype=bool)
    for corridor in corridors:
        covered[corridor['start_idx']:corridor['end_idx']] = True
    
    uncovered_indices = np.where(~covered)[0]
    if len(uncovered_indices) > 0:
        print(f"❌ {len(uncovered_indices)} trajectory points have NO corridor coverage")
        print(f"   Uncovered indices: {uncovered_indices[:20]}...")  # Show first 20
        return False
    else:
        print(f"✓ All {trajectory_length} trajectory points have corridor coverage")
    
    # Check 2: Horizon window coverage
    print(f"\nChecking MPC horizon windows (N={mpc_horizon})...")
    
    horizon_issues = []
    for i in range(trajectory_length - mpc_horizon):
        for h in range(mpc_horizon + 1):  # Include all stages
            idx = i + h
            
            # Find corridors covering this index
            covering = [c for c in corridors 
                       if c['start_idx'] <= idx < c['end_idx']]
            
            if not covering:
                horizon_issues.append((i, idx))
    
    if horizon_issues:
        print(f"❌ {len(horizon_issues)} horizon window issues found")
        print(f"   First few: {horizon_issues[:5]}")
        return False
    else:
        print(f"✓ All horizon windows properly covered")
    
    # Check 3: Corridor bound discontinuities
    print(f"\nChecking for corridor bound discontinuities...")
    
    discontinuities = []
    for i in range(trajectory_length):
        # Get all corridors covering this point
        active = [c for c in corridors 
                 if c['start_idx'] <= i < c['end_idx']]
        
        if len(active) == 0:
            continue
        
        # Get union bounds
        y_min = min(c['y_min'] for c in active)
        y_max = max(c['y_max'] for c in active)
        z_min = min(c['z_min'] for c in active)
        z_max = max(c['z_max'] for c in active)
        
        # Check if bounds are reasonable (not collapsed)
        if (y_max - y_min) < 0.05 or (z_max - z_min) < 0.05:
            discontinuities.append((i, y_max - y_min, z_max - z_min))
    
    if discontinuities:
        print(f"⚠ {len(discontinuities)} points with narrow corridors")
        print(f"   First few: {discontinuities[:5]}")
        print(f"   (These might cause issues but not necessarily gaps)")
    else:
        print(f"✓ No narrow corridor issues")
    
    # Check 4: Visual gap detection - look for y or z bound jumps
    print(f"\nChecking for bound discontinuities between adjacent points...")
    
    bound_jumps = []
    for i in range(trajectory_length - 1):
        # Get bounds at point i
        active_i = [c for c in corridors if c['start_idx'] <= i < c['end_idx']]
        if not active_i:
            continue
        
        y_min_i = min(c['y_min'] for c in active_i)
        y_max_i = max(c['y_max'] for c in active_i)
        z_min_i = min(c['z_min'] for c in active_i)
        z_max_i = max(c['z_max'] for c in active_i)
        
        # Get bounds at point i+1
        active_i1 = [c for c in corridors if c['start_idx'] <= i+1 < c['end_idx']]
        if not active_i1:
            continue
        
        y_min_i1 = min(c['y_min'] for c in active_i1)
        y_max_i1 = max(c['y_max'] for c in active_i1)
        z_min_i1 = min(c['z_min'] for c in active_i1)
        z_max_i1 = max(c['z_max'] for c in active_i1)
        
        # Check for large jumps (potential gaps in visualization)
        y_jump = max(abs(y_min_i1 - y_min_i), abs(y_max_i1 - y_max_i))
        z_jump = max(abs(z_min_i1 - z_min_i), abs(z_max_i1 - z_max_i))
        
        if y_jump > 0.3 or z_jump > 0.3:  # Large jump threshold
            bound_jumps.append((i, y_jump, z_jump))
    
    if bound_jumps:
        print(f"⚠ {len(bound_jumps)} large corridor bound jumps detected")
        print(f"   These create the 'visual gaps' you see")
        print(f"   First few: {bound_jumps[:10]}")
    else:
        print(f"✓ No large bound jumps")
    
    print("="*70 + "\n")
    
    return len(uncovered_indices) == 0 and len(horizon_issues) == 0


def smooth_corridor_transitions(corridors):
    """Smooth corridor bound transitions to eliminate visual gaps."""
    
    if len(corridors) < 2:
        return corridors
    
    # Sort by start index
    corridors = sorted(corridors, key=lambda c: c['start_idx'])
    
    for i in range(len(corridors) - 1):
        curr = corridors[i]
        next_c = corridors[i + 1]
        
        # If corridors overlap, ensure their bounds also overlap
        overlap_start = max(curr['start_idx'], next_c['start_idx'])
        overlap_end = min(curr['end_idx'], next_c['end_idx'])
        
        if overlap_end > overlap_start:  # They overlap
            # Expand bounds to ensure union covers both
            y_min_union = min(curr['y_min'], next_c['y_min'])
            y_max_union = max(curr['y_max'], next_c['y_max'])
            z_min_union = min(curr['z_min'], next_c['z_min'])
            z_max_union = max(curr['z_max'], next_c['z_max'])
            
            # Apply to both (optional: only to overlap region)
            curr['y_min'] = y_min_union
            curr['y_max'] = y_max_union
            curr['z_min'] = z_min_union
            curr['z_max'] = z_max_union
            
            next_c['y_min'] = y_min_union
            next_c['y_max'] = y_max_union
            next_c['z_min'] = z_min_union
            next_c['z_max'] = z_max_union
    
    return corridors

def make_quad_animation(x1_log, x2_log=None, obstacles=None, d_safe=None,
                        x1_ref=None, x2_ref=None,
                        dt=0.033,
                        filename='results/animation.mp4'):
    """
    Animated trajectory visualiser.

    Parameters
    ----------
    x1_log    : (T, >=2) array -- agent 1 state log
    x2_log    : (T, >=2) array or None -- agent 2 (None = single agent)
    obstacles : list of dicts with 'center', 'radius', 'safety_margin'
    d_safe    : float or None -- inter-agent safety distance
    x1_ref    : (T, 2) array or None -- agent 1 reference path
    x2_ref    : (T, 2) array or None -- agent 2 reference path
    dt        : float -- timestep for timestamp display
    filename  : str -- output path (.mp4)
    """
    print("Generating animation...")
    two_agents = x2_log is not None
    obstacles  = obstacles or []

    fig, ax = plt.subplots(figsize=(10, 8))

    # ── Obstacles -- red fill, dashed safety margin ───────────────────────────
    for obs in obstacles:
        ax.add_patch(Circle(obs['center'], obs['radius'],
                            color='red', alpha=0.7, zorder=2,
                            label='_nolegend_'))
        margin = obs['radius'] + obs.get('safety_margin', 0.0)
        ax.add_patch(Circle(obs['center'], margin,
                            color='red', alpha=0.3, fill=False,
                            linestyle='--', lw=1.5, zorder=2,
                            label='_nolegend_'))
    if obstacles:
        ax.add_patch(Circle((0, 0), 0, color='red', alpha=0.7,
                            label='Obstacle'))

    # ── Axis limits ───────────────────────────────────────────────────────────
    all_x = x1_log[:, 0].copy()
    all_y = x1_log[:, 1].copy()
    if two_agents:
        all_x = np.concatenate([all_x, x2_log[:, 0]])
        all_y = np.concatenate([all_y, x2_log[:, 1]])
    for obs in obstacles:
        margin = obs['radius'] + obs.get('safety_margin', 0.0)
        cx, cy = obs['center']
        all_x  = np.append(all_x, [cx - margin, cx + margin])
        all_y  = np.append(all_y, [cy - margin, cy + margin])
    if x1_ref is not None:
        all_x = np.concatenate([all_x, x1_ref[:, 0]])
        all_y = np.concatenate([all_y, x1_ref[:, 1]])
    if two_agents and x2_ref is not None:
        all_x = np.concatenate([all_x, x2_ref[:, 0]])
        all_y = np.concatenate([all_y, x2_ref[:, 1]])

    pad_x = 0.3
    pad_y = 0.25
    ax.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
    ax.set_ylim(all_y.min() - pad_y, all_y.max() + pad_y)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(r'$x$ (m)')
    ax.set_ylabel(r'$y$ (m)')
    ax.set_title(
        f'{"Two Agents" if two_agents else "Single Agent"} — Koopman MPC',
        fontsize=13)

    # ── Static reference paths ────────────────────────────────────────────────
    if x1_ref is not None:
        ax.plot(x1_ref[:, 0], x1_ref[:, 1],
                'b--', lw=1.2, alpha=0.5, zorder=1, label='Agent 1 ref')
    if two_agents and x2_ref is not None:
        ax.plot(x2_ref[:, 0], x2_ref[:, 1],
                'r--', lw=1.2, alpha=0.5, zorder=1, label='Agent 2 ref')

    # ── Violation helpers ─────────────────────────────────────────────────────
    def _obs_hit_now(pos, obs_list):
        for obs in obs_list:
            center = np.array(obs['center'])
            d      = obs['radius'] + obs.get('safety_margin', 0.0)
            if np.linalg.norm(pos - center) < d:
                return True
        return False

    # ── Animated artists ──────────────────────────────────────────────────────
    trail_len = 60

    # Agent 1
    q1_path,       = ax.plot([], [], 'b-', lw=2.0, alpha=0.4, zorder=3,
                             label='Agent 1 path')
    q1_trail,      = ax.plot([], [], 'b-', lw=2.8, alpha=0.9, zorder=4)
    q1_dot,        = ax.plot([], [], 'bo', ms=14,  zorder=6, label='Agent 1')
    q1_obs_viol,   = ax.plot([], [], 'ro', ms=5,   zorder=7, alpha=0.9,
                             label='Obs violation A1')

    if two_agents:
        q2_path,     = ax.plot([], [], 'r-', lw=2.0, alpha=0.4, zorder=3,
                               label='Agent 2 path')
        q2_trail,    = ax.plot([], [], 'r-', lw=2.8, alpha=0.9, zorder=4)
        q2_dot,      = ax.plot([], [], 'ro', ms=14,  zorder=6, label='Agent 2')
        q2_obs_viol, = ax.plot([], [], 'ro', ms=5,   zorder=7, alpha=0.9,
                               label='Obs violation A2')
        a_viol1,     = ax.plot([], [], 'mo', ms=5,   zorder=7, alpha=0.9,
                               label='Inter-agent violation')
        a_viol2,     = ax.plot([], [], 'mo', ms=5,   zorder=7, alpha=0.9,
                               label='_nolegend_')

    # Inter-agent safety circle
    safe_circ = None
    if two_agents and d_safe is not None:
        safe_circ = plt.Circle((0, 0), d_safe, color='purple',
                               fill=False, linestyle=':', lw=1.5,
                               alpha=0.7, zorder=4,
                               label=f'Safety zone (r={d_safe:.2f}m)')
        ax.add_patch(safe_circ)

    dtxt = ax.text(0.02, 0.96, '', transform=ax.transAxes,
                   fontsize=11, va='top', family='monospace',
                   bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    # ax.legend(fontsize=9, loc='upper right')

    skip = max(1, len(x1_log) // 400)

    # Violation history buffers
    viol1_x,       viol1_y       = [], []
    viol2_x,       viol2_y       = [], []
    agent_viol1_x, agent_viol1_y = [], []
    agent_viol2_x, agent_viol2_y = [], []

    # ── Init ──────────────────────────────────────────────────────────────────
    def init():
        q1_dot.set_data([], [])
        q1_trail.set_data([], [])
        q1_path.set_data([], [])
        q1_obs_viol.set_data([], [])
        artists = [q1_dot, q1_trail, q1_path, q1_obs_viol, dtxt]
        if two_agents:
            q2_dot.set_data([], [])
            q2_trail.set_data([], [])
            q2_path.set_data([], [])
            q2_obs_viol.set_data([], [])
            a_viol1.set_data([], [])
            a_viol2.set_data([], [])
            artists += [q2_dot, q2_trail, q2_path,
                        q2_obs_viol, a_viol1, a_viol2]
        if safe_circ:
            artists.append(safe_circ)
        return artists

    # ── Update ────────────────────────────────────────────────────────────────
    def update(frame):
        i  = min(frame * skip, len(x1_log) - 1)
        s  = max(0, i - trail_len)
        p1 = x1_log[i, :2]

        # Agent 1 path + trail
        q1_dot.set_data([p1[0]], [p1[1]])
        q1_trail.set_data(x1_log[s:i+1, 0], x1_log[s:i+1, 1])
        q1_path.set_data(x1_log[:i+1, 0],   x1_log[:i+1, 1])

        # Agent 1 obstacle violations
        obs_hit1 = _obs_hit_now(p1, obstacles)
        if obs_hit1:
            viol1_x.append(p1[0])
            viol1_y.append(p1[1])
        q1_obs_viol.set_data(viol1_x, viol1_y)

        artists  = [q1_dot, q1_trail, q1_path, q1_obs_viol, dtxt]
        status   = []
        any_viol = obs_hit1

        if two_agents:
            p2 = x2_log[i, :2]

            # Agent 2 path + trail
            q2_dot.set_data([p2[0]], [p2[1]])
            q2_trail.set_data(x2_log[s:i+1, 0], x2_log[s:i+1, 1])
            q2_path.set_data(x2_log[:i+1, 0],   x2_log[:i+1, 1])

            # Agent 2 obstacle violations
            obs_hit2 = _obs_hit_now(p2, obstacles)
            if obs_hit2:
                viol2_x.append(p2[0])
                viol2_y.append(p2[1])
            q2_obs_viol.set_data(viol2_x, viol2_y)

            # Inter-agent violations
            dist       = np.linalg.norm(p1 - p2)
            agent_viol = d_safe is not None and dist < d_safe
            if agent_viol:
                agent_viol1_x.append(p1[0]); agent_viol1_y.append(p1[1])
                agent_viol2_x.append(p2[0]); agent_viol2_y.append(p2[1])
            a_viol1.set_data(agent_viol1_x, agent_viol1_y)
            a_viol2.set_data(agent_viol2_x, agent_viol2_y)

            any_viol = any_viol or obs_hit2 or agent_viol

            if safe_circ:
                safe_circ.center = (p1[0], p1[1])
                artists.append(safe_circ)

            artists += [q2_dot, q2_trail, q2_path,
                        q2_obs_viol, a_viol1, a_viol2]

            status.append(f'd={dist:.3f}m {"⚠" if agent_viol else "✓"}')
            if obs_hit1: status.append('A1 obs ⚠')
            if obs_hit2: status.append('A2 obs ⚠')
        else:
            if obs_hit1: status.append('obs ⚠')

        color = 'red' if any_viol else ('black' if not two_agents else 'darkgreen')
        dtxt.set_text(
            f"t={i*dt:.1f}s  " + ('  '.join(status) if status else '✓ safe'))
        dtxt.set_color(color)

        return artists

    # ── Save ──────────────────────────────────────────────────────────────────
    ani = animation.FuncAnimation(
        fig, update,
        frames=len(x1_log) // skip,
        init_func=init, blit=True, interval=30)

    ani.save(filename, writer='ffmpeg', fps=30,
             extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
    print(f"  ✓ Saved to {filename}")
    plt.close(fig)


    """
manipulator_animation.py
========================
Animation functions for Franka FR3 manipulator trajectory visualisation.

Provides:
  - make_manipulator_animation_2d()  -- 2D projected animation (xy/xz/yz)
  - make_manipulator_animation_3d()  -- 3D Cartesian animation

Both functions show:
  - EE path revealing over time
  - Corridor boxes/tubes
  - Joint obstacle projections
  - Violations appearing in real time (red)
  - Reference trajectory (dashed, shown upfront)
"""



# =============================================================================
# Shared helpers
# =============================================================================

def _obs_hit_now_cartesian(pos, cartesian_obstacles):
    """Check if Cartesian position violates any obstacle."""
    for obs in cartesian_obstacles:
        center = np.array(obs['center'])
        d      = obs['radius'] + obs.get('safety_margin', 0.0)
        if np.linalg.norm(pos[:len(center)] - center) < d:
            return True
    return False


def _corridor_hit_now(pos, corridors, projection='xz'):
    """Check if position is outside all corridors (violation)."""
    idx_map = {'xy': (0,1), 'xz': (0,2), 'yz': (1,2)}
    key_map = {
        'xy': ('x_min','x_max','y_min','y_max'),
        'xz': ('x_min','x_max','z_min','z_max'),
        'yz': ('y_min','y_max','z_min','z_max'),
    }
    i1, i2 = idx_map[projection]
    k1min, k1max, k2min, k2max = key_map[projection]

    inside_any = False
    for c in corridors:
        if (c[k1min] <= pos[i1] <= c[k1max] and
                c[k2min] <= pos[i2] <= c[k2max]):
            inside_any = True
            break
    return not inside_any


def _corridor_hit_3d(pos, corridors):
    """Check corridor violation in 3D."""
    inside_any = False
    for c in corridors:
        if (c.get('x_min', -np.inf) <= pos[0] <= c.get('x_max', np.inf) and
                c.get('y_min', -np.inf) <= pos[1] <= c.get('y_max', np.inf) and
                c.get('z_min', -np.inf) <= pos[2] <= c.get('z_max', np.inf)):
            inside_any = True
            break
    return not inside_any


# =============================================================================
# 2D Animation
# =============================================================================

def make_manipulator_animation_2d(
        actual_trajectory,
        reference_trajectory=None,
        corridors=None,
        cartesian_obstacles=None,
        projection='xz',
        dt=0.01,
        trail_len=80,
        title='Manipulator EE Trajectory',
        filename='results/manipulator_2d.mp4'):
    """
    2D projected animation of manipulator end-effector trajectory.

    Parameters
    ----------
    actual_trajectory    : (T, 3) EE Cartesian positions
    reference_trajectory : (T, 3) or None -- reference EE path
    corridors            : list of corridor dicts with x/y/z_min/max keys
    cartesian_obstacles  : list of dicts with 'center'(2D), 'radius',
                           'safety_margin' in the projected plane
    projection           : 'xy' | 'xz' | 'yz'
    dt                   : timestep in seconds
    trail_len            : number of recent frames in bright trail
    title                : figure title
    filename             : output .mp4 path
    """
    print(f"Generating 2D [{projection}] manipulator animation...")
    corridors           = corridors           or []
    cartesian_obstacles = cartesian_obstacles or []

    # Axis mapping
    idx_map  = {'xy': (0,1), 'xz': (0,2), 'yz': (1,2)}
    key_map  = {
        'xy': ('x_min','x_max','y_min','y_max'),
        'xz': ('x_min','x_max','z_min','z_max'),
        'yz': ('y_min','y_max','z_min','z_max'),
    }
    lab_map  = {'xy': ('x','y'), 'xz': ('x','z'), 'yz': ('y','z')}
    i1, i2   = idx_map[projection]
    k1min, k1max, k2min, k2max = key_map[projection]
    l1, l2   = lab_map[projection]

    fig, ax = plt.subplots(figsize=(11, 9))
    

    # ── Corridor boxes ────────────────────────────────────────────────────────
    for ci, corridor in enumerate(corridors):
        color = 'lightblue' if ci % 2 == 0 else 'lightgreen'
        edge  = 'steelblue' if ci % 2 == 0 else 'seagreen'
        w = corridor[k1max] - corridor[k1min]
        h = corridor[k2max] - corridor[k2min]
        ax.add_patch(Rectangle(
            (corridor[k1min], corridor[k2min]), w, h,
            facecolor=color, edgecolor=edge,
            alpha=0.20, linewidth=1.5, linestyle='--',
            label='Corridor' if ci == 0 else '', zorder=1))

    # ── Cartesian obstacles ───────────────────────────────────────────────────
    for oi, obs in enumerate(cartesian_obstacles):
        c2d = obs['center']
        r   = obs['radius']
        m   = obs.get('safety_margin', 0.0)
        ax.add_patch(Circle(c2d, r,
                            facecolor='red', edgecolor='darkred',
                            alpha=0.5, zorder=3,
                            label='Obstacle' if oi == 0 else ''))
        ax.add_patch(Circle(c2d, r + m,
                            facecolor='none', edgecolor='red',
                            alpha=0.6, linewidth=1.5,
                            linestyle='--', zorder=3))

    # ── Reference (static, shown upfront) ─────────────────────────────────────
    if reference_trajectory is not None:
        ax.plot(reference_trajectory[:, i1],
                reference_trajectory[:, i2],
                'k--', lw=2.0, alpha=0.5, zorder=2, label='Reference')

    # ── Axis limits ───────────────────────────────────────────────────────────
    all1 = actual_trajectory[:, i1]
    all2 = actual_trajectory[:, i2]
    if reference_trajectory is not None:
        all1 = np.concatenate([all1, reference_trajectory[:, i1]])
        all2 = np.concatenate([all2, reference_trajectory[:, i2]])
    for obs in cartesian_obstacles:
        m = obs['radius'] + obs.get('safety_margin', 0.0)
        all1 = np.append(all1, [obs['center'][0]-m, obs['center'][0]+m])
        all2 = np.append(all2, [obs['center'][1]-m, obs['center'][1]+m])
    pad = 0.05
    ax.set_xlim(all1.min()-pad, all1.max()+pad)
    ax.set_ylim(all2.min()-pad, all2.max()+pad)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.set_xlabel(rf'{l1} (m)')
    ax.set_ylabel(rf'{l2} (m)')
    # ── Animated artists ──────────────────────────────────────────────────────
    # Growing safe path
    ee_path,  = ax.plot([], [], color='seagreen', lw=2.5, alpha=0.9,
                        zorder=5, label='EE path (safe)')
    # Bright recent trail
    ee_trail, = ax.plot([], [], color='seagreen', lw=3.0, alpha=0.9,
                        zorder=6)
    # EE dot
    ee_dot,   = ax.plot([], [], 'o', color='royalblue', ms=12,
                        markeredgecolor='navy', markeredgewidth=2,
                        zorder=8, label='EE')

    # Corridor violation path (red)
    corr_viol_path, = ax.plot([], [], color='crimson', lw=3.5, alpha=0.9,
                               zorder=9, label='Corridor violation')
    # Obstacle violation path (orange)
    obs_viol_path,  = ax.plot([], [], color='darkorange', lw=3.5, alpha=0.9,
                               zorder=9, label='Obs violation')

    # Start / goal static markers
    ax.plot(actual_trajectory[0,  i1], actual_trajectory[0,  i2],
            'o', color='royalblue', ms=16,
            markeredgecolor='navy', markeredgewidth=3,
            label='Start', zorder=15)
    ax.plot(actual_trajectory[-1, i1], actual_trajectory[-1, i2],
            '*', color='mediumpurple', ms=22,
            markeredgecolor='indigo', markeredgewidth=3,
            label='Goal', zorder=15)

    # Info text
    dtxt = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                   fontsize=10, va='top', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='white',
                             alpha=0.85, edgecolor='gray'))

    # ax.legend(fontsize=9, loc='upper right', framealpha=0.9, ncol=2)

    skip = max(1, len(actual_trajectory) // 500)

    # Violation history
    # Start with nan so segments never connect to origin
    corr_segs_x, corr_segs_y = [np.nan], [np.nan]
    obs_segs_x,  obs_segs_y  = [np.nan], [np.nan]
    safe_segs_x, safe_segs_y = [np.nan], [np.nan]
    prev_state = [None]   # 'safe' | 'corr' | 'obs'

    # ── Init ──────────────────────────────────────────────────────────────────
    def init():
        ee_dot.set_data([], [])
        ee_trail.set_data([], [])
        ee_path.set_data([], [])
        corr_viol_path.set_data([], [])
        obs_viol_path.set_data([], [])
        return (ee_dot, ee_trail, ee_path,
                corr_viol_path, obs_viol_path, dtxt)

    # ── Update ────────────────────────────────────────────────────────────────
    # ── Update ────────────────────────────────────────────────────────────────
    def update(frame):
        i   = min(frame * skip, len(actual_trajectory) - 1)
        s   = max(0, i - trail_len)
        pos = actual_trajectory[i]

        ee_dot.set_data([pos[i1]], [pos[i2]])
        ee_trail.set_data(actual_trajectory[s:i+1, i1],
                          actual_trajectory[s:i+1, i2])

        c_hit = _corridor_hit_now(pos, corridors, projection)
        o_hit = _obs_hit_now_cartesian(pos[[i1, i2]], cartesian_obstacles)

        # Determine current state
        if c_hit:
            cur_state = 'corr'
        elif o_hit:
            cur_state = 'obs'
        else:
            cur_state = 'safe'

        # Insert nan break when state changes
        if prev_state[0] is not None and prev_state[0] != cur_state:
            safe_segs_x.append(np.nan); safe_segs_y.append(np.nan)
            corr_segs_x.append(np.nan); corr_segs_y.append(np.nan)
            obs_segs_x.append(np.nan);  obs_segs_y.append(np.nan)
        prev_state[0] = cur_state

        if cur_state == 'corr':
            corr_segs_x.append(pos[i1]); corr_segs_y.append(pos[i2])
        elif cur_state == 'obs':
            obs_segs_x.append(pos[i1]);  obs_segs_y.append(pos[i2])
        else:
            safe_segs_x.append(pos[i1]); safe_segs_y.append(pos[i2])

        ee_path.set_data(safe_segs_x, safe_segs_y)
        corr_viol_path.set_data(corr_segs_x, corr_segs_y)
        obs_viol_path.set_data(obs_segs_x,  obs_segs_y)

        status = []
        any_v  = c_hit or o_hit
        if c_hit: status.append('corridor ⚠')
        if o_hit: status.append('obs ⚠')
        color = 'red' if any_v else 'darkgreen'
        dtxt.set_text(
            f"t={i*dt:.3f}s  " +
            ('  '.join(status) if status else '✓ safe'))
        dtxt.set_color(color)

        return (ee_dot, ee_trail, ee_path,
                corr_viol_path, obs_viol_path, dtxt)

    ani = animation.FuncAnimation(
        fig, update, frames=len(actual_trajectory) // skip,
        init_func=init, blit=True, interval=30)
    ani.save(filename, writer='ffmpeg', fps=30,
             extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
    print(f"  ✓ Saved to {filename}")
    plt.close(fig)


# =============================================================================
# 3D Animation
# =============================================================================

def make_manipulator_animation_3d(
        actual_trajectory,
        reference_trajectory=None,
        corridors=None,
        cartesian_obstacles_3d=None,
        dt=0.005,
        trail_len=80,
        title='Manipulator EE Trajectory (3D)',
        filename='results/manipulator_3d.mp4'):
    """
    3D animation of manipulator end-effector trajectory.

    Parameters
    ----------
    actual_trajectory      : (T, 3) EE Cartesian positions
    reference_trajectory   : (T, 3) or None
    corridors              : list of corridor dicts with x/y/z_min/max
    cartesian_obstacles_3d : list of dicts with 'center'(3D), 'radius',
                             'safety_margin'
    dt                     : timestep in seconds
    trail_len              : recent trail length
    title                  : figure title
    filename               : output .mp4 path
    """
    print("Generating 3D manipulator animation...")
    corridors              = corridors              or []
    cartesian_obstacles_3d = cartesian_obstacles_3d or []

    fig = plt.figure(figsize=(12, 9))
    ax  = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=-20, azim=-0) 

    # ── Corridor boxes (wireframe) ────────────────────────────────────────────
    def _draw_corridor_box(ax, corridor, color='steelblue', alpha=0.08):
        xmn, xmx = corridor.get('x_min',-0.5), corridor.get('x_max', 0.5)
        ymn, ymx = corridor.get('y_min',-0.5), corridor.get('y_max', 0.5)
        zmn, zmx = corridor.get('z_min', 0.0), corridor.get('z_max', 0.8)
        # 12 edges of the box
        edges = [
            ([xmn,xmx],[ymn,ymn],[zmn,zmn]),
            ([xmn,xmx],[ymx,ymx],[zmn,zmn]),
            ([xmn,xmx],[ymn,ymn],[zmx,zmx]),
            ([xmn,xmx],[ymx,ymx],[zmx,zmx]),
            ([xmn,xmn],[ymn,ymx],[zmn,zmn]),
            ([xmx,xmx],[ymn,ymx],[zmn,zmn]),
            ([xmn,xmn],[ymn,ymx],[zmx,zmx]),
            ([xmx,xmx],[ymn,ymx],[zmx,zmx]),
            ([xmn,xmn],[ymn,ymn],[zmn,zmx]),
            ([xmx,xmx],[ymn,ymn],[zmn,zmx]),
            ([xmn,xmn],[ymx,ymx],[zmn,zmx]),
            ([xmx,xmx],[ymx,ymx],[zmn,zmx]),
        ]
        for (xs, ys, zs) in edges:
            ax.plot(xs, ys, zs, color=color, alpha=0.5, lw=1.2,
                    linestyle='--')

    for ci, corridor in enumerate(corridors):
        color = 'steelblue' if ci % 2 == 0 else 'seagreen'
        _draw_corridor_box(ax, corridor, color=color)

    # ── Cartesian obstacles (spheres approximated by scatter) ─────────────────
    for oi, obs in enumerate(cartesian_obstacles_3d):
        c3d = np.array(obs['center'])
        r   = obs['radius'] + obs.get('safety_margin', 0.0)
        # Approximate sphere with surface points
        u   = np.linspace(0, 2*np.pi, 20)
        v   = np.linspace(0, np.pi,   12)
        sx  = c3d[0] + r * np.outer(np.cos(u), np.sin(v))
        sy  = c3d[1] + r * np.outer(np.sin(u), np.sin(v))
        sz  = c3d[2] + r * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(sx, sy, sz, color='red', alpha=0.15, zorder=2)
        ax.plot_wireframe(sx, sy, sz, color='darkred', alpha=0.2,
                          linewidth=0.5, rstride=3, cstride=3)
        ax.scatter(*c3d, color='darkred', s=60, zorder=5)

    # ── Reference (static) ───────────────────────────────────────────────────
    if reference_trajectory is not None:
        ax.plot(reference_trajectory[:, 0],
                reference_trajectory[:, 1],
                reference_trajectory[:, 2],
                'k--', lw=1.5, alpha=0.5, label='Reference', zorder=2)

    # ── Axis limits ───────────────────────────────────────────────────────────
    all_pts = actual_trajectory.copy()
    if reference_trajectory is not None:
        all_pts = np.vstack([all_pts, reference_trajectory])
    pad = 0.1
    ax.set_xlim(all_pts[:,0].min()-pad, all_pts[:,0].max()+pad)
    ax.set_ylim(all_pts[:,1].min()-pad, all_pts[:,1].max()+pad)
    ax.set_zlim(all_pts[:,2].min()-pad, all_pts[:,2].max()+pad)
    ax.set_xlabel('X [m]', fontsize=10, fontweight='bold')
    ax.set_ylabel('Y [m]', fontsize=10, fontweight='bold')
    ax.set_zlabel('Z [m]', fontsize=10, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold')

    # Start / goal static
    ax.scatter(*actual_trajectory[0],  color='royalblue', s=150,
               marker='o', depthshade=False, zorder=10, label='Start')
    ax.scatter(*actual_trajectory[-1], color='mediumpurple', s=200,
               marker='*', depthshade=False, zorder=10, label='Goal')

    # ── Animated artists ──────────────────────────────────────────────────────
    # Safe path (green)
    safe_line,      = ax.plot([], [], [], color='seagreen', lw=2.0,
                              alpha=0.5, zorder=4, label='EE path (safe)')
    # Recent trail (bright)
    trail_line,     = ax.plot([], [], [], color='seagreen', lw=3.0,
                              alpha=0.9, zorder=5)
    # EE dot
    ee_scatter      = ax.scatter([], [], [], color='royalblue', s=120,
                                 depthshade=False, zorder=8, label='EE')
    # Corridor violation (red)
    corr_viol_line, = ax.plot([], [], [], color='crimson', lw=3.5,
                              alpha=0.9, zorder=9,
                              label='Corridor violation')
    # Obstacle violation (orange)
    obs_viol_line,  = ax.plot([], [], [], color='darkorange', lw=3.5,
                              alpha=0.9, zorder=9, label='Obs violation')

    ax.legend(fontsize=8, loc='upper left')

    # Info text (2D overlay via fig.text)
    dtxt = fig.text(0.02, 0.97, '', fontsize=10, va='top',
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='white',
                              alpha=0.85, edgecolor='gray'))

    skip = max(1, len(actual_trajectory) // 400)

    corr_vx, corr_vy, corr_vz = [np.nan], [np.nan], [np.nan]
    obs_vx,  obs_vy,  obs_vz  = [np.nan], [np.nan], [np.nan]
    safe_px, safe_py, safe_pz = [np.nan], [np.nan], [np.nan]
    prev_state = [None]

    # ── Init ──────────────────────────────────────────────────────────────────
    def init():
        safe_line.set_data([], []);      safe_line.set_3d_properties([])
        trail_line.set_data([], []);     trail_line.set_3d_properties([])
        corr_viol_line.set_data([], []); corr_viol_line.set_3d_properties([])
        obs_viol_line.set_data([], []);  obs_viol_line.set_3d_properties([])
        ee_scatter._offsets3d = ([], [], [])
        return (safe_line, trail_line, corr_viol_line,
                obs_viol_line, ee_scatter, dtxt)

    # ── Update ────────────────────────────────────────────────────────────────
    def update(frame):
        i   = min(frame * skip, len(actual_trajectory) - 1)
        s   = max(0, i - trail_len)
        pos = actual_trajectory[i]

        ee_scatter._offsets3d = ([pos[0]], [pos[1]], [pos[2]])
        trail_line.set_data(actual_trajectory[s:i+1, 0],
                            actual_trajectory[s:i+1, 1])
        trail_line.set_3d_properties(actual_trajectory[s:i+1, 2])

        c_hit = _corridor_hit_3d(pos, corridors)
        o_hit = _obs_hit_now_cartesian(pos, cartesian_obstacles_3d)

        if c_hit:
            cur_state = 'corr'
        elif o_hit:
            cur_state = 'obs'
        else:
            cur_state = 'safe'

        # Insert nan break when state changes
        if prev_state[0] is not None and prev_state[0] != cur_state:
            safe_px.append(np.nan); safe_py.append(np.nan); safe_pz.append(np.nan)
            corr_vx.append(np.nan); corr_vy.append(np.nan); corr_vz.append(np.nan)
            obs_vx.append(np.nan);  obs_vy.append(np.nan);  obs_vz.append(np.nan)
        prev_state[0] = cur_state

        if cur_state == 'corr':
            corr_vx.append(pos[0]); corr_vy.append(pos[1]); corr_vz.append(pos[2])
        elif cur_state == 'obs':
            obs_vx.append(pos[0]);  obs_vy.append(pos[1]);  obs_vz.append(pos[2])
        else:
            safe_px.append(pos[0]); safe_py.append(pos[1]); safe_pz.append(pos[2])

        safe_line.set_data(safe_px, safe_py)
        safe_line.set_3d_properties(safe_pz)
        corr_viol_line.set_data(corr_vx, corr_vy)
        corr_viol_line.set_3d_properties(corr_vz)
        obs_viol_line.set_data(obs_vx, obs_vy)
        obs_viol_line.set_3d_properties(obs_vz)

        status = []
        any_v  = c_hit or o_hit
        if c_hit: status.append('corridor ⚠')
        if o_hit: status.append('obs ⚠')
        color = 'red' if any_v else 'darkgreen'
        dtxt.set_text(
            f"t={i*dt:.3f}s  " +
            ('  '.join(status) if status else '✓ safe'))
        dtxt.set_color(color)

        return (safe_line, trail_line, corr_viol_line,
                obs_viol_line, ee_scatter, dtxt)

    ani = animation.FuncAnimation(
        fig, update, frames=len(actual_trajectory) // skip,
        init_func=init, blit=False,   # blit=False needed for 3D
        interval=30)
    ani.save(filename, writer='ffmpeg', fps=30,
             extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
    print(f"  ✓ Saved to {filename}")
    plt.close(fig)