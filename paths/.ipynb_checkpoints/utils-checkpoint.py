import numpy as np
from scipy.interpolate import splprep, splev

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