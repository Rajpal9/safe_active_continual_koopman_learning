import numpy as np

class RRTStarPlanner:
    """RRT* path planner for 2D obstacle avoidance"""
    
    def __init__(self, start, goal, obstacles, bounds, max_iter=2000):
        """
        Args:
            start: [y, z] starting position
            goal: [y, z] goal position
            obstacles: list of dicts with 'center' and 'radius'
            bounds: [[y_min, y_max], [z_min, z_max]]
            max_iter: maximum iterations
        """
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.obstacles = obstacles
        self.bounds = np.array(bounds)
        self.max_iter = max_iter
        self.step_size = 0.3
        self.goal_sample_rate = 0.1
        self.search_radius = 1.0
        
    def plan(self):
        """Execute RRT* planning"""
        # Node structure: [position, cost, parent_idx]
        nodes = [{'pos': self.start, 'cost': 0, 'parent': None}]
        
        for i in range(self.max_iter):
            # Sample random point (bias toward goal)
            if np.random.rand() < self.goal_sample_rate:
                rand_point = self.goal
            else:
                rand_point = self._random_point()
            
            # Find nearest node
            nearest_idx = self._nearest_node(nodes, rand_point)
            nearest_pos = nodes[nearest_idx]['pos']
            
            # Steer toward random point
            new_pos = self._steer(nearest_pos, rand_point)
            
            # Check collision
            if self._collision_free(nearest_pos, new_pos):
                # Find nearby nodes for rewiring
                near_indices = self._near_nodes(nodes, new_pos)
                
                # Choose best parent
                min_cost = nodes[nearest_idx]['cost'] + np.linalg.norm(new_pos - nearest_pos)
                best_parent = nearest_idx
                
                for idx in near_indices:
                    cost = nodes[idx]['cost'] + np.linalg.norm(new_pos - nodes[idx]['pos'])
                    if cost < min_cost and self._collision_free(nodes[idx]['pos'], new_pos):
                        min_cost = cost
                        best_parent = idx
                
                # Add new node
                new_node = {'pos': new_pos, 'cost': min_cost, 'parent': best_parent}
                nodes.append(new_node)
                new_idx = len(nodes) - 1
                
                # Rewire nearby nodes
                for idx in near_indices:
                    cost = min_cost + np.linalg.norm(nodes[idx]['pos'] - new_pos)
                    if cost < nodes[idx]['cost'] and self._collision_free(new_pos, nodes[idx]['pos']):
                        nodes[idx]['parent'] = new_idx
                        nodes[idx]['cost'] = cost
                
                # Check if goal reached
                if np.linalg.norm(new_pos - self.goal) < self.step_size:
                    # Add goal node
                    goal_cost = min_cost + np.linalg.norm(self.goal - new_pos)
                    goal_node = {'pos': self.goal, 'cost': goal_cost, 'parent': new_idx}
                    nodes.append(goal_node)
                    print(f"✓ Path found in {i} iterations")
                    return self._extract_path(nodes)
        
        print("⚠️  Max iterations reached, no path found")
        return None
    
    def _random_point(self):
        """Generate random point in bounds"""
        return np.array([
            np.random.uniform(self.bounds[0, 0], self.bounds[0, 1]),
            np.random.uniform(self.bounds[1, 0], self.bounds[1, 1])
        ])
    
    def _nearest_node(self, nodes, point):
        """Find nearest node to point"""
        distances = [np.linalg.norm(node['pos'] - point) for node in nodes]
        return np.argmin(distances)
    
    def _near_nodes(self, nodes, point):
        """Find nodes within search radius"""
        indices = []
        for i, node in enumerate(nodes):
            if np.linalg.norm(node['pos'] - point) < self.search_radius:
                indices.append(i)
        return indices
    
    def _steer(self, from_pos, to_pos):
        """Steer from one position toward another"""
        direction = to_pos - from_pos
        distance = np.linalg.norm(direction)
        if distance < self.step_size:
            return to_pos
        else:
            return from_pos + (direction / distance) * self.step_size
    
    def _collision_free(self, from_pos, to_pos):
        """Check if path segment is collision-free"""
        # Check multiple points along the line
        num_checks = int(np.linalg.norm(to_pos - from_pos) / 0.05) + 1
        for alpha in np.linspace(0, 1, num_checks):
            point = from_pos + alpha * (to_pos - from_pos)
            for obs in self.obstacles:
                if np.linalg.norm(point - obs['center']) < obs['radius'] + 0.1:
                    return False
        return True
    
    def _extract_path(self, nodes):
        """Extract path from goal to start"""
        path = [nodes[-1]['pos']]  # Start from goal
        current_idx = nodes[-1]['parent']
        
        while current_idx is not None:
            path.append(nodes[current_idx]['pos'])
            current_idx = nodes[current_idx]['parent']
        
        return np.array(path[::-1])  # Reverse to get start->goal