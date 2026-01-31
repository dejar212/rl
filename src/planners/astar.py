"""
A* and Hybrid A* path planning algorithms.

A* operates on a discrete grid and finds the optimal path.
Hybrid A* extends this to account for nonholonomic constraints.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Set
import heapq
import math
import numpy as np

from .base import Planner, PlannerResult, PlannerTimer
from ..core.environment import Environment
from ..core.robot import RobotState, RobotParams
from ..core.utils import normalize_angle, euclidean_distance


@dataclass(order=True)
class AStarNode:
    """Node for A* search."""
    f_cost: float  # f = g + h (total estimated cost)
    g_cost: float = field(compare=False)  # Cost from start
    position: Tuple[int, int] = field(compare=False)  # Grid position (gx, gy)
    parent: Optional[Tuple[int, int]] = field(compare=False, default=None)


@dataclass 
class HybridAStarNode:
    """
    Node for Hybrid A* search with continuous state.
    
    Accounts for robot orientation and kinematic constraints.
    """
    f_cost: float  # f = g + h
    g_cost: float  # Cost from start
    state: Tuple[float, float, float]  # Continuous state (x, y, theta)
    grid_index: Tuple[int, int, int]  # Discretized index (gx, gy, gtheta)
    parent: Optional['HybridAStarNode'] = None
    steering_angle: float = 0.0  # Steering angle used to reach this node
    
    def __lt__(self, other):
        return self.f_cost < other.f_cost


class AStar(Planner):
    """
    A* (A-Star) path planning on discrete grid.
    
    Optimal shortest path algorithm using heuristic search.
    Uses Euclidean distance as heuristic.
    """
    
    def __init__(self,
                 environment: Environment,
                 robot_params: Optional[RobotParams] = None,
                 diagonal_movement: bool = True):
        """
        Initialize A* planner.
        
        Args:
            environment: Environment with obstacles
            robot_params: Robot parameters
            diagonal_movement: Allow diagonal movement (8-connected vs 4-connected)
        """
        super().__init__(environment, robot_params)
        self.diagonal_movement = diagonal_movement
        
        # Precompute movement directions
        if diagonal_movement:
            # 8-connected grid
            self.directions = [
                (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),  # Cardinal
                (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414)  # Diagonal
            ]
        else:
            # 4-connected grid
            self.directions = [
                (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)
            ]
    
    def _heuristic(self, pos: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """
        Compute heuristic cost estimate (Euclidean distance).
        
        Args:
            pos: Current grid position
            goal: Goal grid position
            
        Returns:
            Estimated cost to goal
        """
        dx = abs(pos[0] - goal[0])
        dy = abs(pos[1] - goal[1])
        
        if self.diagonal_movement:
            # Octile distance (better admissible heuristic for 8-connected)
            return max(dx, dy) + (1.414 - 1) * min(dx, dy)
        else:
            # Manhattan distance for 4-connected
            return dx + dy
    
    def plan(self,
            start: Tuple[float, float] | RobotState,
            goal: Tuple[float, float] | RobotState,
            **kwargs) -> PlannerResult:
        """
        Plan path using A* algorithm.
        
        Args:
            start: Start position
            goal: Goal position
            
        Returns:
            PlannerResult with path
        """
        result = PlannerResult()
        
        with PlannerTimer() as timer:
            # Convert to grid coordinates
            start_pos = self._extract_position(start)
            goal_pos = self._extract_position(goal)
            
            start_grid = self.environment.world_to_grid(*start_pos)
            goal_grid = self.environment.world_to_grid(*goal_pos)
            
            # Check validity
            if not self.environment.is_grid_in_bounds(*start_grid):
                return result
            if not self.environment.is_grid_in_bounds(*goal_grid):
                return result
            
            robot_radius = self.robot_params.collision_radius
            
            if self.environment.check_collision(*start_pos, robot_radius):
                return result
            if self.environment.check_collision(*goal_pos, robot_radius):
                return result
            
            # Initialize search
            open_set: list[AStarNode] = []
            closed_set: Set[Tuple[int, int]] = set()
            g_costs: Dict[Tuple[int, int], float] = {start_grid: 0.0}
            parent_map: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start_grid: None}
            
            # For visualization
            explored_nodes: list[Tuple[int, int]] = []
            
            # Start node
            h = self._heuristic(start_grid, goal_grid)
            start_node = AStarNode(f_cost=h, g_cost=0.0, position=start_grid, parent=None)
            heapq.heappush(open_set, start_node)
            
            iterations = 0
            max_iterations = kwargs.get('max_iterations', 100000)
            
            while open_set and iterations < max_iterations:
                iterations += 1
                
                # Get node with lowest f-cost
                current = heapq.heappop(open_set)
                
                if current.position in closed_set:
                    continue
                
                closed_set.add(current.position)
                explored_nodes.append(current.position)
                
                # Visualization callback
                if iterations % 50 == 0:
                    self._notify_visualization({
                        'type': 'astar_progress',
                        'explored': list(explored_nodes),
                        'open_set_size': len(open_set),
                        'current': current.position
                    })
                
                # Goal reached?
                if current.position == goal_grid:
                    result.success = True
                    result.path = self._reconstruct_path(parent_map, goal_grid)
                    result.nodes_explored = len(closed_set)
                    result.iterations = iterations
                    break
                
                # Expand neighbors
                for dx, dy, step_cost in self.directions:
                    neighbor = (current.position[0] + dx, current.position[1] + dy)
                    
                    if neighbor in closed_set:
                        continue
                    
                    if not self.environment.is_grid_in_bounds(*neighbor):
                        continue
                    
                    # Check collision
                    world_pos = self.environment.grid_to_world(*neighbor)
                    if self.environment.check_collision(*world_pos, robot_radius):
                        continue
                    
                    # Calculate costs
                    tentative_g = current.g_cost + step_cost * self.environment.grid_resolution
                    
                    if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                        g_costs[neighbor] = tentative_g
                        parent_map[neighbor] = current.position
                        h = self._heuristic(neighbor, goal_grid)
                        f = tentative_g + h
                        heapq.heappush(open_set, AStarNode(
                            f_cost=f, g_cost=tentative_g, 
                            position=neighbor, parent=current.position
                        ))
            
            # Store debug data
            result.debug_data['explored_nodes'] = explored_nodes
            result.debug_data['open_set'] = [(n.position, n.f_cost) for n in open_set[:100]]
        
        result.planning_time = timer.elapsed
        if result.success:
            result.compute_path_length()
        
        return result
    
    def _reconstruct_path(self, 
                         parent_map: Dict[Tuple[int, int], Optional[Tuple[int, int]]],
                         goal: Tuple[int, int]) -> list[Tuple[float, float]]:
        """Reconstruct path from parent map."""
        path = []
        current = goal
        
        while current is not None:
            world_pos = self.environment.grid_to_world(*current)
            path.append(world_pos)
            current = parent_map.get(current)
        
        path.reverse()
        return path


class HybridAStar(Planner):
    """
    Hybrid A* path planning algorithm.
    
    Extends A* to handle nonholonomic constraints by:
    1. Using continuous state space (x, y, θ)
    2. Generating motion primitives that respect kinematics
    3. Using Dubins/RS curves for heuristic
    
    Reference: "Practical Search Techniques in Path Planning for 
               Autonomous Driving" (Dolgov et al., 2008)
    """
    
    # Discretization parameters
    XY_RESOLUTION = 0.5  # meters
    THETA_RESOLUTION = np.pi / 12  # 15 degrees
    
    def __init__(self,
                 environment: Environment,
                 robot_params: Optional[RobotParams] = None):
        """
        Initialize Hybrid A* planner.
        
        Args:
            environment: Environment with obstacles
            robot_params: Robot parameters
        """
        super().__init__(environment, robot_params)
        
        # Motion parameters
        self.wheelbase = 0.5  # Distance between axles (for bicycle model approx)
        self.step_length = 0.3  # Forward step length
        
        # Steering angles to explore
        self.steering_angles = np.linspace(
            -self.robot_params.omega_max * 0.5,
            self.robot_params.omega_max * 0.5,
            7  # Number of discrete steering inputs
        )
        
        # Direction (forward/backward)
        self.directions = [1.0]  # Forward only by default
        
        # Number of theta discretizations
        self.num_theta = int(2 * np.pi / self.THETA_RESOLUTION)
    
    def _state_to_index(self, 
                       x: float, y: float, theta: float) -> Tuple[int, int, int]:
        """Convert continuous state to discrete index."""
        gx = int(x / self.XY_RESOLUTION)
        gy = int(y / self.XY_RESOLUTION)
        gtheta = int((normalize_angle(theta) + np.pi) / self.THETA_RESOLUTION) % self.num_theta
        return (gx, gy, gtheta)
    
    def _motion_model(self,
                     x: float, y: float, theta: float,
                     steering: float, direction: float) -> Tuple[float, float, float]:
        """
        Compute next state using bicycle model.
        
        Args:
            x, y, theta: Current state
            steering: Steering angle (approximates curvature)
            direction: Forward (1) or backward (-1)
            
        Returns:
            New state (x', y', theta')
        """
        # Simplified bicycle kinematics
        d = self.step_length * direction
        
        if abs(steering) < 1e-6:
            # Straight motion
            new_x = x + d * math.cos(theta)
            new_y = y + d * math.sin(theta)
            new_theta = theta
        else:
            # Curved motion
            turning_radius = self.wheelbase / math.tan(abs(steering))
            if steering < 0:
                turning_radius = -turning_radius
            
            d_theta = d / turning_radius
            new_theta = normalize_angle(theta + d_theta)
            new_x = x + turning_radius * (math.sin(new_theta) - math.sin(theta))
            new_y = y - turning_radius * (math.cos(new_theta) - math.cos(theta))
        
        return (new_x, new_y, new_theta)
    
    def _heuristic(self, 
                  state: Tuple[float, float, float],
                  goal: Tuple[float, float, float]) -> float:
        """
        Heuristic that accounts for nonholonomic constraints.
        Uses a combination of Euclidean distance and heading difference.
        """
        x, y, theta = state
        gx, gy, gtheta = goal
        
        # Euclidean distance
        dist = euclidean_distance((x, y), (gx, gy))
        
        # Heading cost (accounts for needing to turn)
        angle_to_goal = math.atan2(gy - y, gx - x)
        heading_error = abs(normalize_angle(theta - angle_to_goal))
        
        # Minimum turning radius cost
        min_turn_radius = self.wheelbase / math.tan(max(abs(self.steering_angles)))
        turn_cost = heading_error * min_turn_radius * 0.5
        
        return dist + turn_cost
    
    def _check_trajectory_collision(self,
                                    x1: float, y1: float, theta1: float,
                                    x2: float, y2: float, theta2: float) -> bool:
        """Check if trajectory between two states collides."""
        robot_radius = self.robot_params.collision_radius
        
        # Check intermediate points
        num_checks = max(3, int(self.step_length / 0.1))
        for i in range(num_checks + 1):
            t = i / num_checks
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            
            if not self.environment.is_in_bounds(x, y):
                return True
            if self.environment.check_collision(x, y, robot_radius):
                return True
        
        return False
    
    def plan(self,
            start: Tuple[float, float] | RobotState,
            goal: Tuple[float, float] | RobotState,
            **kwargs) -> PlannerResult:
        """
        Plan path using Hybrid A* algorithm.
        
        Args:
            start: Start state (position or RobotState)
            goal: Goal state (position or RobotState)
            
        Returns:
            PlannerResult with kinematically feasible path
        """
        result = PlannerResult()
        
        with PlannerTimer() as timer:
            # Extract states
            start_state = self._extract_state(start)
            goal_state = self._extract_state(goal)
            
            start_tuple = (start_state.x, start_state.y, start_state.theta)
            goal_tuple = (goal_state.x, goal_state.y, goal_state.theta)
            
            robot_radius = self.robot_params.collision_radius
            
            # Validate start and goal
            if self.environment.check_collision(start_state.x, start_state.y, robot_radius):
                return result
            if self.environment.check_collision(goal_state.x, goal_state.y, robot_radius):
                return result
            
            # Initialize search
            open_set: list[HybridAStarNode] = []
            closed_set: Set[Tuple[int, int, int]] = set()
            node_map: Dict[Tuple[int, int, int], HybridAStarNode] = {}
            
            # For visualization
            explored_states: list[Tuple[float, float, float]] = []
            tree_edges: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            
            # Start node
            start_index = self._state_to_index(*start_tuple)
            h = self._heuristic(start_tuple, goal_tuple)
            start_node = HybridAStarNode(
                f_cost=h, g_cost=0.0,
                state=start_tuple, grid_index=start_index,
                parent=None
            )
            heapq.heappush(open_set, start_node)
            node_map[start_index] = start_node
            
            # Goal tolerance
            goal_tolerance_pos = kwargs.get('goal_tolerance_pos', 0.3)
            goal_tolerance_angle = kwargs.get('goal_tolerance_angle', np.pi / 6)
            
            iterations = 0
            max_iterations = kwargs.get('max_iterations', 50000)
            
            while open_set and iterations < max_iterations:
                iterations += 1
                
                # Get best node
                current = heapq.heappop(open_set)
                
                if current.grid_index in closed_set:
                    continue
                
                closed_set.add(current.grid_index)
                explored_states.append(current.state)
                
                # Visualization
                if iterations % 100 == 0:
                    self._notify_visualization({
                        'type': 'hybrid_astar_progress',
                        'explored': list(explored_states[-500:]),
                        'tree_edges': tree_edges[-1000:],
                        'current': current.state
                    })
                
                # Check if goal reached
                x, y, theta = current.state
                dist_to_goal = euclidean_distance((x, y), (goal_tuple[0], goal_tuple[1]))
                angle_to_goal = abs(normalize_angle(theta - goal_tuple[2]))
                
                if dist_to_goal < goal_tolerance_pos and angle_to_goal < goal_tolerance_angle:
                    result.success = True
                    result.path, result.path_with_orientation = self._reconstruct_path(current)
                    result.nodes_explored = len(closed_set)
                    result.iterations = iterations
                    break
                
                # Expand using motion primitives
                for direction in self.directions:
                    for steering in self.steering_angles:
                        # Compute next state
                        new_state = self._motion_model(x, y, theta, steering, direction)
                        new_x, new_y, new_theta = new_state
                        
                        # Check bounds
                        if not self.environment.is_in_bounds(new_x, new_y):
                            continue
                        
                        # Check collision along trajectory
                        if self._check_trajectory_collision(x, y, theta, new_x, new_y, new_theta):
                            continue
                        
                        # Discretize
                        new_index = self._state_to_index(*new_state)
                        
                        if new_index in closed_set:
                            continue
                        
                        # Compute costs
                        step_cost = self.step_length
                        # Penalize steering (smoother paths)
                        step_cost += 0.1 * abs(steering)
                        # Penalize direction changes
                        if current.steering_angle * steering < 0:
                            step_cost += 0.2
                        
                        tentative_g = current.g_cost + step_cost
                        
                        # Check if better path
                        if new_index not in node_map or tentative_g < node_map[new_index].g_cost:
                            h = self._heuristic(new_state, goal_tuple)
                            new_node = HybridAStarNode(
                                f_cost=tentative_g + h,
                                g_cost=tentative_g,
                                state=new_state,
                                grid_index=new_index,
                                parent=current,
                                steering_angle=steering
                            )
                            node_map[new_index] = new_node
                            heapq.heappush(open_set, new_node)
                            tree_edges.append(((x, y), (new_x, new_y)))
            
            # Store debug data
            result.debug_data['explored_states'] = explored_states
            result.debug_data['tree_edges'] = tree_edges
        
        result.planning_time = timer.elapsed
        if result.success:
            result.compute_path_length()
        
        return result
    
    def _reconstruct_path(self, 
                         goal_node: HybridAStarNode
                         ) -> Tuple[list[Tuple[float, float]], 
                                   list[Tuple[float, float, float]]]:
        """Reconstruct path from goal node."""
        path = []
        path_with_orientation = []
        
        current = goal_node
        while current is not None:
            x, y, theta = current.state
            path.append((x, y))
            path_with_orientation.append((x, y, theta))
            current = current.parent
        
        path.reverse()
        path_with_orientation.reverse()
        return path, path_with_orientation
