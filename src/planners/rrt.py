"""
RRT and RRT* (Rapidly-exploring Random Trees) path planning algorithms.

RRT: Probabilistic algorithm for sampling-based motion planning.
RRT*: Extension with rewiring for asymptotic optimality.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
import math
import random
import numpy as np

from .base import Planner, PlannerResult, PlannerTimer
from ..core.environment import Environment
from ..core.robot import RobotState, RobotParams
from ..core.utils import normalize_angle, euclidean_distance


@dataclass
class RRTNode:
    """
    Node in RRT tree.
    
    Attributes:
        x, y: Position
        theta: Orientation (optional, for kinematic RRT)
        parent: Parent node index
        cost: Cost from start (for RRT*)
        children: List of child node indices
    """
    x: float
    y: float
    theta: float = 0.0
    parent: int = -1  # -1 for root
    cost: float = 0.0
    children: list[int] = field(default_factory=list)
    
    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)
    
    @property
    def state(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)


class RRT(Planner):
    """
    Rapidly-exploring Random Tree (RRT) algorithm.
    
    Probabilistically complete path planner that works well
    in high-dimensional spaces and with complex constraints.
    """
    
    def __init__(self,
                 environment: Environment,
                 robot_params: Optional[RobotParams] = None,
                 step_size: float = 0.5,
                 goal_sample_rate: float = 0.1):
        """
        Initialize RRT planner.
        
        Args:
            environment: Environment with obstacles
            robot_params: Robot parameters
            step_size: Maximum extension step size [m]
            goal_sample_rate: Probability of sampling goal (0-1)
        """
        super().__init__(environment, robot_params)
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        
        # Tree storage
        self.nodes: list[RRTNode] = []
    
    def _sample_random(self, goal: Tuple[float, float]) -> Tuple[float, float]:
        """
        Sample random point in configuration space.
        Biased towards goal with probability goal_sample_rate.
        """
        if random.random() < self.goal_sample_rate:
            return goal
        
        x = random.uniform(0, self.environment.width)
        y = random.uniform(0, self.environment.height)
        return (x, y)
    
    def _nearest_node(self, point: Tuple[float, float]) -> int:
        """Find index of nearest node to point."""
        min_dist = float('inf')
        nearest_idx = 0
        
        for i, node in enumerate(self.nodes):
            dist = euclidean_distance(node.position, point)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
        
        return nearest_idx
    
    def _steer(self, 
              from_pos: Tuple[float, float],
              to_pos: Tuple[float, float]) -> Tuple[float, float]:
        """
        Steer from one position towards another, respecting step_size.
        
        Returns:
            New position (limited by step_size)
        """
        dist = euclidean_distance(from_pos, to_pos)
        
        if dist <= self.step_size:
            return to_pos
        
        # Limit to step_size
        ratio = self.step_size / dist
        new_x = from_pos[0] + ratio * (to_pos[0] - from_pos[0])
        new_y = from_pos[1] + ratio * (to_pos[1] - from_pos[1])
        return (new_x, new_y)
    
    def _is_collision_free(self,
                          from_pos: Tuple[float, float],
                          to_pos: Tuple[float, float]) -> bool:
        """Check if path between two points is collision-free."""
        robot_radius = self.robot_params.collision_radius
        return not self.environment.check_path_collision(from_pos, to_pos, robot_radius)
    
    def plan(self,
            start: Tuple[float, float] | RobotState,
            goal: Tuple[float, float] | RobotState,
            **kwargs) -> PlannerResult:
        """
        Plan path using RRT algorithm.
        
        Args:
            start: Start position
            goal: Goal position
            max_iterations: Maximum number of iterations
            goal_tolerance: Distance tolerance for goal [m]
            
        Returns:
            PlannerResult with path
        """
        result = PlannerResult()
        
        with PlannerTimer() as timer:
            start_pos = self._extract_position(start)
            goal_pos = self._extract_position(goal)
            
            max_iterations = kwargs.get('max_iterations', 5000)
            goal_tolerance = kwargs.get('goal_tolerance', 0.5)
            
            # Validate
            robot_radius = self.robot_params.collision_radius
            if self.environment.check_collision(*start_pos, robot_radius):
                return result
            if self.environment.check_collision(*goal_pos, robot_radius):
                return result
            
            # Initialize tree with start node
            self.nodes = [RRTNode(x=start_pos[0], y=start_pos[1])]
            
            # For visualization
            tree_edges: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            
            goal_node_idx = -1
            
            for iteration in range(max_iterations):
                # Sample random point
                random_point = self._sample_random(goal_pos)
                
                # Find nearest node
                nearest_idx = self._nearest_node(random_point)
                nearest_node = self.nodes[nearest_idx]
                
                # Steer towards random point
                new_pos = self._steer(nearest_node.position, random_point)
                
                # Check collision
                if not self._is_collision_free(nearest_node.position, new_pos):
                    continue
                
                # Add new node
                new_node = RRTNode(
                    x=new_pos[0], y=new_pos[1],
                    parent=nearest_idx
                )
                new_idx = len(self.nodes)
                self.nodes.append(new_node)
                self.nodes[nearest_idx].children.append(new_idx)
                
                tree_edges.append((nearest_node.position, new_pos))
                
                # Visualization
                if iteration % 100 == 0:
                    self._notify_visualization({
                        'type': 'rrt_progress',
                        'tree_edges': tree_edges,
                        'nodes': [(n.x, n.y) for n in self.nodes],
                        'current': new_pos
                    })
                
                # Check if goal reached
                if euclidean_distance(new_pos, goal_pos) < goal_tolerance:
                    # Try to connect directly to goal
                    if self._is_collision_free(new_pos, goal_pos):
                        goal_node = RRTNode(x=goal_pos[0], y=goal_pos[1], parent=new_idx)
                        goal_node_idx = len(self.nodes)
                        self.nodes.append(goal_node)
                        tree_edges.append((new_pos, goal_pos))
                        
                        result.success = True
                        result.iterations = iteration + 1
                        break
            
            # Reconstruct path if found
            if result.success and goal_node_idx >= 0:
                result.path = self._reconstruct_path(goal_node_idx)
                result.nodes_explored = len(self.nodes)
            
            # Store debug data
            result.debug_data['tree_edges'] = tree_edges
            result.debug_data['nodes'] = [(n.x, n.y) for n in self.nodes]
        
        result.planning_time = timer.elapsed
        if result.success:
            result.compute_path_length()
        
        return result
    
    def _reconstruct_path(self, goal_idx: int) -> list[Tuple[float, float]]:
        """Reconstruct path from goal to start."""
        path = []
        current_idx = goal_idx
        
        while current_idx >= 0:
            node = self.nodes[current_idx]
            path.append(node.position)
            current_idx = node.parent
        
        path.reverse()
        return path


class RRTStar(RRT):
    """
    RRT* (RRT-Star) algorithm with rewiring for asymptotic optimality.
    
    Extends RRT with:
    1. Near-neighbor search within radius
    2. Optimal parent selection (choose parent with lowest cost)
    3. Rewiring (update tree to improve paths)
    
    Reference: "Sampling-based Algorithms for Optimal Motion Planning"
               (Karaman & Frazzoli, 2011)
    """
    
    def __init__(self,
                 environment: Environment,
                 robot_params: Optional[RobotParams] = None,
                 step_size: float = 0.5,
                 goal_sample_rate: float = 0.1,
                 search_radius: Optional[float] = None):
        """
        Initialize RRT* planner.
        
        Args:
            environment: Environment with obstacles
            robot_params: Robot parameters
            step_size: Maximum extension step size [m]
            goal_sample_rate: Probability of sampling goal
            search_radius: Radius for near-neighbor search (auto-computed if None)
        """
        super().__init__(environment, robot_params, step_size, goal_sample_rate)
        self.search_radius = search_radius
    
    def _get_search_radius(self, num_nodes: int) -> float:
        """
        Compute adaptive search radius based on number of nodes.
        Uses formula from RRT* paper: r = γ * (log(n) / n)^(1/d)
        """
        if self.search_radius is not None:
            return self.search_radius
        
        # Dimension
        d = 2  # 2D planning
        
        # Volume of free space (approximate)
        area = self.environment.width * self.environment.height
        
        # Constant γ (tuned empirically)
        gamma = 2.0 * math.sqrt(area / math.pi)
        
        if num_nodes < 2:
            return self.step_size * 3
        
        radius = gamma * (math.log(num_nodes) / num_nodes) ** (1.0 / d)
        return min(max(radius, self.step_size), self.step_size * 5)
    
    def _near_nodes(self, point: Tuple[float, float], radius: float) -> list[int]:
        """Find all nodes within radius of point."""
        near = []
        for i, node in enumerate(self.nodes):
            if euclidean_distance(node.position, point) <= radius:
                near.append(i)
        return near
    
    def _cost_to_node(self, node_idx: int) -> float:
        """Get cost from start to node."""
        return self.nodes[node_idx].cost
    
    def _path_cost(self, from_idx: int, to_pos: Tuple[float, float]) -> float:
        """Compute cost of path from node to position."""
        from_node = self.nodes[from_idx]
        return from_node.cost + euclidean_distance(from_node.position, to_pos)
    
    def _choose_parent(self,
                      new_pos: Tuple[float, float],
                      near_indices: list[int],
                      nearest_idx: int) -> Tuple[int, float]:
        """
        Choose best parent from near nodes.
        
        Returns:
            (best_parent_idx, cost_to_new)
        """
        best_parent = nearest_idx
        best_cost = self._path_cost(nearest_idx, new_pos)
        
        for idx in near_indices:
            if idx == nearest_idx:
                continue
            
            # Check if path is collision-free
            if not self._is_collision_free(self.nodes[idx].position, new_pos):
                continue
            
            cost = self._path_cost(idx, new_pos)
            if cost < best_cost:
                best_cost = cost
                best_parent = idx
        
        return best_parent, best_cost
    
    def _rewire(self,
               new_idx: int,
               near_indices: list[int]):
        """
        Rewire tree: check if paths through new node are better.
        
        This is the key step that makes RRT* asymptotically optimal.
        """
        new_node = self.nodes[new_idx]
        
        for idx in near_indices:
            if idx == new_node.parent:
                continue
            
            node = self.nodes[idx]
            
            # Cost through new node
            new_cost = new_node.cost + euclidean_distance(new_node.position, node.position)
            
            # If better and collision-free
            if new_cost < node.cost:
                if self._is_collision_free(new_node.position, node.position):
                    # Remove from old parent's children
                    old_parent = node.parent
                    if old_parent >= 0:
                        self.nodes[old_parent].children = [
                            c for c in self.nodes[old_parent].children if c != idx
                        ]
                    
                    # Update parent
                    node.parent = new_idx
                    node.cost = new_cost
                    new_node.children.append(idx)
                    
                    # Propagate cost update to children
                    self._propagate_cost_update(idx)
    
    def _propagate_cost_update(self, node_idx: int):
        """Recursively update costs for subtree."""
        node = self.nodes[node_idx]
        parent = self.nodes[node.parent] if node.parent >= 0 else None
        
        if parent:
            new_cost = parent.cost + euclidean_distance(parent.position, node.position)
            if abs(new_cost - node.cost) > 1e-6:
                node.cost = new_cost
                for child_idx in node.children:
                    self._propagate_cost_update(child_idx)
    
    def plan(self,
            start: Tuple[float, float] | RobotState,
            goal: Tuple[float, float] | RobotState,
            **kwargs) -> PlannerResult:
        """
        Plan path using RRT* algorithm.
        
        Args:
            start: Start position
            goal: Goal position
            max_iterations: Maximum iterations
            goal_tolerance: Distance tolerance for goal
            
        Returns:
            PlannerResult with optimized path
        """
        result = PlannerResult()
        
        with PlannerTimer() as timer:
            start_pos = self._extract_position(start)
            goal_pos = self._extract_position(goal)
            
            max_iterations = kwargs.get('max_iterations', 5000)
            goal_tolerance = kwargs.get('goal_tolerance', 0.5)
            
            # Validate
            robot_radius = self.robot_params.collision_radius
            if self.environment.check_collision(*start_pos, robot_radius):
                return result
            if self.environment.check_collision(*goal_pos, robot_radius):
                return result
            
            # Initialize tree
            self.nodes = [RRTNode(x=start_pos[0], y=start_pos[1], cost=0.0)]
            
            # For visualization
            tree_edges: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            rewire_edges: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            
            goal_node_idx = -1
            best_goal_cost = float('inf')
            
            for iteration in range(max_iterations):
                # Sample random point
                random_point = self._sample_random(goal_pos)
                
                # Find nearest node
                nearest_idx = self._nearest_node(random_point)
                nearest_node = self.nodes[nearest_idx]
                
                # Steer towards random point
                new_pos = self._steer(nearest_node.position, random_point)
                
                # Check collision from nearest
                if not self._is_collision_free(nearest_node.position, new_pos):
                    continue
                
                # Find near nodes
                radius = self._get_search_radius(len(self.nodes))
                near_indices = self._near_nodes(new_pos, radius)
                
                # Choose best parent
                best_parent, best_cost = self._choose_parent(new_pos, near_indices, nearest_idx)
                
                # Add new node
                new_node = RRTNode(
                    x=new_pos[0], y=new_pos[1],
                    parent=best_parent,
                    cost=best_cost
                )
                new_idx = len(self.nodes)
                self.nodes.append(new_node)
                self.nodes[best_parent].children.append(new_idx)
                
                tree_edges.append((self.nodes[best_parent].position, new_pos))
                
                # Rewire tree
                old_edges_count = len(tree_edges)
                self._rewire(new_idx, near_indices)
                
                # Track rewired edges for visualization
                if len(tree_edges) > old_edges_count:
                    rewire_edges.extend(tree_edges[old_edges_count:])
                
                # Visualization
                if iteration % 100 == 0:
                    self._notify_visualization({
                        'type': 'rrt_star_progress',
                        'tree_edges': tree_edges,
                        'rewire_edges': rewire_edges[-50:],
                        'nodes': [(n.x, n.y, n.cost) for n in self.nodes],
                        'current': new_pos,
                        'radius': radius
                    })
                
                # Check if goal reached (continuously improve)
                dist_to_goal = euclidean_distance(new_pos, goal_pos)
                if dist_to_goal < goal_tolerance:
                    # Try direct connection to goal
                    if self._is_collision_free(new_pos, goal_pos):
                        goal_cost = best_cost + dist_to_goal
                        
                        if goal_cost < best_goal_cost:
                            # Found better path to goal
                            if goal_node_idx >= 0:
                                # Update existing goal node
                                self.nodes[goal_node_idx].parent = new_idx
                                self.nodes[goal_node_idx].cost = goal_cost
                            else:
                                # Add goal node
                                goal_node = RRTNode(
                                    x=goal_pos[0], y=goal_pos[1],
                                    parent=new_idx,
                                    cost=goal_cost
                                )
                                goal_node_idx = len(self.nodes)
                                self.nodes.append(goal_node)
                            
                            best_goal_cost = goal_cost
                            result.success = True
            
            # Reconstruct best path
            if result.success and goal_node_idx >= 0:
                result.path = self._reconstruct_path(goal_node_idx)
                result.nodes_explored = len(self.nodes)
                result.iterations = max_iterations
            
            # Store debug data
            result.debug_data['tree_edges'] = tree_edges
            result.debug_data['rewire_edges'] = rewire_edges
            result.debug_data['nodes'] = [(n.x, n.y, n.cost) for n in self.nodes]
            result.debug_data['final_cost'] = best_goal_cost if result.success else float('inf')
        
        result.planning_time = timer.elapsed
        if result.success:
            result.compute_path_length()
        
        return result
