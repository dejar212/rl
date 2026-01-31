"""
Pure Pursuit controller for path tracking.

A geometric path tracking controller that computes steering
to follow a path by pursuing a lookahead point.

Simple but effective for smooth path following.
"""

from __future__ import annotations
from typing import Tuple, Optional
import numpy as np
import time

from .base import Controller, ControllerDebugInfo
from ..core.robot import Robot, RobotState, ControlInput
from ..core.environment import Environment
from ..core.utils import normalize_angle, euclidean_distance


class PurePursuit(Controller):
    """
    Pure Pursuit path tracking controller.
    
    Algorithm:
    1. Find lookahead point on path at distance L ahead
    2. Compute circular arc to reach lookahead point
    3. Set angular velocity based on arc curvature
    
    Parameters:
        lookahead_distance: Distance to target point on path
        base_velocity: Desired forward velocity
    """
    
    def __init__(self,
                 robot: Robot,
                 environment: Environment,
                 lookahead_distance: float = 1.0,
                 base_velocity: float = 0.8):
        """
        Initialize Pure Pursuit controller.
        
        Args:
            robot: Robot to control
            environment: Environment
            lookahead_distance: Lookahead distance [m]
            base_velocity: Base forward velocity [m/s]
        """
        super().__init__(robot, environment)
        self.lookahead_distance = lookahead_distance
        self.base_velocity = base_velocity
        
        # Current lookahead point for visualization
        self.lookahead_point: Optional[Tuple[float, float]] = None
    
    def _find_lookahead_point(self,
                             position: Tuple[float, float],
                             path: list[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """
        Find lookahead point on path.
        
        Finds the point on the path that is closest to lookahead_distance
        ahead of the robot.
        """
        if not path:
            return None
        
        # Find closest point on path
        min_dist = float('inf')
        closest_idx = 0
        
        for i, wp in enumerate(path):
            dist = euclidean_distance(position, wp)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        
        # Look ahead from closest point
        accumulated_dist = 0.0
        
        for i in range(closest_idx, len(path) - 1):
            segment_start = path[i]
            segment_end = path[i + 1]
            segment_length = euclidean_distance(segment_start, segment_end)
            
            if accumulated_dist + segment_length >= self.lookahead_distance:
                # Interpolate within segment
                remaining = self.lookahead_distance - accumulated_dist
                t = remaining / segment_length if segment_length > 0 else 0
                
                lx = segment_start[0] + t * (segment_end[0] - segment_start[0])
                ly = segment_start[1] + t * (segment_end[1] - segment_start[1])
                return (lx, ly)
            
            accumulated_dist += segment_length
        
        # If path is shorter than lookahead, return last point
        return path[-1]
    
    def compute_control(self,
                       current_state: RobotState,
                       dt: float) -> ControlInput:
        """
        Compute Pure Pursuit control.
        
        Uses geometric relationship between robot and lookahead point
        to determine curvature of arc to follow.
        
        curvature = 2 * sin(alpha) / L
        where alpha is angle to lookahead point and L is lookahead distance.
        """
        start_time = time.perf_counter()
        
        if not self.reference_path:
            return ControlInput(v=0.0, omega=0.0)
        
        position = (current_state.x, current_state.y)
        
        # Find lookahead point
        self.lookahead_point = self._find_lookahead_point(position, self.reference_path)
        
        if self.lookahead_point is None:
            return ControlInput(v=0.0, omega=0.0)
        
        # Vector to lookahead point
        dx = self.lookahead_point[0] - current_state.x
        dy = self.lookahead_point[1] - current_state.y
        
        # Distance to lookahead point
        L = np.sqrt(dx**2 + dy**2)
        
        if L < 1e-6:
            return ControlInput(v=0.0, omega=0.0)
        
        # Angle to lookahead point (in robot frame)
        angle_to_lookahead = np.arctan2(dy, dx)
        alpha = normalize_angle(angle_to_lookahead - current_state.theta)
        
        # Curvature
        curvature = 2.0 * np.sin(alpha) / L
        
        # Velocity (reduce near goal)
        goal = self.reference_path[-1]
        dist_to_goal = euclidean_distance(position, goal)
        
        if dist_to_goal < self.lookahead_distance:
            v = self.base_velocity * (dist_to_goal / self.lookahead_distance)
            v = max(v, 0.1)  # Minimum velocity
        else:
            v = self.base_velocity
        
        # Reduce speed when turning sharply
        v *= max(0.3, np.cos(alpha))
        
        # Angular velocity from curvature
        omega = v * curvature
        
        # Apply constraints
        v = np.clip(v, self.robot.params.v_min, self.robot.params.v_max)
        omega = np.clip(omega, -self.robot.params.omega_max, self.robot.params.omega_max)
        
        # Check if goal reached
        if dist_to_goal < 0.2:
            v = 0.0
            omega = 0.0
        
        # Update waypoint index
        self.update_waypoint()
        
        # Debug info
        self.debug_info = ControllerDebugInfo(
            computation_time=time.perf_counter() - start_time,
            extra={
                'lookahead_point': self.lookahead_point,
                'curvature': curvature,
                'alpha': alpha
            }
        )
        
        return ControlInput(v=v, omega=omega)
