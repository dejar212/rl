"""
Artificial Potential Fields (APF) for reactive obstacle avoidance.

The robot is attracted to the goal and repelled by obstacles.
Total force determines the control action.

Reference: "Real-time obstacle avoidance for manipulators and mobile robots"
           (Khatib, 1986)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
import time

from .base import Controller, ControllerDebugInfo
from ..core.robot import Robot, RobotState, ControlInput
from ..core.environment import Environment
from ..core.utils import normalize_angle, euclidean_distance


@dataclass
class APFParams:
    """
    APF controller parameters.
    
    Potential functions:
        U_att(x) = 0.5 * k_att * ||x - x_goal||^2  (attractive)
        U_rep(x) = 0.5 * k_rep * (1/d - 1/d0)^2   (repulsive, if d < d0)
    
    Attributes:
        k_attractive: Attractive potential gain
        k_repulsive: Repulsive potential gain
        influence_radius: Distance at which repulsive force starts (d0)
        goal_tolerance: Distance to consider goal reached
        max_attractive_force: Maximum attractive force magnitude
        max_repulsive_force: Maximum repulsive force magnitude
    """
    k_attractive: float = 1.0
    k_repulsive: float = 100.0
    influence_radius: float = 2.0  # d0
    goal_tolerance: float = 0.3
    max_attractive_force: float = 5.0
    max_repulsive_force: float = 10.0
    
    # Velocity control gains
    linear_gain: float = 1.0
    angular_gain: float = 3.0


class APF(Controller):
    """
    Artificial Potential Fields controller for reactive navigation.
    
    Combines:
    - Attractive potential towards goal
    - Repulsive potential from obstacles
    
    Good for local obstacle avoidance and reactive behavior.
    Can get stuck in local minima (requires global planner for complex environments).
    """
    
    def __init__(self,
                 robot: Robot,
                 environment: Environment,
                 params: Optional[APFParams] = None):
        """
        Initialize APF controller.
        
        Args:
            robot: Robot to control
            environment: Environment with obstacles
            params: APF parameters
        """
        super().__init__(robot, environment)
        self.params = params or APFParams()
        
        # Store potential field for visualization
        self.potential_field: Optional[np.ndarray] = None
        self.gradient_field: Optional[Tuple[np.ndarray, np.ndarray]] = None
        
        # Current forces for debugging
        self.attractive_force: Tuple[float, float] = (0.0, 0.0)
        self.repulsive_force: Tuple[float, float] = (0.0, 0.0)
        self.total_force: Tuple[float, float] = (0.0, 0.0)
    
    def _compute_attractive_force(self,
                                  position: Tuple[float, float],
                                  goal: Tuple[float, float]) -> Tuple[float, float]:
        """
        Compute attractive force towards goal.
        
        F_att = -∇U_att = -k_att * (x - x_goal)
        
        Uses conic potential near goal for better convergence.
        """
        dx = goal[0] - position[0]
        dy = goal[1] - position[1]
        dist = np.sqrt(dx**2 + dy**2)
        
        if dist < 1e-6:
            return (0.0, 0.0)
        
        # Conic potential (linear force) for smoother approach
        if dist > self.params.goal_tolerance:
            # Normalized direction * gain
            scale = min(self.params.k_attractive * dist, self.params.max_attractive_force)
            fx = scale * dx / dist
            fy = scale * dy / dist
        else:
            # Quadratic potential (stronger near goal)
            fx = self.params.k_attractive * dx
            fy = self.params.k_attractive * dy
        
        # Clamp magnitude
        mag = np.sqrt(fx**2 + fy**2)
        if mag > self.params.max_attractive_force:
            fx = fx * self.params.max_attractive_force / mag
            fy = fy * self.params.max_attractive_force / mag
        
        return (fx, fy)
    
    def _compute_repulsive_force(self,
                                 position: Tuple[float, float]) -> Tuple[float, float]:
        """
        Compute repulsive force from obstacles.
        
        F_rep = k_rep * (1/d - 1/d0) * (1/d^2) * ∇d  (if d < d0)
               = 0                                    (if d >= d0)
        
        where d is distance to nearest obstacle point.
        """
        total_fx, total_fy = 0.0, 0.0
        
        # Sample nearby points for gradient estimation
        eps = 0.05
        
        for obstacle in self.environment.get_all_obstacles():
            dist = obstacle.distance_to_point(position)
            
            if dist <= 0:
                # Inside obstacle - strong repulsion outward
                # Estimate gradient numerically
                d_xp = obstacle.distance_to_point((position[0] + eps, position[1]))
                d_xm = obstacle.distance_to_point((position[0] - eps, position[1]))
                d_yp = obstacle.distance_to_point((position[0], position[1] + eps))
                d_ym = obstacle.distance_to_point((position[0], position[1] - eps))
                
                grad_x = (d_xp - d_xm) / (2 * eps)
                grad_y = (d_yp - d_ym) / (2 * eps)
                
                # Normalize and scale
                grad_mag = np.sqrt(grad_x**2 + grad_y**2)
                if grad_mag > 1e-6:
                    total_fx += self.params.max_repulsive_force * grad_x / grad_mag
                    total_fy += self.params.max_repulsive_force * grad_y / grad_mag
                continue
            
            if dist >= self.params.influence_radius:
                continue
            
            # Compute gradient of distance
            d_xp = obstacle.distance_to_point((position[0] + eps, position[1]))
            d_xm = obstacle.distance_to_point((position[0] - eps, position[1]))
            d_yp = obstacle.distance_to_point((position[0], position[1] + eps))
            d_ym = obstacle.distance_to_point((position[0], position[1] - eps))
            
            grad_x = (d_xp - d_xm) / (2 * eps)
            grad_y = (d_yp - d_ym) / (2 * eps)
            
            # Repulsive force magnitude
            d0 = self.params.influence_radius
            force_mag = self.params.k_repulsive * (1.0/dist - 1.0/d0) / (dist**2)
            
            # Direction: gradient of distance (points away from obstacle)
            total_fx += force_mag * grad_x
            total_fy += force_mag * grad_y
        
        # Also consider boundaries
        boundary_margin = self.params.influence_radius / 2
        
        if position[0] < boundary_margin:
            total_fx += self.params.k_repulsive / max(position[0], 0.1)**2
        if position[0] > self.environment.width - boundary_margin:
            total_fx -= self.params.k_repulsive / max(self.environment.width - position[0], 0.1)**2
        if position[1] < boundary_margin:
            total_fy += self.params.k_repulsive / max(position[1], 0.1)**2
        if position[1] > self.environment.height - boundary_margin:
            total_fy -= self.params.k_repulsive / max(self.environment.height - position[1], 0.1)**2
        
        # Clamp magnitude
        mag = np.sqrt(total_fx**2 + total_fy**2)
        if mag > self.params.max_repulsive_force:
            total_fx = total_fx * self.params.max_repulsive_force / mag
            total_fy = total_fy * self.params.max_repulsive_force / mag
        
        return (total_fx, total_fy)
    
    def _force_to_control(self,
                         force: Tuple[float, float],
                         current_theta: float) -> ControlInput:
        """
        Convert force vector to (v, omega) control.
        
        v = force projected onto heading direction
        omega = proportional to angle between force and heading
        """
        fx, fy = force
        force_mag = np.sqrt(fx**2 + fy**2)
        
        if force_mag < 1e-6:
            return ControlInput(v=0.0, omega=0.0)
        
        # Desired heading
        desired_theta = np.arctan2(fy, fx)
        
        # Angle error
        angle_error = normalize_angle(desired_theta - current_theta)
        
        # Angular velocity
        omega = self.params.angular_gain * angle_error
        omega = np.clip(omega, -self.robot.params.omega_max, self.robot.params.omega_max)
        
        # Linear velocity (reduce when turning)
        turn_factor = max(0.2, np.cos(angle_error))
        v = self.params.linear_gain * force_mag * turn_factor
        v = np.clip(v, self.robot.params.v_min, self.robot.params.v_max)
        
        # Don't go backwards
        if abs(angle_error) > np.pi / 2:
            v *= 0.1
        
        return ControlInput(v=v, omega=omega)
    
    def compute_control(self,
                       current_state: RobotState,
                       dt: float) -> ControlInput:
        """
        Compute control using Artificial Potential Fields.
        
        Args:
            current_state: Current robot state
            dt: Time step
            
        Returns:
            Control input based on potential field gradient
        """
        start_time = time.perf_counter()
        
        # Get current goal
        goal = self.get_current_target()
        if goal is None:
            if self.reference_path:
                goal = self.reference_path[-1]
            else:
                return ControlInput(v=0.0, omega=0.0)
        
        position = (current_state.x, current_state.y)
        
        # Compute forces
        self.attractive_force = self._compute_attractive_force(position, goal)
        self.repulsive_force = self._compute_repulsive_force(position)
        
        # Total force
        self.total_force = (
            self.attractive_force[0] + self.repulsive_force[0],
            self.attractive_force[1] + self.repulsive_force[1]
        )
        
        # Convert to control
        control = self._force_to_control(self.total_force, current_state.theta)
        
        # Update waypoint
        self.update_waypoint(lookahead=0.8)
        
        # Update debug info
        self.debug_info = ControllerDebugInfo(
            computation_time=time.perf_counter() - start_time,
            extra={
                'attractive_force': self.attractive_force,
                'repulsive_force': self.repulsive_force,
                'total_force': self.total_force
            }
        )
        
        return control
    
    def compute_potential_field(self,
                               goal: Tuple[float, float],
                               resolution: float = 0.2) -> np.ndarray:
        """
        Compute potential field over entire environment for visualization.
        
        Args:
            goal: Goal position
            resolution: Grid resolution for visualization
            
        Returns:
            2D array of potential values
        """
        nx = int(self.environment.width / resolution)
        ny = int(self.environment.height / resolution)
        
        potential = np.zeros((ny, nx))
        
        for iy in range(ny):
            for ix in range(nx):
                x = (ix + 0.5) * resolution
                y = (iy + 0.5) * resolution
                
                # Attractive potential
                dx = goal[0] - x
                dy = goal[1] - y
                dist_to_goal = np.sqrt(dx**2 + dy**2)
                U_att = 0.5 * self.params.k_attractive * dist_to_goal**2
                
                # Repulsive potential
                U_rep = 0.0
                dist_to_obs = self.environment.get_distance_to_obstacles(x, y)
                
                if dist_to_obs <= 0:
                    U_rep = 1e6  # Very high inside obstacles
                elif dist_to_obs < self.params.influence_radius:
                    d0 = self.params.influence_radius
                    U_rep = 0.5 * self.params.k_repulsive * (1.0/dist_to_obs - 1.0/d0)**2
                
                potential[iy, ix] = U_att + U_rep
        
        # Clip very high values for visualization
        potential = np.clip(potential, 0, np.percentile(potential, 99))
        
        self.potential_field = potential
        return potential
    
    def compute_gradient_field(self,
                              goal: Tuple[float, float],
                              resolution: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute gradient (force) field for visualization.
        
        Returns:
            (fx_grid, fy_grid): x and y components of force vectors
        """
        nx = int(self.environment.width / resolution)
        ny = int(self.environment.height / resolution)
        
        fx = np.zeros((ny, nx))
        fy = np.zeros((ny, nx))
        
        for iy in range(ny):
            for ix in range(nx):
                x = (ix + 0.5) * resolution
                y = (iy + 0.5) * resolution
                
                f_att = self._compute_attractive_force((x, y), goal)
                f_rep = self._compute_repulsive_force((x, y))
                
                fx[iy, ix] = f_att[0] + f_rep[0]
                fy[iy, ix] = f_att[1] + f_rep[1]
        
        self.gradient_field = (fx, fy)
        return fx, fy
