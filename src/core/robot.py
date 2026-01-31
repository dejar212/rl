"""
Kinematic model of a mobile robot with nonholonomic constraints.
Implements the unicycle model with physical constraints on actuators.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np
from scipy.integrate import odeint

from .utils import normalize_angle


@dataclass
class RobotState:
    """
    State vector of the robot: x = [x, y, θ]^T
    
    Attributes:
        x: X-coordinate in world frame [m]
        y: Y-coordinate in world frame [m]
        theta: Orientation angle [rad], measured from positive X-axis
    """
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    
    def to_array(self) -> np.ndarray:
        """Convert state to numpy array."""
        return np.array([self.x, self.y, self.theta])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> RobotState:
        """Create state from numpy array."""
        return cls(x=float(arr[0]), y=float(arr[1]), theta=float(arr[2]))
    
    @property
    def position(self) -> Tuple[float, float]:
        """Get position as tuple (x, y)."""
        return (self.x, self.y)
    
    def distance_to(self, other: RobotState | Tuple[float, float]) -> float:
        """Calculate Euclidean distance to another state or position."""
        if isinstance(other, RobotState):
            return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
        return np.sqrt((self.x - other[0])**2 + (self.y - other[1])**2)
    
    def copy(self) -> RobotState:
        """Create a copy of this state."""
        return RobotState(x=self.x, y=self.y, theta=self.theta)


@dataclass
class ControlInput:
    """
    Control input vector: u = [v, ω]^T
    
    Attributes:
        v: Linear velocity [m/s]
        omega: Angular velocity [rad/s]
    """
    v: float = 0.0
    omega: float = 0.0
    
    def to_array(self) -> np.ndarray:
        """Convert control to numpy array."""
        return np.array([self.v, self.omega])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> ControlInput:
        """Create control input from numpy array."""
        return cls(v=float(arr[0]), omega=float(arr[1]))
    
    def norm(self) -> float:
        """Calculate L2 norm of control input."""
        return np.sqrt(self.v**2 + self.omega**2)


@dataclass
class RobotParams:
    """
    Physical parameters and constraints of the robot.
    
    Attributes:
        radius: Robot radius for collision checking [m]
        v_min: Minimum linear velocity [m/s]
        v_max: Maximum linear velocity [m/s]
        omega_max: Maximum angular velocity [rad/s]
        a_max: Maximum linear acceleration [m/s²]
        alpha_max: Maximum angular acceleration [rad/s²]
        safety_margin: Additional safety distance [m]
    """
    radius: float = 0.3
    v_min: float = 0.0
    v_max: float = 1.5
    omega_max: float = np.pi / 2  # 90 deg/s
    a_max: float = 2.0
    alpha_max: float = np.pi  # 180 deg/s²
    safety_margin: float = 0.1
    
    @property
    def collision_radius(self) -> float:
        """Total radius for collision checking including safety margin."""
        return self.radius + self.safety_margin


class Robot:
    """
    Unicycle mobile robot model with nonholonomic constraints.
    
    Kinematic equations:
        ẋ = v·cos(θ)
        ẏ = v·sin(θ)
        θ̇ = ω
    
    Control constraints:
        v_min ≤ v ≤ v_max
        |ω| ≤ ω_max
    """
    
    def __init__(self, 
                 initial_state: Optional[RobotState] = None,
                 params: Optional[RobotParams] = None):
        """
        Initialize robot with given state and parameters.
        
        Args:
            initial_state: Initial state (defaults to origin)
            params: Robot parameters (defaults to standard unicycle)
        """
        self.state = initial_state if initial_state else RobotState()
        self.params = params if params else RobotParams()
        
        # History for trajectory tracking
        self.state_history: list[RobotState] = [self.state.copy()]
        self.control_history: list[ControlInput] = []
        self.time_history: list[float] = [0.0]
        
        # Current time
        self.current_time: float = 0.0
    
    def _dynamics(self, state: np.ndarray, t: float, control: np.ndarray) -> np.ndarray:
        """
        Compute state derivative (kinematic model).
        
        Args:
            state: Current state [x, y, θ]
            t: Time (unused in kinematic model)
            control: Control input [v, ω]
            
        Returns:
            State derivative [ẋ, ẏ, θ̇]
        """
        x, y, theta = state
        v, omega = control
        
        return np.array([
            v * np.cos(theta),  # ẋ = v·cos(θ)
            v * np.sin(theta),  # ẏ = v·sin(θ)
            omega               # θ̇ = ω
        ])
    
    def saturate_control(self, control: ControlInput) -> ControlInput:
        """
        Apply physical constraints to control input.
        
        Args:
            control: Desired control input
            
        Returns:
            Saturated control input within physical limits
        """
        v = np.clip(control.v, self.params.v_min, self.params.v_max)
        omega = np.clip(control.omega, -self.params.omega_max, self.params.omega_max)
        return ControlInput(v=v, omega=omega)
    
    def step(self, control: ControlInput, dt: float) -> RobotState:
        """
        Advance robot state by one time step using Euler integration.
        
        Args:
            control: Control input (will be saturated)
            dt: Time step [s]
            
        Returns:
            New robot state
        """
        # Apply control saturation
        saturated_control = self.saturate_control(control)
        
        # Euler integration
        state_arr = self.state.to_array()
        control_arr = saturated_control.to_array()
        derivative = self._dynamics(state_arr, self.current_time, control_arr)
        new_state_arr = state_arr + derivative * dt
        
        # Normalize angle
        new_state_arr[2] = normalize_angle(new_state_arr[2])
        
        # Update state
        self.state = RobotState.from_array(new_state_arr)
        self.current_time += dt
        
        # Record history
        self.state_history.append(self.state.copy())
        self.control_history.append(saturated_control)
        self.time_history.append(self.current_time)
        
        return self.state
    
    def step_rk4(self, control: ControlInput, dt: float) -> RobotState:
        """
        Advance robot state using 4th order Runge-Kutta integration.
        More accurate than Euler for larger time steps.
        
        Args:
            control: Control input (will be saturated)
            dt: Time step [s]
            
        Returns:
            New robot state
        """
        # Apply control saturation
        saturated_control = self.saturate_control(control)
        control_arr = saturated_control.to_array()
        
        # RK4 integration
        state = self.state.to_array()
        k1 = self._dynamics(state, self.current_time, control_arr)
        k2 = self._dynamics(state + 0.5 * dt * k1, self.current_time + 0.5 * dt, control_arr)
        k3 = self._dynamics(state + 0.5 * dt * k2, self.current_time + 0.5 * dt, control_arr)
        k4 = self._dynamics(state + dt * k3, self.current_time + dt, control_arr)
        
        new_state_arr = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        new_state_arr[2] = normalize_angle(new_state_arr[2])
        
        # Update state
        self.state = RobotState.from_array(new_state_arr)
        self.current_time += dt
        
        # Record history
        self.state_history.append(self.state.copy())
        self.control_history.append(saturated_control)
        self.time_history.append(self.current_time)
        
        return self.state
    
    def predict_trajectory(self, 
                          controls: list[ControlInput], 
                          dt: float,
                          from_state: Optional[RobotState] = None) -> list[RobotState]:
        """
        Predict future trajectory without modifying robot state.
        Useful for MPC prediction horizon.
        
        Args:
            controls: Sequence of control inputs
            dt: Time step between controls
            from_state: Starting state (defaults to current state)
            
        Returns:
            Predicted trajectory as list of states
        """
        state = (from_state if from_state else self.state).to_array()
        trajectory = [RobotState.from_array(state)]
        
        for control in controls:
            saturated = self.saturate_control(control)
            control_arr = saturated.to_array()
            
            # RK4 step
            k1 = self._dynamics(state, 0, control_arr)
            k2 = self._dynamics(state + 0.5 * dt * k1, 0, control_arr)
            k3 = self._dynamics(state + 0.5 * dt * k2, 0, control_arr)
            k4 = self._dynamics(state + dt * k3, 0, control_arr)
            
            state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            state[2] = normalize_angle(state[2])
            
            trajectory.append(RobotState.from_array(state))
        
        return trajectory
    
    def get_vertices(self) -> list[Tuple[float, float]]:
        """
        Get robot vertices for visualization (triangle shape).
        
        Returns:
            List of vertex coordinates in world frame
        """
        r = self.params.radius
        theta = self.state.theta
        x, y = self.state.x, self.state.y
        
        # Triangle pointing in direction of motion
        front = (x + r * np.cos(theta), y + r * np.sin(theta))
        left = (x + r * 0.5 * np.cos(theta + 2.5), y + r * 0.5 * np.sin(theta + 2.5))
        right = (x + r * 0.5 * np.cos(theta - 2.5), y + r * 0.5 * np.sin(theta - 2.5))
        
        return [front, left, right]
    
    def get_lidar_rays(self, 
                      num_rays: int = 16, 
                      max_range: float = 5.0,
                      fov: float = 2 * np.pi) -> list[Tuple[Tuple[float, float], float]]:
        """
        Generate LIDAR ray origins and angles for visualization.
        
        Args:
            num_rays: Number of rays
            max_range: Maximum sensor range [m]
            fov: Field of view [rad] (default: 360°)
            
        Returns:
            List of (endpoint, angle) tuples for each ray
        """
        rays = []
        angle_start = self.state.theta - fov / 2
        angle_step = fov / max(num_rays - 1, 1)
        
        for i in range(num_rays):
            angle = angle_start + i * angle_step
            endpoint = (
                self.state.x + max_range * np.cos(angle),
                self.state.y + max_range * np.sin(angle)
            )
            rays.append((endpoint, angle))
        
        return rays
    
    def reset(self, state: Optional[RobotState] = None):
        """
        Reset robot to initial state and clear history.
        
        Args:
            state: New initial state (defaults to origin)
        """
        self.state = state if state else RobotState()
        self.state_history = [self.state.copy()]
        self.control_history = []
        self.time_history = [0.0]
        self.current_time = 0.0
    
    def get_trajectory_length(self) -> float:
        """
        Calculate total traveled distance.
        
        Returns:
            Path length in meters
        """
        if len(self.state_history) < 2:
            return 0.0
        
        total = 0.0
        for i in range(1, len(self.state_history)):
            total += self.state_history[i-1].distance_to(self.state_history[i])
        return total
    
    def get_smoothness(self) -> float:
        """
        Calculate trajectory smoothness metric: ∫(ω̇)² dt
        Lower values indicate smoother motion.
        
        Returns:
            Smoothness metric (integrated squared angular acceleration)
        """
        if len(self.control_history) < 2:
            return 0.0
        
        smoothness = 0.0
        for i in range(1, len(self.control_history)):
            omega_dot = self.control_history[i].omega - self.control_history[i-1].omega
            dt = self.time_history[i+1] - self.time_history[i]
            if dt > 0:
                smoothness += (omega_dot / dt) ** 2 * dt
        
        return smoothness
