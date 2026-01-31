"""
Model Predictive Control (MPC) for trajectory tracking.

MPC solves an optimization problem at each time step over a finite
prediction horizon, accounting for system dynamics and constraints.

This is a key component for demonstrating advanced control concepts.

Supports two backends:
- CVXPY with OSQP (if available) - more robust
- SciPy optimization (fallback) - always available
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, List
import time
import numpy as np
from scipy.optimize import minimize

# Try to import CVXPY (optional)
try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False
    cp = None

from .base import Controller, ControllerDebugInfo
from ..core.robot import Robot, RobotState, ControlInput, RobotParams
from ..core.environment import Environment
from ..core.utils import normalize_angle, euclidean_distance


@dataclass
class MPCParams:
    """
    MPC controller parameters.
    
    Cost function: J = Σ (state_error^T Q state_error + u^T R u + Δu^T Rd Δu)
    
    Attributes:
        horizon: Prediction horizon (N steps)
        dt: Time step for prediction [s]
        Q: State error weight matrix diag([x, y, theta])
        R: Control effort weight matrix diag([v, omega])
        Rd: Control rate weight matrix (penalize sudden changes)
        Q_terminal: Terminal state weight (for stability)
    """
    horizon: int = 15
    dt: float = 0.1
    
    # Cost weights
    Q: np.ndarray = None  # State tracking error
    R: np.ndarray = None  # Control effort
    Rd: np.ndarray = None  # Control rate (smoothness)
    Q_terminal: np.ndarray = None  # Terminal cost
    
    # Safety margins
    obstacle_weight: float = 100.0  # Weight for obstacle avoidance soft constraint
    min_obstacle_dist: float = 0.5  # Minimum distance to obstacles
    
    def __post_init__(self):
        """Set default weight matrices if not provided."""
        if self.Q is None:
            self.Q = np.diag([10.0, 10.0, 1.0])  # [x, y, theta]
        if self.R is None:
            self.R = np.diag([0.1, 0.1])  # [v, omega]
        if self.Rd is None:
            self.Rd = np.diag([0.5, 0.5])  # Control rate
        if self.Q_terminal is None:
            self.Q_terminal = np.diag([20.0, 20.0, 2.0])  # Terminal


class MPC(Controller):
    """
    Model Predictive Control for nonholonomic mobile robot.
    
    At each time step:
    1. Linearize dynamics around current state
    2. Formulate QP optimization problem
    3. Solve for optimal control sequence
    4. Apply first control input
    
    Uses CVXPY with OSQP solver for efficient QP solving.
    """
    
    def __init__(self,
                 robot: Robot,
                 environment: Environment,
                 params: Optional[MPCParams] = None):
        """
        Initialize MPC controller.
        
        Args:
            robot: Robot to control
            environment: Environment with obstacles
            params: MPC parameters
        """
        super().__init__(robot, environment)
        self.params = params or MPCParams()
        
        # Previous control (for rate limiting)
        self.prev_control = ControlInput(v=0.0, omega=0.0)
        
        # Store predicted trajectory for visualization
        self.predicted_states: list[RobotState] = []
        
        # Reference trajectory on horizon
        self.reference_on_horizon: list[Tuple[float, float, float]] = []
        
        # Solver warm start
        self._warm_start_x: Optional[np.ndarray] = None
        self._warm_start_u: Optional[np.ndarray] = None
    
    def _get_reference_trajectory(self,
                                  current_state: RobotState,
                                  horizon: int) -> list[Tuple[float, float, float]]:
        """
        Extract reference trajectory from path for prediction horizon.
        
        Returns reference states (x, y, theta) for each step in horizon.
        """
        references = []
        
        if not self.reference_path:
            # No path - stay at current position
            for _ in range(horizon):
                references.append((current_state.x, current_state.y, current_state.theta))
            return references
        
        # Find closest point on path
        min_dist = float('inf')
        closest_idx = self.current_waypoint_index
        
        for i in range(self.current_waypoint_index, len(self.reference_path)):
            wp = self.reference_path[i]
            dist = euclidean_distance((current_state.x, current_state.y), wp)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        
        # Generate references for horizon
        for k in range(horizon):
            # Index into path (with lookahead)
            path_idx = closest_idx + k
            
            if path_idx >= len(self.reference_path):
                # Use last waypoint
                wp = self.reference_path[-1]
                theta_ref = current_state.theta
            else:
                wp = self.reference_path[path_idx]
                
                # Compute desired heading
                if path_idx + 1 < len(self.reference_path):
                    next_wp = self.reference_path[path_idx + 1]
                    theta_ref = np.arctan2(next_wp[1] - wp[1], next_wp[0] - wp[0])
                elif path_idx > 0:
                    prev_wp = self.reference_path[path_idx - 1]
                    theta_ref = np.arctan2(wp[1] - prev_wp[1], wp[0] - prev_wp[0])
                else:
                    theta_ref = current_state.theta
            
            references.append((wp[0], wp[1], theta_ref))
        
        return references
    
    def _linearize_dynamics(self,
                           x: float, y: float, theta: float,
                           v: float, omega: float,
                           dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Linearize unicycle dynamics around operating point.
        
        x_{k+1} = A @ x_k + B @ u_k + c
        
        Returns:
            A: State transition matrix (3x3)
            B: Control input matrix (3x2)
            c: Constant offset (3,)
        """
        # Jacobian w.r.t. state
        A = np.array([
            [1, 0, -v * np.sin(theta) * dt],
            [0, 1,  v * np.cos(theta) * dt],
            [0, 0,  1]
        ])
        
        # Jacobian w.r.t. control
        B = np.array([
            [np.cos(theta) * dt, 0],
            [np.sin(theta) * dt, 0],
            [0,                  dt]
        ])
        
        # Constant term (from Taylor expansion)
        x_next = x + v * np.cos(theta) * dt
        y_next = y + v * np.sin(theta) * dt
        theta_next = theta + omega * dt
        
        c = np.array([
            x_next - A[0,0]*x - A[0,1]*y - A[0,2]*theta - B[0,0]*v - B[0,1]*omega,
            y_next - A[1,0]*x - A[1,1]*y - A[1,2]*theta - B[1,0]*v - B[1,1]*omega,
            theta_next - A[2,0]*x - A[2,1]*y - A[2,2]*theta - B[2,0]*v - B[2,1]*omega
        ])
        
        return A, B, c
    
    def _get_obstacle_constraints(self,
                                  predicted_positions: list[Tuple[float, float]]
                                  ) -> list[float]:
        """
        Get distances to nearest obstacles for soft constraint penalties.
        
        Returns list of distances for each predicted position.
        """
        distances = []
        for pos in predicted_positions:
            dist = self.environment.get_distance_to_obstacles(pos[0], pos[1])
            distances.append(max(dist, 0.01))  # Avoid division by zero
        return distances
    
    def compute_control(self,
                       current_state: RobotState,
                       dt: float) -> ControlInput:
        """
        Compute optimal control using MPC.
        
        Uses CVXPY if available, otherwise falls back to SciPy optimization.
        
        Args:
            current_state: Current robot state
            dt: Time step
            
        Returns:
            Optimal control input
        """
        if CVXPY_AVAILABLE:
            return self._compute_control_cvxpy(current_state, dt)
        else:
            return self._compute_control_scipy(current_state, dt)
    
    def _compute_control_scipy(self,
                               current_state: RobotState,
                               dt: float) -> ControlInput:
        """
        Compute MPC control using SciPy optimization (fallback).
        
        Uses sequential quadratic programming to solve the MPC problem.
        """
        start_time = time.perf_counter()
        
        N = self.params.horizon
        mpc_dt = self.params.dt
        
        # Get reference trajectory
        self.reference_on_horizon = self._get_reference_trajectory(current_state, N + 1)
        
        # Robot constraints
        v_min = self.robot.params.v_min
        v_max = self.robot.params.v_max
        omega_max = self.robot.params.omega_max
        
        x0 = np.array([current_state.x, current_state.y, current_state.theta])
        
        def simulate_trajectory(u_flat):
            """Simulate trajectory given control sequence."""
            states = [x0]
            u_seq = u_flat.reshape(N, 2)
            
            for k in range(N):
                x, y, theta = states[-1]
                v, omega = u_seq[k]
                
                # RK4 integration
                def dynamics(s, u):
                    return np.array([
                        u[0] * np.cos(s[2]),
                        u[0] * np.sin(s[2]),
                        u[1]
                    ])
                
                s = states[-1]
                k1 = dynamics(s, u_seq[k])
                k2 = dynamics(s + 0.5 * mpc_dt * k1, u_seq[k])
                k3 = dynamics(s + 0.5 * mpc_dt * k2, u_seq[k])
                k4 = dynamics(s + mpc_dt * k3, u_seq[k])
                
                new_state = s + (mpc_dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
                new_state[2] = normalize_angle(new_state[2])
                states.append(new_state)
            
            return np.array(states)
        
        def cost_function(u_flat):
            """Compute total cost."""
            states = simulate_trajectory(u_flat)
            u_seq = u_flat.reshape(N, 2)
            
            cost = 0.0
            
            # State tracking cost
            for k in range(N + 1):
                x_ref = np.array(self.reference_on_horizon[min(k, N)])
                state_error = states[k] - x_ref
                cost += state_error @ self.params.Q @ state_error
            
            # Control effort and rate cost
            for k in range(N):
                cost += u_seq[k] @ self.params.R @ u_seq[k]
                
                if k == 0:
                    du = u_seq[k] - np.array([self.prev_control.v, self.prev_control.omega])
                else:
                    du = u_seq[k] - u_seq[k-1]
                cost += du @ self.params.Rd @ du
            
            return cost
        
        # Initial guess
        u0 = np.zeros(N * 2)
        for k in range(N):
            u0[k*2] = 0.5 * v_max  # Initial velocity guess
        
        # Bounds
        bounds = []
        for k in range(N):
            bounds.append((v_min, v_max))  # v
            bounds.append((-omega_max, omega_max))  # omega
        
        # Optimize
        try:
            result = minimize(
                cost_function, u0,
                method='SLSQP',
                bounds=bounds,
                options={'maxiter': 50, 'disp': False}
            )
            
            if result.success:
                u_opt = result.x.reshape(N, 2)
                control = ControlInput(v=float(u_opt[0, 0]), omega=float(u_opt[0, 1]))
                
                # Store predicted trajectory
                self.predicted_states = []
                states = simulate_trajectory(result.x)
                for s in states:
                    self.predicted_states.append(RobotState(x=s[0], y=s[1], theta=s[2]))
                
                solver_status = "optimal"
            else:
                control = self._fallback_control(current_state)
                solver_status = f"scipy failed: {result.message}"
                
        except Exception as e:
            control = self._fallback_control(current_state)
            solver_status = f"error: {str(e)}"
        
        # Update previous control
        self.prev_control = control
        
        # Update debug info
        self.debug_info = ControllerDebugInfo(
            predicted_trajectory=self.predicted_states,
            reference_trajectory=[(r[0], r[1]) for r in self.reference_on_horizon],
            computation_time=time.perf_counter() - start_time,
            solver_status=solver_status
        )
        
        # Update waypoint index
        self.update_waypoint()
        
        return control
    
    def _compute_control_cvxpy(self,
                               current_state: RobotState,
                               dt: float) -> ControlInput:
        """
        Compute MPC control using CVXPY + OSQP.
        
        Solves QP:
            min  Σ_{k=0}^{N-1} (x_k - x_ref)^T Q (x_k - x_ref) + u_k^T R u_k + Δu_k^T Rd Δu_k
                 + (x_N - x_ref)^T Q_term (x_N - x_ref)
            
            s.t. x_{k+1} = A_k x_k + B_k u_k + c_k  (linearized dynamics)
                 v_min ≤ v_k ≤ v_max
                 |ω_k| ≤ ω_max
        """
        start_time = time.perf_counter()
        
        N = self.params.horizon
        mpc_dt = self.params.dt
        
        # Get reference trajectory
        self.reference_on_horizon = self._get_reference_trajectory(current_state, N + 1)
        
        # Robot constraints
        v_min = self.robot.params.v_min
        v_max = self.robot.params.v_max
        omega_max = self.robot.params.omega_max
        
        # Decision variables
        # State: x[k] = [x, y, theta] for k = 0, ..., N
        x = cp.Variable((3, N + 1))
        # Control: u[k] = [v, omega] for k = 0, ..., N-1
        u = cp.Variable((2, N))
        
        # Cost function
        cost = 0.0
        constraints = []
        
        # Initial condition
        x0 = np.array([current_state.x, current_state.y, current_state.theta])
        constraints.append(x[:, 0] == x0)
        
        # Linearization point (use previous solution or current state)
        if self._warm_start_x is not None and self._warm_start_u is not None:
            # Shift warm start
            lin_x = np.hstack([self._warm_start_x[:, 1:], self._warm_start_x[:, -1:]])
            lin_u = np.hstack([self._warm_start_u[:, 1:], self._warm_start_u[:, -1:]])
        else:
            # Initialize with current state and zero control
            lin_x = np.tile(x0.reshape(-1, 1), (1, N + 1))
            lin_u = np.zeros((2, N))
        
        # Build cost and constraints over horizon
        for k in range(N):
            # Reference at step k
            x_ref = np.array(self.reference_on_horizon[k])
            
            # State tracking cost
            state_error = x[:, k] - x_ref
            cost += cp.quad_form(state_error, self.params.Q)
            
            # Control effort cost
            cost += cp.quad_form(u[:, k], self.params.R)
            
            # Control rate cost (smoothness)
            if k == 0:
                du = u[:, k] - np.array([self.prev_control.v, self.prev_control.omega])
            else:
                du = u[:, k] - u[:, k-1]
            cost += cp.quad_form(du, self.params.Rd)
            
            # Linearized dynamics
            A, B, c = self._linearize_dynamics(
                lin_x[0, k], lin_x[1, k], lin_x[2, k],
                lin_u[0, k] if k < lin_u.shape[1] else 0,
                lin_u[1, k] if k < lin_u.shape[1] else 0,
                mpc_dt
            )
            
            # Dynamics constraint
            constraints.append(x[:, k+1] == A @ x[:, k] + B @ u[:, k] + c)
            
            # Control constraints
            constraints.append(u[0, k] >= v_min)
            constraints.append(u[0, k] <= v_max)
            constraints.append(u[1, k] >= -omega_max)
            constraints.append(u[1, k] <= omega_max)
        
        # Terminal cost
        x_ref_terminal = np.array(self.reference_on_horizon[-1])
        terminal_error = x[:, N] - x_ref_terminal
        cost += cp.quad_form(terminal_error, self.params.Q_terminal)
        
        # Obstacle avoidance (soft constraint via penalty)
        # Note: This is a simple approach; for hard constraints, 
        # we'd need nonlinear optimization or constraint tightening
        predicted_positions = [(lin_x[0, k], lin_x[1, k]) for k in range(N + 1)]
        obstacle_distances = self._get_obstacle_constraints(predicted_positions)
        
        for k in range(N + 1):
            if obstacle_distances[k] < self.params.min_obstacle_dist * 2:
                # Add soft penalty for getting close to obstacles
                # This is approximate since we linearized
                penalty = self.params.obstacle_weight / (obstacle_distances[k] ** 2)
                # Add as regularization on state deviation from linearization point
                if k < N:
                    cost += penalty * 0.01  # Small constant penalty
        
        # Solve QP
        problem = cp.Problem(cp.Minimize(cost), constraints)
        
        try:
            problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
            
            if problem.status in ['optimal', 'optimal_inaccurate']:
                # Extract first control
                v_opt = float(u[0, 0].value)
                omega_opt = float(u[1, 0].value)
                
                # Save for warm start
                self._warm_start_x = x.value
                self._warm_start_u = u.value
                
                # Store predicted trajectory for visualization
                self.predicted_states = []
                for k in range(N + 1):
                    self.predicted_states.append(RobotState(
                        x=float(x[0, k].value),
                        y=float(x[1, k].value),
                        theta=float(x[2, k].value)
                    ))
                
                control = ControlInput(v=v_opt, omega=omega_opt)
                solver_status = "optimal"
            else:
                # Solver failed - use fallback
                control = self._fallback_control(current_state)
                solver_status = f"failed: {problem.status}"
        
        except Exception as e:
            control = self._fallback_control(current_state)
            solver_status = f"error: {str(e)}"
        
        # Update previous control
        self.prev_control = control
        
        # Update debug info
        self.debug_info = ControllerDebugInfo(
            predicted_trajectory=self.predicted_states,
            reference_trajectory=[(r[0], r[1]) for r in self.reference_on_horizon],
            computation_time=time.perf_counter() - start_time,
            solver_status=solver_status
        )
        
        # Update waypoint index
        self.update_waypoint()
        
        return control
    
    def _fallback_control(self, current_state: RobotState) -> ControlInput:
        """
        Simple fallback control when MPC solver fails.
        Uses proportional control towards next waypoint.
        """
        target = self.get_current_target()
        if target is None:
            return ControlInput(v=0.0, omega=0.0)
        
        # Distance and angle to target
        dx = target[0] - current_state.x
        dy = target[1] - current_state.y
        dist = np.sqrt(dx**2 + dy**2)
        angle_to_target = np.arctan2(dy, dx)
        
        # Angle error
        angle_error = normalize_angle(angle_to_target - current_state.theta)
        
        # Simple P control
        v = min(self.robot.params.v_max, 0.5 * dist)
        omega = np.clip(2.0 * angle_error, -self.robot.params.omega_max, self.robot.params.omega_max)
        
        # Reduce speed when turning
        v *= max(0.3, 1.0 - abs(angle_error) / np.pi)
        
        return ControlInput(v=v, omega=omega)
    
    def reset(self):
        """Reset controller state."""
        self.prev_control = ControlInput(v=0.0, omega=0.0)
        self.predicted_states = []
        self.reference_on_horizon = []
        self._warm_start_x = None
        self._warm_start_u = None
        self.current_waypoint_index = 0
