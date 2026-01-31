"""
Main simulation engine.
Integrates all components for running path planning and control experiments.
"""

from __future__ import annotations
from typing import Tuple, Optional, Dict, Any, List
from enum import Enum
import time
import math

from .core.robot import Robot, RobotState, ControlInput, RobotParams
from .core.environment import Environment
from .core.utils import normalize_angle, euclidean_distance

from .planners.base import Planner, PlannerResult
from .planners.astar import AStar, HybridAStar
from .planners.rrt import RRT, RRTStar

from .controllers.base import Controller
from .controllers.mpc import MPC, MPCParams
from .controllers.apf import APF, APFParams
from .controllers.pure_pursuit import PurePursuit

from .scenarios.base import Scenario
from .scenarios.labyrinth import LabyrinthScenario
from .scenarios.narrow_passage import NarrowPassageScenario
from .scenarios.dynamic_street import DynamicStreetScenario

from .metrics import SimulationMetrics, MetricsCollector, ComparisonTable

try:
    from .visualization.renderer import Renderer
    from .visualization.dashboard import Dashboard
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False


class SimulationState(Enum):
    """State of the simulation."""
    IDLE = "idle"
    PLANNING = "planning"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"
    COLLISION = "collision"


class Simulation:
    """
    Main simulation class.
    
    Orchestrates:
    - Scenario setup
    - Path planning
    - Robot control
    - Visualization
    - Metrics collection
    """
    
    def __init__(self,
                 scenario: Optional[Scenario] = None,
                 visualize: bool = True,
                 dt: float = 0.05):
        """
        Initialize simulation.
        
        Args:
            scenario: Test scenario (default: Labyrinth)
            visualize: Enable visualization
            dt: Simulation time step
        """
        self.scenario = scenario
        self.visualize = visualize and VISUALIZATION_AVAILABLE
        self.dt = dt
        
        # Components
        self.environment: Optional[Environment] = None
        self.robot: Optional[Robot] = None
        self.planner: Optional[Planner] = None
        self.controller: Optional[Controller] = None
        
        # Visualization
        self.renderer: Optional[Renderer] = None
        self.dashboard: Optional[Dashboard] = None
        
        # Simulation state
        self.state = SimulationState.IDLE
        self.current_time = 0.0
        self.planned_path: List[Tuple[float, float]] = []
        self.planner_result: Optional[PlannerResult] = None
        
        # Metrics
        self.metrics_collector = MetricsCollector()
        
        # Goal
        self.goal: Tuple[float, float] = (0, 0)
        
    def setup(self, 
              scenario: Optional[Scenario] = None,
              planner_type: str = "astar",
              controller_type: str = "mpc"):
        """
        Set up simulation with specified components.
        
        Args:
            scenario: Scenario to use (or keep current)
            planner_type: "astar", "hybrid_astar", "rrt", "rrt_star"
            controller_type: "mpc", "apf", "pure_pursuit", "hybrid"
        """
        if scenario:
            self.scenario = scenario
        
        if not self.scenario:
            self.scenario = LabyrinthScenario()
        
        # Setup scenario
        self.scenario.reset()
        self.environment = self.scenario.environment
        self.robot = self.scenario.robot
        self.goal = self.scenario.config.goal
        
        # Setup planner
        self._setup_planner(planner_type)
        
        # Setup controller
        self._setup_controller(controller_type)
        
        # Setup visualization
        if self.visualize:
            self._setup_visualization()
        
        # Reset metrics
        self.metrics_collector.reset()
        self.metrics_collector.metrics.algorithm_name = f"{planner_type}+{controller_type}"
        self.metrics_collector.metrics.scenario_name = self.scenario.config.name
        
        self.state = SimulationState.IDLE
        self.current_time = 0.0
        self.planned_path = []
    
    def _setup_planner(self, planner_type: str):
        """Initialize path planner."""
        if planner_type == "astar":
            self.planner = AStar(
                self.environment,
                self.robot.params,
                diagonal_movement=True
            )
        elif planner_type == "hybrid_astar":
            self.planner = HybridAStar(
                self.environment,
                self.robot.params
            )
        elif planner_type == "rrt":
            self.planner = RRT(
                self.environment,
                self.robot.params,
                step_size=0.5,
                goal_sample_rate=0.1
            )
        elif planner_type == "rrt_star":
            self.planner = RRTStar(
                self.environment,
                self.robot.params,
                step_size=0.5,
                goal_sample_rate=0.1
            )
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
        
        # Set visualization callback
        if self.visualize and self.renderer:
            self.planner.set_visualization_callback(self._planner_callback)
    
    def _setup_controller(self, controller_type: str):
        """Initialize motion controller."""
        if controller_type == "mpc":
            mpc_params = MPCParams(
                horizon=15,
                dt=0.1,
                Q=np.diag([10.0, 10.0, 1.0]),
                R=np.diag([0.1, 0.1]),
                Rd=np.diag([0.5, 0.5])
            )
            self.controller = MPC(
                self.robot,
                self.environment,
                mpc_params
            )
        elif controller_type == "apf":
            apf_params = APFParams(
                k_attractive=1.5,
                k_repulsive=150.0,
                influence_radius=2.0
            )
            self.controller = APF(
                self.robot,
                self.environment,
                apf_params
            )
        elif controller_type == "pure_pursuit":
            self.controller = PurePursuit(
                self.robot,
                self.environment,
                lookahead_distance=1.0,
                base_velocity=0.8
            )
        elif controller_type == "hybrid":
            # APF for obstacle avoidance + Pure Pursuit for path tracking
            # For simplicity, default to MPC which handles both
            self.controller = MPC(
                self.robot,
                self.environment,
                MPCParams()
            )
        else:
            raise ValueError(f"Unknown controller type: {controller_type}")
    
    def _setup_visualization(self):
        """Initialize visualization components."""
        if not VISUALIZATION_AVAILABLE:
            return
        
        config = self.scenario.config
        self.renderer = Renderer(
            width=1400,
            height=900,
            world_width=config.world_width,
            world_height=config.world_height
        )
        
        # Dashboard on right side
        self.dashboard = Dashboard(
            self.renderer.screen,
            x=self.renderer.view_width,
            y=0,
            width=self.renderer.dashboard_width,
            height=self.renderer.screen_height
        )
    
    def _planner_callback(self, data: Dict[str, Any]):
        """Callback for planner visualization updates."""
        if not self.visualize or not self.renderer:
            return
        
        # Handle events
        if not self.renderer.handle_events():
            self.state = SimulationState.FINISHED
            return
        
        # Draw current state
        self.renderer.clear()
        self.renderer.draw_grid()
        self.renderer.draw_obstacles(self.environment)
        
        # Draw algorithm-specific debug
        if data.get('type') == 'astar_progress':
            self.renderer.draw_astar_debug(
                data.get('explored', []),
                self.environment.grid_resolution
            )
        elif data.get('type') in ['rrt_progress', 'rrt_star_progress']:
            self.renderer.draw_rrt_debug(
                data.get('tree_edges', []),
                data.get('rewire_edges', [])
            )
        elif data.get('type') == 'hybrid_astar_progress':
            # Draw explored states
            for state in data.get('explored', [])[-200:]:
                pos = self.renderer.world_to_screen(state[0], state[1])
                pygame.draw.circle(self.renderer.screen, 
                                 self.renderer.colors.ASTAR_CLOSED, pos, 2)
        
        self.renderer.draw_start(self.scenario.config.start[:2])
        self.renderer.draw_goal(self.goal)
        self.renderer.draw_robot(self.robot)
        
        # Update display
        self.renderer.update()
    
    def plan_path(self) -> bool:
        """
        Run path planner.
        
        Returns:
            True if valid path found
        """
        if not self.planner:
            return False
        
        self.state = SimulationState.PLANNING
        
        start_state = self.robot.state
        goal_state = RobotState(x=self.goal[0], y=self.goal[1], theta=0.0)
        
        # Run planner
        self.planner_result = self.planner.plan(
            start_state, 
            goal_state,
            max_iterations=20000
        )
        
        if self.planner_result.success:
            self.planned_path = self.planner_result.path
            
            # Set path for controller
            if self.controller:
                self.controller.set_reference_path(self.planned_path)
            
            # Update metrics
            self.metrics_collector.metrics.planning_time = self.planner_result.planning_time
            self.metrics_collector.metrics.path_length_planned = self.planner_result.path_length
            self.metrics_collector.metrics.nodes_explored = self.planner_result.nodes_explored
            
            self.state = SimulationState.IDLE
            return True
        else:
            self.state = SimulationState.IDLE
            return False
    
    def step(self) -> bool:
        """
        Execute one simulation step.
        
        Returns:
            True if simulation should continue, False if finished
        """
        if self.state not in [SimulationState.RUNNING, SimulationState.IDLE]:
            return False
        
        if self.state == SimulationState.IDLE:
            self.state = SimulationState.RUNNING
        
        # Update scenario (dynamic obstacles)
        self.scenario.update(self.current_time)
        
        # Check collision
        if self.scenario.check_collision():
            self.state = SimulationState.COLLISION
            self.metrics_collector.metrics.collision_occurred = True
            return False
        
        # Check goal reached
        if self.scenario.check_goal_reached(tolerance=0.5):
            self.state = SimulationState.FINISHED
            self.metrics_collector.metrics.success = True
            return False
        
        # Check timeout
        if self.current_time > self.scenario.config.max_time:
            self.state = SimulationState.FINISHED
            self.metrics_collector.metrics.timeout = True
            return False
        
        # Compute control
        if self.controller:
            start_time = time.perf_counter()
            control = self.controller.compute_control(self.robot.state, self.dt)
            control_time = time.perf_counter() - start_time
            
            # Apply control
            self.robot.step_rk4(control, self.dt)
            
            # Record metrics
            self.metrics_collector.record_control(control, control_time, self.dt)
            
            # Tracking error
            if self.planned_path:
                target = self.controller.get_current_target()
                if target:
                    error = euclidean_distance(
                        (self.robot.state.x, self.robot.state.y), 
                        target
                    )
                    self.metrics_collector.record_tracking_error(error)
            
            # Obstacle distance
            dist = self.environment.get_distance_to_obstacles(
                self.robot.state.x, self.robot.state.y
            )
            self.metrics_collector.record_obstacle_distance(dist)
        
        self.current_time += self.dt
        return True
    
    def run(self, 
           plan_first: bool = True,
           realtime: bool = True) -> SimulationMetrics:
        """
        Run complete simulation.
        
        Args:
            plan_first: Whether to run planner before simulation
            realtime: Whether to run at real-time speed (with visualization)
            
        Returns:
            Final simulation metrics
        """
        # Plan path
        if plan_first:
            if not self.plan_path():
                print("Planning failed!")
                return self.metrics_collector.finalize(
                    self.robot, False, False, False, 0, 0
                )
            print(f"Path planned in {self.planner_result.planning_time*1000:.2f}ms")
            print(f"Path length: {self.planner_result.path_length:.2f}m")
        
        # Main simulation loop
        self.state = SimulationState.RUNNING
        
        while self.step():
            # Visualization
            if self.visualize and self.renderer:
                if not self.renderer.handle_events():
                    break
                
                self._draw_frame()
                
                if realtime:
                    self.renderer.update()
        
        # Finalize metrics
        metrics = self.metrics_collector.finalize(
            self.robot,
            self.metrics_collector.metrics.success,
            self.metrics_collector.metrics.collision_occurred,
            self.metrics_collector.metrics.timeout,
            self.current_time,
            self.planner_result.planning_time if self.planner_result else 0,
            self.planner_result.path_length if self.planner_result else 0,
            self.planner_result.nodes_explored if self.planner_result else 0
        )
        
        # Print results
        self._print_results()
        
        return metrics
    
    def _draw_frame(self):
        """Draw current simulation frame."""
        if not self.renderer:
            return
        
        self.renderer.clear()
        
        # Background elements
        self.renderer.draw_grid()
        
        # Potential field (if enabled)
        if self.renderer.show_potential_field and isinstance(self.controller, APF):
            potential = self.controller.compute_potential_field(self.goal)
            self.renderer.draw_potential_field(potential, 0.2)
        
        # Algorithm debug
        if self.planner_result and self.renderer.show_algorithm_debug:
            debug_data = self.planner_result.debug_data
            
            if 'explored_nodes' in debug_data:
                self.renderer.draw_astar_debug(
                    debug_data['explored_nodes'],
                    self.environment.grid_resolution
                )
            
            if 'tree_edges' in debug_data:
                self.renderer.draw_rrt_debug(
                    debug_data['tree_edges'],
                    debug_data.get('rewire_edges', [])
                )
        
        # Environment
        self.renderer.draw_obstacles(self.environment)
        
        # Planned path
        if self.planned_path:
            self.renderer.draw_path(
                self.planned_path,
                self.renderer.colors.PATH_REFERENCE,
                width=2,
                dashed=False
            )
        
        # Predicted trajectory (MPC)
        if isinstance(self.controller, MPC) and self.controller.predicted_states:
            self.renderer.draw_predicted_trajectory(self.controller.predicted_states)
        
        # Forces (APF)
        if isinstance(self.controller, APF):
            self.renderer.draw_forces(
                (self.robot.state.x, self.robot.state.y),
                self.controller.attractive_force,
                self.controller.repulsive_force,
                self.controller.total_force
            )
        
        # Robot trajectory
        self.renderer.draw_trajectory(self.robot)
        
        # LIDAR
        self.renderer.draw_lidar(self.robot, self.environment)
        
        # Markers
        self.renderer.draw_start(self.scenario.config.start[:2])
        self.renderer.draw_goal(self.goal)
        
        # Robot
        self.renderer.draw_robot(self.robot)
        
        # Dashboard
        if self.dashboard:
            # Compute tracking error
            pos_error = 0.0
            angle_error = 0.0
            if self.controller:
                target = self.controller.get_current_target()
                if target:
                    pos_error = euclidean_distance(
                        (self.robot.state.x, self.robot.state.y),
                        target
                    )
                    angle_to_target = math.atan2(
                        target[1] - self.robot.state.y,
                        target[0] - self.robot.state.x
                    )
                    angle_error = normalize_angle(angle_to_target - self.robot.state.theta)
            
            # Get current control
            v, omega = 0.0, 0.0
            if self.robot.control_history:
                last_control = self.robot.control_history[-1]
                v, omega = last_control.v, last_control.omega
            
            self.dashboard.update(
                time=self.current_time,
                v=v,
                omega=omega,
                pos_error=pos_error,
                angle_error=angle_error,
                robot_state=(self.robot.state.x, self.robot.state.y, self.robot.state.theta),
                goal=self.goal
            )
            
            # Set status
            status_text = f"{self.state.value.upper()}"
            if self.state == SimulationState.RUNNING:
                self.dashboard.set_status(status_text, "success")
            elif self.state == SimulationState.COLLISION:
                self.dashboard.set_status("COLLISION!", "error")
            elif self.state == SimulationState.FINISHED:
                if self.metrics_collector.metrics.success:
                    self.dashboard.set_status("GOAL REACHED!", "success")
                else:
                    self.dashboard.set_status("TIMEOUT", "warning")
            
            # Algorithm info
            algo_name = self.metrics_collector.metrics.algorithm_name
            comp_time = self.controller.debug_info.computation_time if self.controller else 0
            self.dashboard.set_algorithm_info(
                name=algo_name,
                computation_time=comp_time,
                path_length=self.robot.get_trajectory_length(),
                nodes_explored=self.planner_result.nodes_explored if self.planner_result else 0
            )
            
            self.dashboard.draw()
    
    def _print_results(self):
        """Print simulation results to console."""
        metrics = self.metrics_collector.metrics
        
        print("\n" + "="*60)
        print(f"SIMULATION RESULTS: {metrics.scenario_name}")
        print("="*60)
        print(f"Algorithm: {metrics.algorithm_name}")
        print(f"Success: {metrics.success}")
        print(f"Collision: {metrics.collision_occurred}")
        print(f"Timeout: {metrics.timeout}")
        print(f"Total time: {metrics.total_time:.2f} s")
        print(f"Path length: {metrics.path_length:.2f} m")
        print(f"Smoothness: {metrics.smoothness:.6f}")
        print(f"Avg tracking error: {metrics.avg_tracking_error:.4f} m")
        print(f"Min obstacle distance: {metrics.min_obstacle_distance:.3f} m")
        print("="*60 + "\n")
    
    def close(self):
        """Clean up resources."""
        if self.renderer:
            self.renderer.quit()


# Import numpy for MPC params
import numpy as np

# Import pygame for drawing in callback
try:
    import pygame
except ImportError:
    pass
