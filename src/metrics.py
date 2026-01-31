"""
Performance metrics for algorithm comparison.

Computes:
- Path length
- Smoothness
- Computation time
- Success rate
- Safety metrics
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np
import math
from collections import defaultdict

from .core.robot import Robot, RobotState, ControlInput
from .core.utils import euclidean_distance


@dataclass
class SimulationMetrics:
    """
    Comprehensive metrics from a single simulation run.
    """
    # Identity
    algorithm_name: str = ""
    scenario_name: str = ""
    
    # Success
    success: bool = False
    collision_occurred: bool = False
    timeout: bool = False
    
    # Time metrics
    planning_time: float = 0.0  # Time for path planning
    total_time: float = 0.0  # Total simulation time
    avg_control_time: float = 0.0  # Average time per control iteration
    
    # Path metrics
    path_length: float = 0.0  # Total distance traveled
    path_length_planned: float = 0.0  # Planned path length
    
    # Smoothness metrics
    smoothness: float = 0.0  # ∫(ω̇)² dt
    max_curvature: float = 0.0  # Maximum path curvature
    avg_curvature: float = 0.0
    
    # Control effort
    total_control_effort: float = 0.0  # ∫||u||² dt
    max_velocity: float = 0.0
    max_angular_velocity: float = 0.0
    
    # Tracking performance
    avg_tracking_error: float = 0.0  # Average deviation from reference
    max_tracking_error: float = 0.0
    
    # Safety
    min_obstacle_distance: float = float('inf')
    time_in_danger_zone: float = 0.0  # Time spent too close to obstacles
    
    # Algorithm-specific
    nodes_explored: int = 0  # For graph-based planners
    tree_size: int = 0  # For RRT variants
    mpc_solve_failures: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for easy export."""
        return {
            'algorithm': self.algorithm_name,
            'scenario': self.scenario_name,
            'success': self.success,
            'collision': self.collision_occurred,
            'timeout': self.timeout,
            'planning_time_ms': self.planning_time * 1000,
            'total_time_s': self.total_time,
            'avg_control_time_ms': self.avg_control_time * 1000,
            'path_length_m': self.path_length,
            'smoothness': self.smoothness,
            'max_curvature': self.max_curvature,
            'control_effort': self.total_control_effort,
            'avg_tracking_error_m': self.avg_tracking_error,
            'min_obstacle_dist_m': self.min_obstacle_distance,
            'nodes_explored': self.nodes_explored
        }


class MetricsCollector:
    """
    Collects metrics during simulation and computes statistics.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all collected data."""
        self.control_times: List[float] = []
        self.tracking_errors: List[float] = []
        self.obstacle_distances: List[float] = []
        self.velocities: List[float] = []
        self.angular_velocities: List[float] = []
        self.omega_dots: List[float] = []  # Angular acceleration
        
        self.prev_omega: Optional[float] = None
        self.prev_time: float = 0.0
        
        self.metrics = SimulationMetrics()
    
    def record_control(self, 
                       control: ControlInput,
                       computation_time: float,
                       dt: float):
        """Record control iteration data."""
        self.control_times.append(computation_time)
        self.velocities.append(abs(control.v))
        self.angular_velocities.append(abs(control.omega))
        
        # Compute angular acceleration
        if self.prev_omega is not None:
            omega_dot = (control.omega - self.prev_omega) / dt
            self.omega_dots.append(omega_dot**2)
        
        self.prev_omega = control.omega
    
    def record_tracking_error(self, error: float):
        """Record tracking error."""
        self.tracking_errors.append(error)
    
    def record_obstacle_distance(self, distance: float, danger_threshold: float = 0.5):
        """Record distance to nearest obstacle."""
        self.obstacle_distances.append(distance)
        
        if distance < self.metrics.min_obstacle_distance:
            self.metrics.min_obstacle_distance = distance
    
    def finalize(self,
                robot: Robot,
                success: bool,
                collision: bool,
                timeout: bool,
                total_time: float,
                planning_time: float,
                planned_path_length: float = 0.0,
                nodes_explored: int = 0) -> SimulationMetrics:
        """
        Compute final metrics.
        
        Args:
            robot: Robot with trajectory history
            success: Whether goal was reached
            collision: Whether collision occurred
            timeout: Whether simulation timed out
            total_time: Total simulation time
            planning_time: Time spent planning
            planned_path_length: Length of planned path
            nodes_explored: Nodes explored by planner
            
        Returns:
            Complete SimulationMetrics
        """
        self.metrics.success = success
        self.metrics.collision_occurred = collision
        self.metrics.timeout = timeout
        self.metrics.total_time = total_time
        self.metrics.planning_time = planning_time
        self.metrics.path_length_planned = planned_path_length
        self.metrics.nodes_explored = nodes_explored
        
        # Path length from trajectory
        self.metrics.path_length = robot.get_trajectory_length()
        
        # Smoothness
        if self.omega_dots:
            # Approximate ∫(ω̇)² dt
            dt = total_time / len(self.omega_dots) if self.omega_dots else 0.1
            self.metrics.smoothness = sum(self.omega_dots) * dt
        
        # Control timing
        if self.control_times:
            self.metrics.avg_control_time = np.mean(self.control_times)
        
        # Tracking
        if self.tracking_errors:
            self.metrics.avg_tracking_error = np.mean(self.tracking_errors)
            self.metrics.max_tracking_error = max(self.tracking_errors)
        
        # Velocities
        if self.velocities:
            self.metrics.max_velocity = max(self.velocities)
        if self.angular_velocities:
            self.metrics.max_angular_velocity = max(self.angular_velocities)
        
        # Control effort ∫||u||² dt
        if robot.control_history:
            dt = total_time / len(robot.control_history) if robot.control_history else 0.1
            effort = sum(c.v**2 + c.omega**2 for c in robot.control_history) * dt
            self.metrics.total_control_effort = effort
        
        # Time in danger zone
        danger_threshold = 0.5  # meters
        danger_count = sum(1 for d in self.obstacle_distances if d < danger_threshold)
        if self.obstacle_distances:
            self.metrics.time_in_danger_zone = (danger_count / len(self.obstacle_distances)) * total_time
        
        return self.metrics


class ComparisonTable:
    """
    Generate comparison tables for multiple algorithm runs.
    """
    
    def __init__(self):
        self.results: List[SimulationMetrics] = []
    
    def add_result(self, metrics: SimulationMetrics):
        """Add a simulation result."""
        self.results.append(metrics)
    
    def clear(self):
        """Clear all results."""
        self.results.clear()
    
    def get_summary(self) -> Dict[str, Dict[str, Any]]:
        """
        Get summary statistics grouped by algorithm.
        
        Returns:
            Dictionary mapping algorithm names to their statistics
        """
        by_algorithm: Dict[str, List[SimulationMetrics]] = defaultdict(list)
        
        for r in self.results:
            by_algorithm[r.algorithm_name].append(r)
        
        summary = {}
        
        for algo_name, runs in by_algorithm.items():
            successful_runs = [r for r in runs if r.success]
            
            summary[algo_name] = {
                'total_runs': len(runs),
                'success_rate': len(successful_runs) / len(runs) if runs else 0,
                'collision_rate': sum(1 for r in runs if r.collision_occurred) / len(runs) if runs else 0,
                'avg_planning_time_ms': np.mean([r.planning_time * 1000 for r in runs]),
                'std_planning_time_ms': np.std([r.planning_time * 1000 for r in runs]),
                'avg_path_length_m': np.mean([r.path_length for r in successful_runs]) if successful_runs else 0,
                'std_path_length_m': np.std([r.path_length for r in successful_runs]) if successful_runs else 0,
                'avg_smoothness': np.mean([r.smoothness for r in successful_runs]) if successful_runs else 0,
                'avg_total_time_s': np.mean([r.total_time for r in successful_runs]) if successful_runs else 0,
                'avg_control_time_ms': np.mean([r.avg_control_time * 1000 for r in runs]),
                'avg_tracking_error_m': np.mean([r.avg_tracking_error for r in runs]),
                'avg_min_obstacle_dist_m': np.mean([r.min_obstacle_distance for r in runs if r.min_obstacle_distance < float('inf')])
            }
        
        return summary
    
    def print_table(self):
        """Print formatted comparison table."""
        summary = self.get_summary()
        
        if not summary:
            print("No results to display.")
            return
        
        # Header
        print("\n" + "="*100)
        print("ALGORITHM COMPARISON RESULTS")
        print("="*100)
        
        # Column headers
        headers = [
            "Algorithm", "Success%", "Plan(ms)", "Path(m)", 
            "Time(s)", "Smooth", "Track Err", "Min Dist"
        ]
        header_line = f"{headers[0]:<15}"
        for h in headers[1:]:
            header_line += f"{h:>12}"
        print(header_line)
        print("-"*100)
        
        # Data rows
        for algo_name, stats in summary.items():
            row = f"{algo_name:<15}"
            row += f"{stats['success_rate']*100:>11.1f}%"
            row += f"{stats['avg_planning_time_ms']:>12.2f}"
            row += f"{stats['avg_path_length_m']:>12.2f}"
            row += f"{stats['avg_total_time_s']:>12.2f}"
            row += f"{stats['avg_smoothness']:>12.4f}"
            row += f"{stats['avg_tracking_error_m']:>12.4f}"
            
            min_dist = stats.get('avg_min_obstacle_dist_m', float('nan'))
            if math.isnan(min_dist) or min_dist == 0:
                row += f"{'N/A':>12}"
            else:
                row += f"{min_dist:>12.3f}"
            
            print(row)
        
        print("="*100)
        print("\nMetrics explanation:")
        print("  - Success%: Percentage of runs reaching goal without collision")
        print("  - Plan(ms): Average planning time in milliseconds")
        print("  - Path(m): Average path length in meters")
        print("  - Time(s): Average total navigation time in seconds")
        print("  - Smooth: Smoothness metric (lower is better)")
        print("  - Track Err: Average tracking error from reference path")
        print("  - Min Dist: Average minimum distance to obstacles")
        print()
    
    def export_csv(self, filename: str):
        """Export results to CSV file."""
        import csv
        
        if not self.results:
            print("No results to export.")
            return
        
        fieldnames = list(self.results[0].to_dict().keys())
        
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.results:
                writer.writerow(r.to_dict())
        
        print(f"Results exported to {filename}")
