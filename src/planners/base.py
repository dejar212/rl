"""
Base classes for path planning algorithms.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Tuple, Optional, Any
import time

from ..core.environment import Environment
from ..core.robot import RobotState, RobotParams


@dataclass
class PlannerResult:
    """
    Result of path planning operation.
    
    Attributes:
        success: Whether a valid path was found
        path: List of waypoints [(x, y), ...]
        path_with_orientation: List of states [(x, y, theta), ...]
        planning_time: Time taken for planning [s]
        path_length: Total path length [m]
        nodes_explored: Number of nodes explored during search
        iterations: Number of algorithm iterations
        debug_data: Algorithm-specific debug information
    """
    success: bool = False
    path: list[Tuple[float, float]] = field(default_factory=list)
    path_with_orientation: list[Tuple[float, float, float]] = field(default_factory=list)
    planning_time: float = 0.0
    path_length: float = 0.0
    nodes_explored: int = 0
    iterations: int = 0
    debug_data: dict[str, Any] = field(default_factory=dict)
    
    def compute_path_length(self):
        """Calculate and set path length."""
        if len(self.path) < 2:
            self.path_length = 0.0
            return
        
        total = 0.0
        for i in range(1, len(self.path)):
            dx = self.path[i][0] - self.path[i-1][0]
            dy = self.path[i][1] - self.path[i-1][1]
            total += (dx**2 + dy**2)**0.5
        self.path_length = total


class Planner(ABC):
    """
    Abstract base class for path planners.
    """
    
    def __init__(self, 
                 environment: Environment,
                 robot_params: Optional[RobotParams] = None):
        """
        Initialize planner.
        
        Args:
            environment: Environment with obstacles
            robot_params: Robot parameters (optional)
        """
        self.environment = environment
        self.robot_params = robot_params or RobotParams()
        
        # Visualization callback for real-time display
        self._visualization_callback: Optional[callable] = None
        
        # Debug data collected during planning
        self.debug_data: dict[str, Any] = {}
    
    @abstractmethod
    def plan(self, 
            start: Tuple[float, float] | RobotState,
            goal: Tuple[float, float] | RobotState,
            **kwargs) -> PlannerResult:
        """
        Plan a path from start to goal.
        
        Args:
            start: Start position or state
            goal: Goal position or state
            **kwargs: Algorithm-specific parameters
            
        Returns:
            PlannerResult with path and metadata
        """
        pass
    
    def set_visualization_callback(self, callback: callable):
        """
        Set callback for real-time visualization.
        
        Callback signature: callback(data: dict) -> None
        Data contains algorithm-specific information for visualization.
        """
        self._visualization_callback = callback
    
    def _notify_visualization(self, data: dict):
        """Call visualization callback if set."""
        if self._visualization_callback is not None:
            self._visualization_callback(data)
    
    def _extract_position(self, 
                         point: Tuple[float, float] | RobotState) -> Tuple[float, float]:
        """Extract (x, y) position from point or state."""
        if isinstance(point, RobotState):
            return (point.x, point.y)
        return point
    
    def _extract_state(self,
                      point: Tuple[float, float] | RobotState) -> RobotState:
        """Extract RobotState from point, creating one if needed."""
        if isinstance(point, RobotState):
            return point
        return RobotState(x=point[0], y=point[1], theta=0.0)


class PlannerTimer:
    """Context manager for timing planning operations."""
    
    def __init__(self):
        self.start_time = 0.0
        self.elapsed = 0.0
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start_time
