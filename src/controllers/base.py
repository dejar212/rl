"""
Base class for robot controllers.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Any
from dataclasses import dataclass, field

from ..core.robot import Robot, RobotState, ControlInput
from ..core.environment import Environment


@dataclass
class ControllerDebugInfo:
    """Debug information from controller."""
    predicted_trajectory: list[RobotState] = field(default_factory=list)
    reference_trajectory: list[Tuple[float, float]] = field(default_factory=list)
    computation_time: float = 0.0
    solver_status: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class Controller(ABC):
    """
    Abstract base class for robot controllers.
    
    Controllers compute control inputs to track a reference path
    while avoiding obstacles.
    """
    
    def __init__(self, robot: Robot, environment: Environment):
        """
        Initialize controller.
        
        Args:
            robot: Robot to control
            environment: Environment with obstacles
        """
        self.robot = robot
        self.environment = environment
        
        # Reference path to track
        self.reference_path: list[Tuple[float, float]] = []
        self.current_waypoint_index: int = 0
        
        # Debug info from last control computation
        self.debug_info = ControllerDebugInfo()
    
    def set_reference_path(self, path: list[Tuple[float, float]]):
        """
        Set reference path to track.
        
        Args:
            path: List of waypoints [(x, y), ...]
        """
        self.reference_path = path
        self.current_waypoint_index = 0
    
    @abstractmethod
    def compute_control(self, 
                       current_state: RobotState,
                       dt: float) -> ControlInput:
        """
        Compute control input for current state.
        
        Args:
            current_state: Current robot state
            dt: Time step [s]
            
        Returns:
            Control input (v, ω)
        """
        pass
    
    def get_current_target(self) -> Optional[Tuple[float, float]]:
        """Get current target waypoint."""
        if not self.reference_path or self.current_waypoint_index >= len(self.reference_path):
            return None
        return self.reference_path[self.current_waypoint_index]
    
    def is_goal_reached(self, tolerance: float = 0.3) -> bool:
        """Check if goal (final waypoint) has been reached."""
        if not self.reference_path:
            return True
        
        goal = self.reference_path[-1]
        state = self.robot.state
        dist = ((state.x - goal[0])**2 + (state.y - goal[1])**2)**0.5
        return dist < tolerance
    
    def update_waypoint(self, lookahead: float = 0.5):
        """
        Advance waypoint index if robot is close enough.
        
        Args:
            lookahead: Distance at which to advance to next waypoint
        """
        if not self.reference_path:
            return
        
        state = self.robot.state
        
        # Skip waypoints that are behind or very close
        while self.current_waypoint_index < len(self.reference_path) - 1:
            wp = self.reference_path[self.current_waypoint_index]
            dist = ((state.x - wp[0])**2 + (state.y - wp[1])**2)**0.5
            
            if dist < lookahead:
                self.current_waypoint_index += 1
            else:
                break
