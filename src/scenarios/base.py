"""
Base class for test scenarios.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any

from ..core.robot import Robot, RobotState, RobotParams
from ..core.environment import Environment


@dataclass
class ScenarioConfig:
    """Configuration for a test scenario."""
    name: str
    description: str
    world_width: float = 20.0
    world_height: float = 15.0
    start: Tuple[float, float, float] = (2.0, 2.0, 0.0)  # (x, y, theta)
    goal: Tuple[float, float] = (18.0, 13.0)
    max_time: float = 60.0  # Maximum simulation time [s]
    robot_params: RobotParams = field(default_factory=RobotParams)


class Scenario(ABC):
    """
    Abstract base class for test scenarios.
    
    Each scenario defines:
    - Environment configuration (obstacles)
    - Start and goal positions
    - Evaluation criteria
    """
    
    def __init__(self, config: Optional[ScenarioConfig] = None):
        """
        Initialize scenario.
        
        Args:
            config: Scenario configuration (or use default)
        """
        self.config = config or self._default_config()
        self.environment: Optional[Environment] = None
        self.robot: Optional[Robot] = None
        
        # Metrics
        self.path_length = 0.0
        self.completion_time = 0.0
        self.collision_count = 0
        self.success = False
    
    @abstractmethod
    def _default_config(self) -> ScenarioConfig:
        """Return default configuration for this scenario."""
        pass
    
    @abstractmethod
    def setup(self) -> Tuple[Environment, Robot]:
        """
        Set up the scenario environment and robot.
        
        Returns:
            (environment, robot) tuple
        """
        pass
    
    def reset(self):
        """Reset scenario to initial state."""
        self.environment, self.robot = self.setup()
        self.path_length = 0.0
        self.completion_time = 0.0
        self.collision_count = 0
        self.success = False
    
    def update(self, time: float):
        """
        Update scenario (called each simulation step).
        
        Args:
            time: Current simulation time
        """
        if self.environment:
            self.environment.update(time)
    
    def check_collision(self) -> bool:
        """Check if robot is in collision with any obstacle."""
        if not self.robot or not self.environment:
            return False
        
        state = self.robot.state
        return self.environment.check_collision(
            state.x, state.y, 
            self.robot.params.collision_radius
        )
    
    def check_goal_reached(self, tolerance: float = 0.5) -> bool:
        """Check if robot has reached the goal."""
        if not self.robot:
            return False
        
        state = self.robot.state
        goal = self.config.goal
        dist = ((state.x - goal[0])**2 + (state.y - goal[1])**2)**0.5
        return dist < tolerance
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get scenario performance metrics."""
        return {
            'name': self.config.name,
            'success': self.success,
            'path_length': self.path_length,
            'completion_time': self.completion_time,
            'collision_count': self.collision_count,
            'smoothness': self.robot.get_smoothness() if self.robot else 0.0
        }
