"""
Labyrinth scenario - complex static environment for testing path planning.
Tests global planning algorithms (A*, RRT*) in cluttered environments.
"""

from __future__ import annotations
from typing import Tuple

from .base import Scenario, ScenarioConfig
from ..core.robot import Robot, RobotState, RobotParams
from ..core.environment import (
    Environment, create_rectangle_obstacle, create_wall, create_circle_obstacle
)


class LabyrinthScenario(Scenario):
    """
    Complex maze/labyrinth environment.
    
    Tests:
    - Path planning in cluttered spaces
    - Navigation around multiple obstacles
    - Finding optimal routes through maze
    """
    
    def _default_config(self) -> ScenarioConfig:
        return ScenarioConfig(
            name="Labyrinth",
            description="Complex maze environment for testing path planning algorithms",
            world_width=20.0,
            world_height=15.0,
            start=(1.5, 1.5, 0.0),
            goal=(18.0, 13.5),
            max_time=120.0,
            robot_params=RobotParams(
                radius=0.3,
                v_max=1.0,
                omega_max=1.5
            )
        )
    
    def setup(self) -> Tuple[Environment, Robot]:
        """Create labyrinth environment."""
        env = Environment(
            width=self.config.world_width,
            height=self.config.world_height,
            grid_resolution=0.1
        )
        
        # Outer walls (with gaps)
        # Bottom wall
        env.add_obstacle(create_wall(0, 0, 8, 0, 0.3))
        env.add_obstacle(create_wall(12, 0, 20, 0, 0.3))
        
        # Top wall
        env.add_obstacle(create_wall(0, 15, 7, 15, 0.3))
        env.add_obstacle(create_wall(10, 15, 20, 15, 0.3))
        
        # Left wall
        env.add_obstacle(create_wall(0, 0, 0, 6, 0.3))
        env.add_obstacle(create_wall(0, 9, 0, 15, 0.3))
        
        # Right wall
        env.add_obstacle(create_wall(20, 0, 20, 5, 0.3))
        env.add_obstacle(create_wall(20, 8, 20, 15, 0.3))
        
        # Internal maze walls - horizontal
        env.add_obstacle(create_wall(2, 3, 7, 3, 0.2))
        env.add_obstacle(create_wall(4, 6, 10, 6, 0.2))
        env.add_obstacle(create_wall(0, 9, 5, 9, 0.2))
        env.add_obstacle(create_wall(8, 9, 13, 9, 0.2))
        env.add_obstacle(create_wall(3, 12, 9, 12, 0.2))
        env.add_obstacle(create_wall(12, 12, 17, 12, 0.2))
        
        # Internal maze walls - vertical
        env.add_obstacle(create_wall(7, 0, 7, 4.5, 0.2))
        env.add_obstacle(create_wall(10, 2, 10, 7, 0.2))
        env.add_obstacle(create_wall(13, 0, 13, 5, 0.2))
        env.add_obstacle(create_wall(16, 3, 16, 9, 0.2))
        env.add_obstacle(create_wall(5, 9, 5, 13, 0.2))
        env.add_obstacle(create_wall(9, 6, 9, 10, 0.2))
        env.add_obstacle(create_wall(12, 8, 12, 13, 0.2))
        env.add_obstacle(create_wall(17, 9, 17, 14, 0.2))
        
        # Some circular obstacles as additional complexity
        env.add_obstacle(create_circle_obstacle(3, 7.5, 0.6))
        env.add_obstacle(create_circle_obstacle(14.5, 7, 0.7))
        env.add_obstacle(create_circle_obstacle(8, 4, 0.5))
        env.add_obstacle(create_circle_obstacle(15, 11, 0.5))
        
        # Create robot
        robot = Robot(
            initial_state=RobotState(
                x=self.config.start[0],
                y=self.config.start[1],
                theta=self.config.start[2]
            ),
            params=self.config.robot_params
        )
        
        self.environment = env
        self.robot = robot
        
        return env, robot
