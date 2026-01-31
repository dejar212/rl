"""
Narrow Passage scenario - tests precision control through tight spaces.
Tests trajectory tracking accuracy and controller performance.
"""

from __future__ import annotations
from typing import Tuple
import math

from .base import Scenario, ScenarioConfig
from ..core.robot import Robot, RobotState, RobotParams
from ..core.environment import (
    Environment, create_rectangle_obstacle, create_wall, create_circle_obstacle
)


class NarrowPassageScenario(Scenario):
    """
    Scenario with narrow passages requiring precise navigation.
    
    Tests:
    - Trajectory tracking accuracy
    - Control precision in tight spaces
    - MPC constraint handling
    """
    
    def _default_config(self) -> ScenarioConfig:
        return ScenarioConfig(
            name="Narrow Passage",
            description="Tight corridors testing precision control",
            world_width=20.0,
            world_height=15.0,
            start=(2.0, 7.5, 0.0),
            goal=(18.0, 7.5),
            max_time=60.0,
            robot_params=RobotParams(
                radius=0.25,
                v_max=0.8,
                omega_max=1.2,
                safety_margin=0.05
            )
        )
    
    def setup(self) -> Tuple[Environment, Robot]:
        """Create narrow passage environment."""
        env = Environment(
            width=self.config.world_width,
            height=self.config.world_height,
            grid_resolution=0.1
        )
        
        # Create a series of narrow passages
        
        # First narrow section (horizontal corridor)
        passage_width = 1.2  # Robot radius is 0.25, so this is tight
        
        # Top wall of first corridor
        env.add_obstacle(create_rectangle_obstacle(
            5, 7.5 + passage_width/2 + 1.5, 6, 3
        ))
        # Bottom wall of first corridor
        env.add_obstacle(create_rectangle_obstacle(
            5, 7.5 - passage_width/2 - 1.5, 6, 3
        ))
        
        # Second section - S-curve
        # Upper obstacle
        env.add_obstacle(create_rectangle_obstacle(
            10, 10, 2, 4
        ))
        # Lower obstacle (offset)
        env.add_obstacle(create_rectangle_obstacle(
            12, 5, 2, 4
        ))
        
        # Third narrow section - diagonal passage
        # Create angled walls
        env.add_obstacle(create_rectangle_obstacle(
            15, 10, 4, 1.5, rotation=math.pi/6
        ))
        env.add_obstacle(create_rectangle_obstacle(
            15, 5, 4, 1.5, rotation=-math.pi/6
        ))
        
        # Add some circular obstacles as additional challenges
        env.add_obstacle(create_circle_obstacle(3.5, 10, 1.0))
        env.add_obstacle(create_circle_obstacle(3.5, 5, 1.0))
        env.add_obstacle(create_circle_obstacle(8.5, 11, 0.8))
        env.add_obstacle(create_circle_obstacle(8.5, 4, 0.8))
        env.add_obstacle(create_circle_obstacle(17, 3, 1.2))
        env.add_obstacle(create_circle_obstacle(17, 12, 1.2))
        
        # Final gate
        env.add_obstacle(create_rectangle_obstacle(
            18.5, 11, 1, 3
        ))
        env.add_obstacle(create_rectangle_obstacle(
            18.5, 4, 1, 3
        ))
        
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
