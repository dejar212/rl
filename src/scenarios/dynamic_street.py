"""
Dynamic Street scenario - moving obstacles crossing the path.
Tests reactive control and obstacle avoidance (MPC, APF).
"""

from __future__ import annotations
from typing import Tuple
import math

from .base import Scenario, ScenarioConfig
from ..core.robot import Robot, RobotState, RobotParams
from ..core.environment import (
    Environment, create_rectangle_obstacle, create_circle_obstacle,
    create_moving_obstacle, create_orbiting_obstacle, DynamicObstacle,
    ObstacleType
)


class DynamicStreetScenario(Scenario):
    """
    Urban-like environment with moving obstacles (pedestrians, vehicles).
    
    Tests:
    - Reactive obstacle avoidance
    - MPC re-planning capabilities
    - APF response to dynamic obstacles
    """
    
    def _default_config(self) -> ScenarioConfig:
        return ScenarioConfig(
            name="Dynamic Street",
            description="Environment with moving obstacles crossing the path",
            world_width=20.0,
            world_height=15.0,
            start=(2.0, 7.5, 0.0),
            goal=(18.0, 7.5),
            max_time=45.0,
            robot_params=RobotParams(
                radius=0.3,
                v_max=1.2,
                omega_max=2.0
            )
        )
    
    def setup(self) -> Tuple[Environment, Robot]:
        """Create dynamic street environment."""
        env = Environment(
            width=self.config.world_width,
            height=self.config.world_height,
            grid_resolution=0.1
        )
        
        # Static obstacles - "buildings" on sides
        # Top side buildings
        env.add_obstacle(create_rectangle_obstacle(3, 13, 2, 3))
        env.add_obstacle(create_rectangle_obstacle(8, 13, 3, 3))
        env.add_obstacle(create_rectangle_obstacle(14, 13, 2.5, 3))
        
        # Bottom side buildings
        env.add_obstacle(create_rectangle_obstacle(3, 2, 2, 3))
        env.add_obstacle(create_rectangle_obstacle(8, 2, 3, 3))
        env.add_obstacle(create_rectangle_obstacle(14, 2, 2.5, 3))
        
        # Central obstacles (traffic islands)
        env.add_obstacle(create_circle_obstacle(6, 7.5, 0.5))
        env.add_obstacle(create_circle_obstacle(12, 7.5, 0.5))
        
        # Dynamic obstacles - "pedestrians" crossing the street
        
        # Pedestrian 1 - crosses from top to bottom
        env.add_obstacle(create_moving_obstacle(
            x=5.0, y=11.0,
            radius=0.4,
            vx=0.0, vy=-0.6
        ))
        
        # Pedestrian 2 - crosses from bottom to top  
        env.add_obstacle(create_moving_obstacle(
            x=9.0, y=4.0,
            radius=0.4,
            vx=0.0, vy=0.5
        ))
        
        # Pedestrian 3 - diagonal crossing
        env.add_obstacle(create_moving_obstacle(
            x=13.0, y=11.0,
            radius=0.35,
            vx=0.3, vy=-0.7
        ))
        
        # "Vehicle" moving in opposite direction (larger, faster)
        env.add_obstacle(create_moving_obstacle(
            x=17.0, y=6.0,
            radius=0.6,
            vx=-0.8, vy=0.0
        ))
        
        # Orbiting obstacle (e.g., rotating barrier or roundabout)
        env.add_obstacle(create_orbiting_obstacle(
            center_x=10.0, center_y=7.5,
            orbit_radius=1.8,
            obstacle_radius=0.35,
            angular_speed=0.8,
            initial_phase=0.0
        ))
        
        # Another orbiting obstacle (opposite phase)
        env.add_obstacle(create_orbiting_obstacle(
            center_x=10.0, center_y=7.5,
            orbit_radius=1.8,
            obstacle_radius=0.35,
            angular_speed=0.8,
            initial_phase=math.pi
        ))
        
        # Pedestrian with sinusoidal motion (wandering)
        def sinusoidal_motion(t: float) -> Tuple[float, float]:
            x = 15.0 + 0.5 * math.sin(0.5 * t)
            y = 5.0 + 3.0 * (t / 10.0)  # Slowly moving up
            return (x, y)
        
        wandering_ped = DynamicObstacle(
            obstacle_type=ObstacleType.CIRCLE,
            position=(15.0, 5.0),
            radius=0.3,
            motion_func=sinusoidal_motion
        )
        env.add_obstacle(wandering_ped)
        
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
    
    def update(self, time: float):
        """Update dynamic obstacles."""
        super().update(time)
        
        # Check if any dynamic obstacles have left the environment
        # and optionally respawn them
        if self.environment:
            for obs in self.environment.dynamic_obstacles:
                x, y = obs.position
                
                # Wrap around or respawn
                if hasattr(obs, 'velocity') and obs.velocity != (0.0, 0.0):
                    if y < 0:
                        obs.initial_position = (obs.initial_position[0], 15.0)
                    elif y > 15:
                        obs.initial_position = (obs.initial_position[0], 0.0)
                    if x < 0:
                        obs.initial_position = (20.0, obs.initial_position[1])
                    elif x > 20:
                        obs.initial_position = (0.0, obs.initial_position[1])
