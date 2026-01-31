"""Core modules: robot model, environment, and utilities."""

from .robot import Robot, RobotState, ControlInput
from .environment import Environment, Obstacle, DynamicObstacle
from .utils import normalize_angle, euclidean_distance

__all__ = [
    'Robot', 'RobotState', 'ControlInput',
    'Environment', 'Obstacle', 'DynamicObstacle',
    'normalize_angle', 'euclidean_distance'
]
