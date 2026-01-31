"""
Color definitions for visualization.
Modern engineering aesthetic with clear visual hierarchy.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Colors:
    """Color palette for visualization."""
    
    # Background
    BACKGROUND: Tuple[int, int, int] = (18, 18, 24)  # Dark blue-black
    GRID: Tuple[int, int, int] = (35, 35, 45)  # Subtle grid
    GRID_MAJOR: Tuple[int, int, int] = (50, 50, 65)  # Major grid lines
    
    # Robot
    ROBOT_BODY: Tuple[int, int, int] = (0, 200, 150)  # Teal
    ROBOT_OUTLINE: Tuple[int, int, int] = (0, 255, 200)  # Bright teal
    ROBOT_HEADING: Tuple[int, int, int] = (255, 255, 255)  # White
    
    # Obstacles
    OBSTACLE_STATIC: Tuple[int, int, int] = (120, 60, 60)  # Dark red
    OBSTACLE_STATIC_OUTLINE: Tuple[int, int, int] = (200, 80, 80)  # Red
    OBSTACLE_DYNAMIC: Tuple[int, int, int] = (180, 100, 50)  # Orange
    OBSTACLE_DYNAMIC_OUTLINE: Tuple[int, int, int] = (255, 150, 80)  # Bright orange
    
    # Paths and trajectories
    PATH_REFERENCE: Tuple[int, int, int] = (80, 150, 255)  # Blue
    PATH_TRAVELED: Tuple[int, int, int] = (100, 200, 100)  # Green
    PATH_PREDICTED: Tuple[int, int, int] = (255, 200, 50)  # Gold
    PATH_PLANNED: Tuple[int, int, int] = (200, 100, 255)  # Purple
    
    # Algorithm visualization
    ASTAR_OPEN: Tuple[int, int, int] = (100, 180, 255)  # Light blue
    ASTAR_CLOSED: Tuple[int, int, int] = (60, 100, 150)  # Dark blue
    RRT_TREE: Tuple[int, int, int] = (150, 100, 200)  # Purple
    RRT_REWIRE: Tuple[int, int, int] = (255, 200, 100)  # Gold
    
    # Potential field
    POTENTIAL_LOW: Tuple[int, int, int] = (20, 80, 20)  # Dark green (valley)
    POTENTIAL_HIGH: Tuple[int, int, int] = (200, 50, 50)  # Red (peak)
    
    # Sensors
    LIDAR_RAY: Tuple[int, int, int] = (100, 255, 100, 80)  # Semi-transparent green
    LIDAR_HIT: Tuple[int, int, int] = (255, 100, 100)  # Red hit point
    
    # UI elements
    TEXT_PRIMARY: Tuple[int, int, int] = (220, 220, 230)  # Off-white
    TEXT_SECONDARY: Tuple[int, int, int] = (140, 140, 160)  # Gray
    TEXT_ACCENT: Tuple[int, int, int] = (100, 200, 255)  # Cyan
    PANEL_BG: Tuple[int, int, int] = (25, 25, 35)  # Panel background
    PANEL_BORDER: Tuple[int, int, int] = (60, 60, 80)  # Panel border
    
    # Goal marker
    GOAL: Tuple[int, int, int] = (50, 255, 100)  # Bright green
    GOAL_GLOW: Tuple[int, int, int] = (30, 150, 60)  # Green glow
    
    # Start marker
    START: Tuple[int, int, int] = (255, 150, 50)  # Orange
    
    # Status indicators
    SUCCESS: Tuple[int, int, int] = (50, 200, 100)  # Green
    WARNING: Tuple[int, int, int] = (255, 200, 50)  # Yellow
    ERROR: Tuple[int, int, int] = (255, 80, 80)  # Red
    
    # Forces (for APF visualization)
    FORCE_ATTRACTIVE: Tuple[int, int, int] = (100, 200, 255)  # Cyan
    FORCE_REPULSIVE: Tuple[int, int, int] = (255, 100, 100)  # Red
    FORCE_TOTAL: Tuple[int, int, int] = (255, 255, 100)  # Yellow


def lerp_color(c1: Tuple[int, int, int], 
               c2: Tuple[int, int, int], 
               t: float) -> Tuple[int, int, int]:
    """
    Linear interpolation between two colors.
    
    Args:
        c1: First color (RGB)
        c2: Second color (RGB)
        t: Interpolation factor (0-1)
        
    Returns:
        Interpolated color
    """
    t = max(0, min(1, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t)
    )


def color_with_alpha(color: Tuple[int, int, int], 
                    alpha: int) -> Tuple[int, int, int, int]:
    """Add alpha channel to color."""
    return (color[0], color[1], color[2], alpha)
