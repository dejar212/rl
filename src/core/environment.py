"""
Environment model with static and dynamic obstacles.
Provides collision checking and distance computations.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional, Callable
from enum import Enum
import numpy as np
import math

from .utils import euclidean_distance, bresenham_line


class ObstacleType(Enum):
    """Types of obstacles."""
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    POLYGON = "polygon"


@dataclass
class Obstacle:
    """
    Static obstacle representation.
    
    Supports circular, rectangular, and polygonal shapes.
    """
    obstacle_type: ObstacleType
    position: Tuple[float, float]  # Center position (x, y)
    
    # For circular obstacles
    radius: float = 0.5
    
    # For rectangular obstacles
    width: float = 1.0
    height: float = 1.0
    rotation: float = 0.0  # Rotation angle in radians
    
    # For polygonal obstacles (vertices in local frame)
    vertices: list[Tuple[float, float]] = field(default_factory=list)
    
    def contains_point(self, point: Tuple[float, float]) -> bool:
        """Check if point is inside obstacle."""
        if self.obstacle_type == ObstacleType.CIRCLE:
            return euclidean_distance(point, self.position) <= self.radius
        
        elif self.obstacle_type == ObstacleType.RECTANGLE:
            # Transform point to obstacle local frame
            dx = point[0] - self.position[0]
            dy = point[1] - self.position[1]
            cos_r = math.cos(-self.rotation)
            sin_r = math.sin(-self.rotation)
            local_x = dx * cos_r - dy * sin_r
            local_y = dx * sin_r + dy * cos_r
            
            return (abs(local_x) <= self.width / 2 and 
                    abs(local_y) <= self.height / 2)
        
        elif self.obstacle_type == ObstacleType.POLYGON:
            return self._point_in_polygon(point)
        
        return False
    
    def distance_to_point(self, point: Tuple[float, float]) -> float:
        """
        Compute signed distance from point to obstacle boundary.
        Negative values indicate point is inside obstacle.
        """
        if self.obstacle_type == ObstacleType.CIRCLE:
            return euclidean_distance(point, self.position) - self.radius
        
        elif self.obstacle_type == ObstacleType.RECTANGLE:
            # Transform to local frame
            dx = point[0] - self.position[0]
            dy = point[1] - self.position[1]
            cos_r = math.cos(-self.rotation)
            sin_r = math.sin(-self.rotation)
            local_x = dx * cos_r - dy * sin_r
            local_y = dx * sin_r + dy * cos_r
            
            # Distance to rectangle boundary
            half_w, half_h = self.width / 2, self.height / 2
            dx_edge = abs(local_x) - half_w
            dy_edge = abs(local_y) - half_h
            
            if dx_edge > 0 and dy_edge > 0:
                return math.sqrt(dx_edge**2 + dy_edge**2)
            return max(dx_edge, dy_edge)
        
        elif self.obstacle_type == ObstacleType.POLYGON:
            return self._distance_to_polygon(point)
        
        return float('inf')
    
    def _point_in_polygon(self, point: Tuple[float, float]) -> bool:
        """Ray casting algorithm for polygon containment."""
        if len(self.vertices) < 3:
            return False
        
        # Transform point to local frame
        px = point[0] - self.position[0]
        py = point[1] - self.position[1]
        
        n = len(self.vertices)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = self.vertices[i]
            xj, yj = self.vertices[j]
            
            if ((yi > py) != (yj > py) and 
                px < (xj - xi) * (py - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        
        return inside
    
    def _distance_to_polygon(self, point: Tuple[float, float]) -> float:
        """Compute distance to polygon boundary."""
        if len(self.vertices) < 3:
            return float('inf')
        
        # Transform point to local frame
        px = point[0] - self.position[0]
        py = point[1] - self.position[1]
        
        min_dist = float('inf')
        n = len(self.vertices)
        
        for i in range(n):
            j = (i + 1) % n
            dist = self._point_to_segment_distance(
                (px, py), self.vertices[i], self.vertices[j]
            )
            min_dist = min(min_dist, dist)
        
        if self._point_in_polygon(point):
            return -min_dist
        return min_dist
    
    @staticmethod
    def _point_to_segment_distance(point: Tuple[float, float],
                                   seg_start: Tuple[float, float],
                                   seg_end: Tuple[float, float]) -> float:
        """Compute distance from point to line segment."""
        px, py = point
        x1, y1 = seg_start
        x2, y2 = seg_end
        
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            return euclidean_distance(point, seg_start)
        
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx**2 + dy**2)))
        
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        
        return euclidean_distance(point, (proj_x, proj_y))
    
    def get_world_vertices(self) -> list[Tuple[float, float]]:
        """Get obstacle vertices in world coordinates."""
        if self.obstacle_type == ObstacleType.CIRCLE:
            # Approximate circle with polygon for visualization
            num_points = 32
            vertices = []
            for i in range(num_points):
                angle = 2 * math.pi * i / num_points
                x = self.position[0] + self.radius * math.cos(angle)
                y = self.position[1] + self.radius * math.sin(angle)
                vertices.append((x, y))
            return vertices
        
        elif self.obstacle_type == ObstacleType.RECTANGLE:
            half_w, half_h = self.width / 2, self.height / 2
            local_vertices = [
                (-half_w, -half_h),
                (half_w, -half_h),
                (half_w, half_h),
                (-half_w, half_h)
            ]
            
            # Transform to world frame
            cos_r = math.cos(self.rotation)
            sin_r = math.sin(self.rotation)
            world_vertices = []
            for lx, ly in local_vertices:
                wx = self.position[0] + lx * cos_r - ly * sin_r
                wy = self.position[1] + lx * sin_r + ly * cos_r
                world_vertices.append((wx, wy))
            return world_vertices
        
        elif self.obstacle_type == ObstacleType.POLYGON:
            return [(v[0] + self.position[0], v[1] + self.position[1]) 
                    for v in self.vertices]
        
        return []


@dataclass
class DynamicObstacle(Obstacle):
    """
    Dynamic obstacle with time-varying position.
    
    Supports various motion patterns: linear, circular, sinusoidal.
    """
    # Motion parameters
    velocity: Tuple[float, float] = (0.0, 0.0)  # Linear velocity (vx, vy)
    initial_position: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    
    # For circular motion
    orbit_center: Tuple[float, float] = (0.0, 0.0)
    orbit_radius: float = 0.0
    orbit_speed: float = 0.0  # rad/s
    orbit_phase: float = 0.0  # Initial phase
    
    # Custom motion function
    motion_func: Optional[Callable[[float], Tuple[float, float]]] = None
    
    def __post_init__(self):
        """Initialize initial position if not set."""
        if self.initial_position == (0.0, 0.0):
            self.initial_position = self.position
    
    def update(self, time: float):
        """
        Update obstacle position based on time.
        
        Args:
            time: Current simulation time [s]
        """
        if self.motion_func is not None:
            self.position = self.motion_func(time)
        
        elif self.orbit_radius > 0:
            # Circular motion
            angle = self.orbit_phase + self.orbit_speed * time
            self.position = (
                self.orbit_center[0] + self.orbit_radius * math.cos(angle),
                self.orbit_center[1] + self.orbit_radius * math.sin(angle)
            )
        
        else:
            # Linear motion
            self.position = (
                self.initial_position[0] + self.velocity[0] * time,
                self.initial_position[1] + self.velocity[1] * time
            )
    
    def predict_position(self, time: float) -> Tuple[float, float]:
        """Predict position at future time without modifying state."""
        if self.motion_func is not None:
            return self.motion_func(time)
        
        elif self.orbit_radius > 0:
            angle = self.orbit_phase + self.orbit_speed * time
            return (
                self.orbit_center[0] + self.orbit_radius * math.cos(angle),
                self.orbit_center[1] + self.orbit_radius * math.sin(angle)
            )
        
        else:
            return (
                self.initial_position[0] + self.velocity[0] * time,
                self.initial_position[1] + self.velocity[1] * time
            )


class Environment:
    """
    Complete environment model with obstacles and boundary.
    
    Provides collision checking, distance queries, and grid-based representation.
    """
    
    def __init__(self, 
                 width: float = 20.0, 
                 height: float = 20.0,
                 grid_resolution: float = 0.1):
        """
        Initialize environment.
        
        Args:
            width: Environment width [m]
            height: Environment height [m]
            grid_resolution: Grid cell size for discrete planning [m]
        """
        self.width = width
        self.height = height
        self.grid_resolution = grid_resolution
        
        # Obstacle storage
        self.static_obstacles: list[Obstacle] = []
        self.dynamic_obstacles: list[DynamicObstacle] = []
        
        # Grid representation (lazy initialization)
        self._grid: Optional[np.ndarray] = None
        self._grid_dirty = True
        
        # Current simulation time
        self.current_time: float = 0.0
    
    @property
    def grid_width(self) -> int:
        """Number of grid cells in X direction."""
        return int(self.width / self.grid_resolution)
    
    @property
    def grid_height(self) -> int:
        """Number of grid cells in Y direction."""
        return int(self.height / self.grid_resolution)
    
    def add_obstacle(self, obstacle: Obstacle | DynamicObstacle):
        """Add obstacle to environment."""
        if isinstance(obstacle, DynamicObstacle):
            self.dynamic_obstacles.append(obstacle)
        else:
            self.static_obstacles.append(obstacle)
        self._grid_dirty = True
    
    def clear_obstacles(self):
        """Remove all obstacles."""
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()
        self._grid_dirty = True
    
    def update(self, time: float):
        """
        Update environment state (dynamic obstacles).
        
        Args:
            time: Current simulation time [s]
        """
        self.current_time = time
        for obs in self.dynamic_obstacles:
            obs.update(time)
    
    def get_all_obstacles(self) -> list[Obstacle]:
        """Get list of all obstacles (static + dynamic)."""
        return self.static_obstacles + self.dynamic_obstacles
    
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        gx = int(x / self.grid_resolution)
        gy = int(y / self.grid_resolution)
        return (gx, gy)
    
    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices to world coordinates (cell center)."""
        x = (gx + 0.5) * self.grid_resolution
        y = (gy + 0.5) * self.grid_resolution
        return (x, y)
    
    def is_in_bounds(self, x: float, y: float) -> bool:
        """Check if point is within environment bounds."""
        return 0 <= x <= self.width and 0 <= y <= self.height
    
    def is_grid_in_bounds(self, gx: int, gy: int) -> bool:
        """Check if grid cell is within bounds."""
        return 0 <= gx < self.grid_width and 0 <= gy < self.grid_height
    
    def check_collision(self, 
                       x: float, y: float, 
                       robot_radius: float = 0.0) -> bool:
        """
        Check if position collides with any obstacle.
        
        Args:
            x, y: Position to check
            robot_radius: Robot radius for collision checking
            
        Returns:
            True if collision detected
        """
        if not self.is_in_bounds(x, y):
            return True
        
        for obs in self.get_all_obstacles():
            if obs.distance_to_point((x, y)) <= robot_radius:
                return True
        
        return False
    
    def check_path_collision(self,
                            start: Tuple[float, float],
                            end: Tuple[float, float],
                            robot_radius: float = 0.0,
                            resolution: float = 0.05) -> bool:
        """
        Check if straight-line path collides with obstacles.
        
        Args:
            start: Start position (x, y)
            end: End position (x, y)
            robot_radius: Robot radius
            resolution: Checking resolution [m]
            
        Returns:
            True if collision detected along path
        """
        dist = euclidean_distance(start, end)
        if dist < 1e-6:
            return self.check_collision(start[0], start[1], robot_radius)
        
        num_checks = int(dist / resolution) + 1
        for i in range(num_checks + 1):
            t = i / num_checks
            x = start[0] + t * (end[0] - start[0])
            y = start[1] + t * (end[1] - start[1])
            if self.check_collision(x, y, robot_radius):
                return True
        
        return False
    
    def get_distance_to_obstacles(self, x: float, y: float) -> float:
        """
        Get minimum distance from point to any obstacle.
        
        Args:
            x, y: Query position
            
        Returns:
            Minimum distance (negative if inside obstacle)
        """
        min_dist = float('inf')
        
        # Distance to boundaries
        boundary_dist = min(x, y, self.width - x, self.height - y)
        min_dist = min(min_dist, boundary_dist)
        
        # Distance to obstacles
        for obs in self.get_all_obstacles():
            dist = obs.distance_to_point((x, y))
            min_dist = min(min_dist, dist)
        
        return min_dist
    
    def get_occupancy_grid(self, robot_radius: float = 0.0) -> np.ndarray:
        """
        Generate occupancy grid representation.
        
        Args:
            robot_radius: Robot radius for inflation
            
        Returns:
            2D numpy array where 1 = occupied, 0 = free
        """
        if not self._grid_dirty and self._grid is not None:
            return self._grid
        
        grid = np.zeros((self.grid_height, self.grid_width), dtype=np.uint8)
        
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                wx, wy = self.grid_to_world(gx, gy)
                if self.check_collision(wx, wy, robot_radius):
                    grid[gy, gx] = 1
        
        self._grid = grid
        self._grid_dirty = False
        return grid
    
    def get_cost_map(self, 
                    robot_radius: float = 0.0,
                    inflation_radius: float = 1.0) -> np.ndarray:
        """
        Generate cost map with distance-based inflation.
        
        Args:
            robot_radius: Robot radius
            inflation_radius: Additional inflation for cost gradient
            
        Returns:
            2D numpy array with cost values (higher near obstacles)
        """
        cost_map = np.zeros((self.grid_height, self.grid_width))
        
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                wx, wy = self.grid_to_world(gx, gy)
                dist = self.get_distance_to_obstacles(wx, wy)
                
                if dist <= robot_radius:
                    cost_map[gy, gx] = float('inf')
                elif dist < robot_radius + inflation_radius:
                    # Exponential cost falloff
                    normalized_dist = (dist - robot_radius) / inflation_radius
                    cost_map[gy, gx] = 100 * math.exp(-3 * normalized_dist)
        
        return cost_map
    
    def raycast(self, 
               origin: Tuple[float, float],
               direction: float,
               max_range: float = 10.0,
               resolution: float = 0.05) -> Tuple[float, Optional[Tuple[float, float]]]:
        """
        Cast ray and find first obstacle intersection.
        
        Args:
            origin: Ray origin (x, y)
            direction: Ray direction [rad]
            max_range: Maximum ray length [m]
            resolution: Sampling resolution [m]
            
        Returns:
            (distance, hit_point) - hit_point is None if no obstacle hit
        """
        dx = math.cos(direction)
        dy = math.sin(direction)
        
        num_samples = int(max_range / resolution) + 1
        
        for i in range(num_samples):
            dist = i * resolution
            x = origin[0] + dist * dx
            y = origin[1] + dist * dy
            
            if not self.is_in_bounds(x, y):
                return (dist, (x, y))
            
            if self.check_collision(x, y, 0):
                return (dist, (x, y))
        
        return (max_range, None)
    
    def get_lidar_scan(self,
                      position: Tuple[float, float],
                      orientation: float,
                      num_rays: int = 36,
                      max_range: float = 5.0,
                      fov: float = 2 * np.pi) -> list[float]:
        """
        Simulate LIDAR scan from given position.
        
        Args:
            position: Sensor position (x, y)
            orientation: Sensor orientation [rad]
            num_rays: Number of rays
            max_range: Maximum range [m]
            fov: Field of view [rad]
            
        Returns:
            List of distances for each ray
        """
        distances = []
        angle_start = orientation - fov / 2
        angle_step = fov / max(num_rays - 1, 1)
        
        for i in range(num_rays):
            angle = angle_start + i * angle_step
            dist, _ = self.raycast(position, angle, max_range)
            distances.append(dist)
        
        return distances


# Factory functions for common obstacles

def create_circle_obstacle(x: float, y: float, radius: float) -> Obstacle:
    """Create a circular obstacle."""
    return Obstacle(
        obstacle_type=ObstacleType.CIRCLE,
        position=(x, y),
        radius=radius
    )


def create_rectangle_obstacle(x: float, y: float, 
                             width: float, height: float,
                             rotation: float = 0.0) -> Obstacle:
    """Create a rectangular obstacle."""
    return Obstacle(
        obstacle_type=ObstacleType.RECTANGLE,
        position=(x, y),
        width=width,
        height=height,
        rotation=rotation
    )


def create_wall(x1: float, y1: float, 
               x2: float, y2: float,
               thickness: float = 0.2) -> Obstacle:
    """Create a wall (thin rectangle) from two endpoints."""
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    length = euclidean_distance((x1, y1), (x2, y2))
    angle = math.atan2(y2 - y1, x2 - x1)
    
    return Obstacle(
        obstacle_type=ObstacleType.RECTANGLE,
        position=(cx, cy),
        width=length,
        height=thickness,
        rotation=angle
    )


def create_moving_obstacle(x: float, y: float,
                          radius: float,
                          vx: float, vy: float) -> DynamicObstacle:
    """Create a linearly moving circular obstacle."""
    return DynamicObstacle(
        obstacle_type=ObstacleType.CIRCLE,
        position=(x, y),
        radius=radius,
        initial_position=(x, y),
        velocity=(vx, vy)
    )


def create_orbiting_obstacle(center_x: float, center_y: float,
                            orbit_radius: float,
                            obstacle_radius: float,
                            angular_speed: float,
                            initial_phase: float = 0.0) -> DynamicObstacle:
    """Create a circularly orbiting obstacle."""
    initial_x = center_x + orbit_radius * math.cos(initial_phase)
    initial_y = center_y + orbit_radius * math.sin(initial_phase)
    
    return DynamicObstacle(
        obstacle_type=ObstacleType.CIRCLE,
        position=(initial_x, initial_y),
        radius=obstacle_radius,
        initial_position=(initial_x, initial_y),
        orbit_center=(center_x, center_y),
        orbit_radius=orbit_radius,
        orbit_speed=angular_speed,
        orbit_phase=initial_phase
    )
