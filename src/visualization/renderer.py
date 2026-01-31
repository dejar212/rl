"""
Main rendering engine for robot simulation visualization.
Uses PyGame for real-time graphics.
"""

from __future__ import annotations
from typing import Tuple, Optional, List, Dict, Any
import math
import numpy as np

try:
    import pygame
    from pygame import gfxdraw
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

from .colors import Colors, lerp_color
from ..core.robot import Robot, RobotState
from ..core.environment import Environment, Obstacle, ObstacleType


class Renderer:
    """
    PyGame-based renderer for robot simulation.
    
    Provides:
    - World view with robot, obstacles, paths
    - Algorithm debugging overlays
    - Real-time animation
    """
    
    def __init__(self,
                 width: int = 1400,
                 height: int = 900,
                 world_width: float = 20.0,
                 world_height: float = 15.0,
                 fps: int = 60):
        """
        Initialize renderer.
        
        Args:
            width: Window width in pixels
            height: Window height in pixels
            world_width: World width in meters
            world_height: World height in meters
            fps: Target frames per second
        """
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for visualization")
        
        self.screen_width = width
        self.screen_height = height
        self.world_width = world_width
        self.world_height = world_height
        self.fps = fps
        
        # Leave space for dashboard on the right
        self.dashboard_width = 350
        self.view_width = width - self.dashboard_width
        self.view_height = height
        
        # Scale factors
        self.scale_x = self.view_width / world_width
        self.scale_y = self.view_height / world_height
        self.scale = min(self.scale_x, self.scale_y) * 0.9
        
        # Offset for centering
        self.offset_x = (self.view_width - world_width * self.scale) / 2
        self.offset_y = (self.view_height - world_height * self.scale) / 2
        
        # Colors
        self.colors = Colors()
        
        # PyGame initialization
        pygame.init()
        pygame.font.init()
        
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Mobile Robot Path Planning Simulator")
        
        self.clock = pygame.time.Clock()
        
        # Fonts
        self.font_large = pygame.font.SysFont('JetBrains Mono', 24, bold=True)
        self.font_medium = pygame.font.SysFont('JetBrains Mono', 16)
        self.font_small = pygame.font.SysFont('JetBrains Mono', 12)
        
        # Animation state
        self.frame_count = 0
        
        # Debug visualization layers
        self.show_grid = True
        self.show_lidar = True
        self.show_trajectory = True
        self.show_predicted = True
        self.show_algorithm_debug = True
        self.show_potential_field = False
        
        # Algorithm debug data
        self.algorithm_debug: Dict[str, Any] = {}
        
        # Potential field surface (cached)
        self._potential_surface: Optional[pygame.Surface] = None
    
    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to screen coordinates."""
        sx = int(self.offset_x + x * self.scale)
        sy = int(self.view_height - (self.offset_y + y * self.scale))  # Flip Y
        return (sx, sy)
    
    def screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        """Convert screen coordinates to world coordinates."""
        x = (sx - self.offset_x) / self.scale
        y = (self.view_height - sy - self.offset_y) / self.scale
        return (x, y)
    
    def draw_grid(self):
        """Draw background grid."""
        if not self.show_grid:
            return
        
        # Minor grid (1m)
        for x in range(int(self.world_width) + 1):
            start = self.world_to_screen(x, 0)
            end = self.world_to_screen(x, self.world_height)
            pygame.draw.line(self.screen, self.colors.GRID, start, end, 1)
        
        for y in range(int(self.world_height) + 1):
            start = self.world_to_screen(0, y)
            end = self.world_to_screen(self.world_width, y)
            pygame.draw.line(self.screen, self.colors.GRID, start, end, 1)
        
        # Major grid (5m)
        for x in range(0, int(self.world_width) + 1, 5):
            start = self.world_to_screen(x, 0)
            end = self.world_to_screen(x, self.world_height)
            pygame.draw.line(self.screen, self.colors.GRID_MAJOR, start, end, 2)
        
        for y in range(0, int(self.world_height) + 1, 5):
            start = self.world_to_screen(0, y)
            end = self.world_to_screen(self.world_width, y)
            pygame.draw.line(self.screen, self.colors.GRID_MAJOR, start, end, 2)
    
    def draw_obstacles(self, environment: Environment):
        """Draw all obstacles in environment."""
        # Draw static obstacles
        for obs in environment.static_obstacles:
            self._draw_obstacle(obs, dynamic=False)
        
        # Draw dynamic obstacles
        for obs in environment.dynamic_obstacles:
            self._draw_obstacle(obs, dynamic=True)
    
    def _draw_obstacle(self, obstacle: Obstacle, dynamic: bool = False):
        """Draw a single obstacle."""
        fill_color = self.colors.OBSTACLE_DYNAMIC if dynamic else self.colors.OBSTACLE_STATIC
        outline_color = self.colors.OBSTACLE_DYNAMIC_OUTLINE if dynamic else self.colors.OBSTACLE_STATIC_OUTLINE
        
        vertices = obstacle.get_world_vertices()
        if not vertices:
            return
        
        screen_vertices = [self.world_to_screen(v[0], v[1]) for v in vertices]
        
        # Fill
        if len(screen_vertices) >= 3:
            pygame.draw.polygon(self.screen, fill_color, screen_vertices)
            pygame.draw.polygon(self.screen, outline_color, screen_vertices, 2)
        
        # Add glow effect for dynamic obstacles
        if dynamic and obstacle.obstacle_type == ObstacleType.CIRCLE:
            pos = self.world_to_screen(*obstacle.position)
            radius = int(obstacle.radius * self.scale)
            # Glow
            glow_surface = pygame.Surface((radius*4, radius*4), pygame.SRCALPHA)
            pygame.draw.circle(glow_surface, (*outline_color, 50), (radius*2, radius*2), radius + 10)
            self.screen.blit(glow_surface, (pos[0] - radius*2, pos[1] - radius*2))
    
    def draw_robot(self, robot: Robot, show_sensors: bool = True):
        """Draw robot with orientation indicator."""
        state = robot.state
        pos = self.world_to_screen(state.x, state.y)
        
        # Robot body (triangle pointing in direction of motion)
        r = robot.params.radius * self.scale
        theta = state.theta
        
        # Triangle vertices
        front = (
            pos[0] + r * math.cos(theta),
            pos[1] - r * math.sin(theta)  # Screen Y is inverted
        )
        left = (
            pos[0] + r * 0.6 * math.cos(theta + 2.5),
            pos[1] - r * 0.6 * math.sin(theta + 2.5)
        )
        right = (
            pos[0] + r * 0.6 * math.cos(theta - 2.5),
            pos[1] - r * 0.6 * math.sin(theta - 2.5)
        )
        
        vertices = [(int(v[0]), int(v[1])) for v in [front, left, right]]
        
        # Body glow
        glow_surface = pygame.Surface((int(r*4), int(r*4)), pygame.SRCALPHA)
        pygame.draw.circle(glow_surface, (*self.colors.ROBOT_BODY, 30), (int(r*2), int(r*2)), int(r*1.5))
        self.screen.blit(glow_surface, (pos[0] - int(r*2), pos[1] - int(r*2)))
        
        # Robot body
        pygame.draw.polygon(self.screen, self.colors.ROBOT_BODY, vertices)
        pygame.draw.polygon(self.screen, self.colors.ROBOT_OUTLINE, vertices, 2)
        
        # Heading indicator line
        heading_end = (
            pos[0] + r * 1.5 * math.cos(theta),
            pos[1] - r * 1.5 * math.sin(theta)
        )
        pygame.draw.line(self.screen, self.colors.ROBOT_HEADING, 
                        pos, (int(heading_end[0]), int(heading_end[1])), 2)
        
        # Center point
        pygame.draw.circle(self.screen, self.colors.ROBOT_OUTLINE, pos, 3)
    
    def draw_lidar(self, robot: Robot, environment: Environment, 
                   num_rays: int = 16, max_range: float = 5.0):
        """Draw LIDAR sensor rays."""
        if not self.show_lidar:
            return
        
        state = robot.state
        origin = (state.x, state.y)
        
        for i in range(num_rays):
            angle = state.theta + (i / num_rays - 0.5) * 2 * math.pi
            dist, hit_point = environment.raycast(origin, angle, max_range)
            
            start = self.world_to_screen(*origin)
            
            if hit_point:
                end = self.world_to_screen(*hit_point)
                # Ray to obstacle
                pygame.draw.line(self.screen, (*self.colors.LIDAR_HIT, 60), start, end, 1)
                # Hit point
                pygame.draw.circle(self.screen, self.colors.LIDAR_HIT, end, 3)
            else:
                # Ray to max range
                end_x = origin[0] + max_range * math.cos(angle)
                end_y = origin[1] + max_range * math.sin(angle)
                end = self.world_to_screen(end_x, end_y)
                pygame.draw.line(self.screen, (100, 255, 100, 30), start, end, 1)
    
    def draw_trajectory(self, robot: Robot, max_points: int = 500):
        """Draw robot's traveled trajectory."""
        if not self.show_trajectory:
            return
        
        history = robot.state_history[-max_points:]
        if len(history) < 2:
            return
        
        points = [self.world_to_screen(s.x, s.y) for s in history]
        
        # Gradient color based on recency
        for i in range(len(points) - 1):
            alpha = int(50 + 150 * (i / len(points)))
            color = (*self.colors.PATH_TRAVELED[:3], alpha)
            
            # Create surface for alpha blending
            if i % 3 == 0:  # Draw every 3rd segment for performance
                pygame.draw.line(self.screen, self.colors.PATH_TRAVELED, 
                               points[i], points[i+1], 2)
    
    def draw_path(self, path: List[Tuple[float, float]], 
                  color: Tuple[int, int, int],
                  width: int = 2,
                  dashed: bool = False):
        """Draw a path on the screen."""
        if len(path) < 2:
            return
        
        points = [self.world_to_screen(p[0], p[1]) for p in path]
        
        if dashed:
            for i in range(0, len(points) - 1, 2):
                if i + 1 < len(points):
                    pygame.draw.line(self.screen, color, points[i], points[i+1], width)
        else:
            pygame.draw.lines(self.screen, color, False, points, width)
    
    def draw_predicted_trajectory(self, states: List[RobotState]):
        """Draw MPC predicted trajectory."""
        if not self.show_predicted or not states:
            return
        
        points = [self.world_to_screen(s.x, s.y) for s in states]
        
        if len(points) >= 2:
            pygame.draw.lines(self.screen, self.colors.PATH_PREDICTED, False, points, 3)
        
        # Draw orientation at each point
        for i, state in enumerate(states):
            if i % 3 == 0:  # Every 3rd point
                pos = self.world_to_screen(state.x, state.y)
                end_x = state.x + 0.3 * math.cos(state.theta)
                end_y = state.y + 0.3 * math.sin(state.theta)
                end = self.world_to_screen(end_x, end_y)
                pygame.draw.line(self.screen, self.colors.PATH_PREDICTED, pos, end, 2)
                pygame.draw.circle(self.screen, self.colors.PATH_PREDICTED, pos, 4)
    
    def draw_goal(self, goal: Tuple[float, float]):
        """Draw goal marker with pulsing effect."""
        pos = self.world_to_screen(goal[0], goal[1])
        
        # Pulsing animation
        pulse = 1.0 + 0.2 * math.sin(self.frame_count * 0.1)
        radius = int(15 * pulse)
        
        # Glow
        glow_surface = pygame.Surface((radius*4, radius*4), pygame.SRCALPHA)
        pygame.draw.circle(glow_surface, (*self.colors.GOAL_GLOW, 80), 
                          (radius*2, radius*2), radius + 5)
        self.screen.blit(glow_surface, (pos[0] - radius*2, pos[1] - radius*2))
        
        # Goal circle
        pygame.draw.circle(self.screen, self.colors.GOAL, pos, radius, 3)
        
        # Cross marker
        pygame.draw.line(self.screen, self.colors.GOAL, 
                        (pos[0] - radius, pos[1]), (pos[0] + radius, pos[1]), 2)
        pygame.draw.line(self.screen, self.colors.GOAL,
                        (pos[0], pos[1] - radius), (pos[0], pos[1] + radius), 2)
    
    def draw_start(self, start: Tuple[float, float]):
        """Draw start position marker."""
        pos = self.world_to_screen(start[0], start[1])
        
        # Diamond shape
        size = 12
        points = [
            (pos[0], pos[1] - size),
            (pos[0] + size, pos[1]),
            (pos[0], pos[1] + size),
            (pos[0] - size, pos[1])
        ]
        pygame.draw.polygon(self.screen, self.colors.START, points, 0)
        pygame.draw.polygon(self.screen, (255, 255, 255), points, 2)
    
    def draw_astar_debug(self, explored: List[Tuple[int, int]],
                         grid_resolution: float):
        """Draw A* explored nodes visualization."""
        if not self.show_algorithm_debug:
            return
        
        # Wave effect based on order of exploration
        for i, (gx, gy) in enumerate(explored[-500:]):  # Last 500 nodes
            wx = (gx + 0.5) * grid_resolution
            wy = (gy + 0.5) * grid_resolution
            pos = self.world_to_screen(wx, wy)
            
            # Color based on exploration order (wave effect)
            t = i / min(len(explored), 500)
            color = lerp_color(self.colors.ASTAR_CLOSED, self.colors.ASTAR_OPEN, t)
            
            size = int(grid_resolution * self.scale * 0.8)
            rect = pygame.Rect(pos[0] - size//2, pos[1] - size//2, size, size)
            pygame.draw.rect(self.screen, (*color, 150), rect)
    
    def draw_rrt_debug(self, tree_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]],
                       rewire_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = None):
        """Draw RRT/RRT* tree visualization."""
        if not self.show_algorithm_debug:
            return
        
        # Draw tree edges
        for edge in tree_edges[-2000:]:  # Limit for performance
            start = self.world_to_screen(edge[0][0], edge[0][1])
            end = self.world_to_screen(edge[1][0], edge[1][1])
            pygame.draw.line(self.screen, (*self.colors.RRT_TREE, 100), start, end, 1)
        
        # Draw rewired edges (highlighted)
        if rewire_edges:
            for edge in rewire_edges[-50:]:
                start = self.world_to_screen(edge[0][0], edge[0][1])
                end = self.world_to_screen(edge[1][0], edge[1][1])
                pygame.draw.line(self.screen, self.colors.RRT_REWIRE, start, end, 2)
    
    def draw_potential_field(self, potential: np.ndarray, resolution: float):
        """Draw potential field heatmap."""
        if not self.show_potential_field or potential is None:
            return
        
        # Create surface if needed
        h, w = potential.shape
        
        # Normalize potential
        p_min = potential.min()
        p_max = potential.max()
        if p_max - p_min < 1e-6:
            return
        
        normalized = (potential - p_min) / (p_max - p_min)
        
        # Create heatmap surface
        surface = pygame.Surface((self.view_width, self.view_height), pygame.SRCALPHA)
        
        cell_width = self.view_width / w
        cell_height = self.view_height / h
        
        for iy in range(h):
            for ix in range(w):
                val = normalized[iy, ix]
                color = lerp_color(self.colors.POTENTIAL_LOW, self.colors.POTENTIAL_HIGH, val)
                
                # Screen position (flip Y)
                sx = int(ix * cell_width)
                sy = int((h - 1 - iy) * cell_height)
                
                rect = pygame.Rect(sx, sy, int(cell_width) + 1, int(cell_height) + 1)
                pygame.draw.rect(surface, (*color, 100), rect)
        
        self.screen.blit(surface, (0, 0))
    
    def draw_forces(self, position: Tuple[float, float],
                   attractive: Tuple[float, float],
                   repulsive: Tuple[float, float],
                   total: Tuple[float, float],
                   scale: float = 0.5):
        """Draw force vectors for APF visualization."""
        if not self.show_algorithm_debug:
            return
        
        pos = self.world_to_screen(*position)
        
        def draw_arrow(start, force, color, width=2):
            if abs(force[0]) < 0.01 and abs(force[1]) < 0.01:
                return
            fx, fy = force[0] * scale * self.scale, -force[1] * scale * self.scale
            end = (int(start[0] + fx), int(start[1] + fy))
            pygame.draw.line(self.screen, color, start, end, width)
            # Arrow head
            angle = math.atan2(-fy, fx)
            head_size = 8
            pygame.draw.line(self.screen, color, end,
                           (int(end[0] - head_size * math.cos(angle - 0.5)),
                            int(end[1] + head_size * math.sin(angle - 0.5))), width)
            pygame.draw.line(self.screen, color, end,
                           (int(end[0] - head_size * math.cos(angle + 0.5)),
                            int(end[1] + head_size * math.sin(angle + 0.5))), width)
        
        draw_arrow(pos, attractive, self.colors.FORCE_ATTRACTIVE, 2)
        draw_arrow(pos, repulsive, self.colors.FORCE_REPULSIVE, 2)
        draw_arrow(pos, total, self.colors.FORCE_TOTAL, 3)
    
    def clear(self):
        """Clear screen with background color."""
        self.screen.fill(self.colors.BACKGROUND)
    
    def update(self):
        """Update display and handle frame timing."""
        pygame.display.flip()
        self.clock.tick(self.fps)
        self.frame_count += 1
    
    def handle_events(self) -> bool:
        """
        Handle PyGame events.
        
        Returns:
            False if window should close, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_g:
                    self.show_grid = not self.show_grid
                elif event.key == pygame.K_l:
                    self.show_lidar = not self.show_lidar
                elif event.key == pygame.K_t:
                    self.show_trajectory = not self.show_trajectory
                elif event.key == pygame.K_p:
                    self.show_predicted = not self.show_predicted
                elif event.key == pygame.K_d:
                    self.show_algorithm_debug = not self.show_algorithm_debug
                elif event.key == pygame.K_h:
                    self.show_potential_field = not self.show_potential_field
        
        return True
    
    def quit(self):
        """Clean up PyGame resources."""
        pygame.quit()
