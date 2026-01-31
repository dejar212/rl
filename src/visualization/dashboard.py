"""
Real-time dashboard for displaying metrics and graphs.
Shows control signals, errors, and algorithm performance.
"""

from __future__ import annotations
from typing import Tuple, List, Optional, Dict, Any
from collections import deque
import math

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

from .colors import Colors


class Dashboard:
    """
    Real-time dashboard panel for simulation metrics.
    
    Displays:
    - Position/angle errors
    - Control signals (v, ω)
    - Algorithm performance metrics
    - System status
    """
    
    def __init__(self, 
                 screen: pygame.Surface,
                 x: int, y: int,
                 width: int, height: int):
        """
        Initialize dashboard.
        
        Args:
            screen: PyGame screen to draw on
            x, y: Top-left corner position
            width, height: Dashboard dimensions
        """
        self.screen = screen
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        
        self.colors = Colors()
        
        # Fonts
        self.font_title = pygame.font.SysFont('JetBrains Mono', 16, bold=True)
        self.font_label = pygame.font.SysFont('JetBrains Mono', 12)
        self.font_value = pygame.font.SysFont('JetBrains Mono', 14)
        
        # Data history for plots (circular buffers)
        self.history_length = 200
        self.time_history: deque[float] = deque(maxlen=self.history_length)
        self.v_history: deque[float] = deque(maxlen=self.history_length)
        self.omega_history: deque[float] = deque(maxlen=self.history_length)
        self.pos_error_history: deque[float] = deque(maxlen=self.history_length)
        self.angle_error_history: deque[float] = deque(maxlen=self.history_length)
        
        # Current values
        self.current_time = 0.0
        self.current_v = 0.0
        self.current_omega = 0.0
        self.position_error = 0.0
        self.angle_error = 0.0
        
        # Algorithm info
        self.algorithm_name = "None"
        self.computation_time = 0.0
        self.path_length = 0.0
        self.nodes_explored = 0
        
        # Robot state
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        
        # Goal
        self.goal_x = 0.0
        self.goal_y = 0.0
        
        # Status
        self.status = "Idle"
        self.status_color = self.colors.TEXT_SECONDARY
    
    def update(self, 
               time: float,
               v: float, omega: float,
               pos_error: float, angle_error: float,
               robot_state: Tuple[float, float, float],
               goal: Tuple[float, float]):
        """
        Update dashboard with new data.
        
        Args:
            time: Current simulation time
            v: Linear velocity
            omega: Angular velocity
            pos_error: Position error to goal
            angle_error: Heading error
            robot_state: (x, y, theta)
            goal: (x, y) goal position
        """
        self.current_time = time
        self.current_v = v
        self.current_omega = omega
        self.position_error = pos_error
        self.angle_error = angle_error
        
        self.robot_x, self.robot_y, self.robot_theta = robot_state
        self.goal_x, self.goal_y = goal
        
        # Add to history
        self.time_history.append(time)
        self.v_history.append(v)
        self.omega_history.append(omega)
        self.pos_error_history.append(pos_error)
        self.angle_error_history.append(angle_error)
    
    def set_algorithm_info(self,
                          name: str,
                          computation_time: float = 0.0,
                          path_length: float = 0.0,
                          nodes_explored: int = 0):
        """Update algorithm information."""
        self.algorithm_name = name
        self.computation_time = computation_time
        self.path_length = path_length
        self.nodes_explored = nodes_explored
    
    def set_status(self, status: str, status_type: str = "info"):
        """
        Set status message.
        
        Args:
            status: Status text
            status_type: "info", "success", "warning", or "error"
        """
        self.status = status
        if status_type == "success":
            self.status_color = self.colors.SUCCESS
        elif status_type == "warning":
            self.status_color = self.colors.WARNING
        elif status_type == "error":
            self.status_color = self.colors.ERROR
        else:
            self.status_color = self.colors.TEXT_ACCENT
    
    def draw(self):
        """Draw the complete dashboard."""
        # Background panel
        panel_rect = pygame.Rect(self.x, self.y, self.width, self.height)
        pygame.draw.rect(self.screen, self.colors.PANEL_BG, panel_rect)
        pygame.draw.rect(self.screen, self.colors.PANEL_BORDER, panel_rect, 2)
        
        y_offset = self.y + 10
        
        # Title
        title = self.font_title.render("CONTROL DASHBOARD", True, self.colors.TEXT_ACCENT)
        self.screen.blit(title, (self.x + 10, y_offset))
        y_offset += 30
        
        # Separator
        pygame.draw.line(self.screen, self.colors.PANEL_BORDER,
                        (self.x + 10, y_offset), (self.x + self.width - 10, y_offset), 1)
        y_offset += 15
        
        # Status
        status_text = self.font_label.render(f"Status: ", True, self.colors.TEXT_SECONDARY)
        self.screen.blit(status_text, (self.x + 10, y_offset))
        status_value = self.font_value.render(self.status, True, self.status_color)
        self.screen.blit(status_value, (self.x + 70, y_offset))
        y_offset += 25
        
        # Algorithm info section
        y_offset = self._draw_section(y_offset, "ALGORITHM", [
            ("Planner", self.algorithm_name),
            ("Compute Time", f"{self.computation_time*1000:.2f} ms"),
            ("Path Length", f"{self.path_length:.2f} m"),
            ("Nodes", str(self.nodes_explored))
        ])
        
        # Robot state section
        y_offset = self._draw_section(y_offset, "ROBOT STATE", [
            ("Position", f"({self.robot_x:.2f}, {self.robot_y:.2f})"),
            ("Heading", f"{math.degrees(self.robot_theta):.1f}°"),
            ("Goal", f"({self.goal_x:.2f}, {self.goal_y:.2f})"),
            ("Time", f"{self.current_time:.2f} s")
        ])
        
        # Errors section
        y_offset = self._draw_section(y_offset, "TRACKING ERROR", [
            ("Position Error", f"{self.position_error:.3f} m"),
            ("Angle Error", f"{math.degrees(self.angle_error):.1f}°")
        ])
        
        # Control signals section with gauges
        y_offset += 5
        section_title = self.font_title.render("CONTROL SIGNALS", True, self.colors.TEXT_PRIMARY)
        self.screen.blit(section_title, (self.x + 10, y_offset))
        y_offset += 25
        
        # Velocity gauge
        y_offset = self._draw_gauge(y_offset, "Linear Vel (v)", 
                                   self.current_v, 0, 1.5, "m/s",
                                   self.colors.PATH_TRAVELED)
        
        # Angular velocity gauge  
        y_offset = self._draw_gauge(y_offset, "Angular Vel (ω)",
                                   self.current_omega, -math.pi/2, math.pi/2, "rad/s",
                                   self.colors.PATH_PREDICTED)
        
        # Plots
        y_offset += 15
        
        # Control signals plot
        y_offset = self._draw_plot(y_offset, "Control History",
                                   [("v", self.v_history, self.colors.PATH_TRAVELED, 1.5),
                                    ("ω", self.omega_history, self.colors.PATH_PREDICTED, math.pi/2)],
                                   height=80)
        
        # Error plot
        y_offset = self._draw_plot(y_offset, "Error History",
                                   [("pos", self.pos_error_history, self.colors.ERROR, None),
                                    ("ang", self.angle_error_history, self.colors.WARNING, math.pi)],
                                   height=80)
        
        # Keyboard shortcuts
        y_offset = self.y + self.height - 120
        pygame.draw.line(self.screen, self.colors.PANEL_BORDER,
                        (self.x + 10, y_offset), (self.x + self.width - 10, y_offset), 1)
        y_offset += 10
        
        shortcuts = [
            ("G", "Toggle Grid"),
            ("L", "Toggle LIDAR"),
            ("T", "Toggle Trail"),
            ("P", "Toggle Predict"),
            ("D", "Toggle Debug"),
            ("H", "Toggle Heatmap"),
            ("ESC", "Exit")
        ]
        
        for i, (key, desc) in enumerate(shortcuts):
            if i % 2 == 0:
                x_pos = self.x + 10
            else:
                x_pos = self.x + self.width // 2
                
            key_text = self.font_label.render(f"[{key}]", True, self.colors.TEXT_ACCENT)
            desc_text = self.font_label.render(f" {desc}", True, self.colors.TEXT_SECONDARY)
            self.screen.blit(key_text, (x_pos, y_offset + (i // 2) * 15))
            self.screen.blit(desc_text, (x_pos + key_text.get_width(), y_offset + (i // 2) * 15))
    
    def _draw_section(self, y: int, title: str, 
                     items: List[Tuple[str, str]]) -> int:
        """Draw a labeled section with key-value pairs."""
        section_title = self.font_title.render(title, True, self.colors.TEXT_PRIMARY)
        self.screen.blit(section_title, (self.x + 10, y))
        y += 22
        
        for label, value in items:
            label_text = self.font_label.render(f"{label}:", True, self.colors.TEXT_SECONDARY)
            value_text = self.font_value.render(value, True, self.colors.TEXT_PRIMARY)
            self.screen.blit(label_text, (self.x + 15, y))
            self.screen.blit(value_text, (self.x + 120, y))
            y += 18
        
        y += 10
        return y
    
    def _draw_gauge(self, y: int, label: str, 
                   value: float, min_val: float, max_val: float,
                   unit: str, color: Tuple[int, int, int]) -> int:
        """Draw a horizontal gauge bar."""
        # Label
        label_text = self.font_label.render(label, True, self.colors.TEXT_SECONDARY)
        self.screen.blit(label_text, (self.x + 15, y))
        
        # Value
        value_str = f"{value:+.3f} {unit}"
        value_text = self.font_value.render(value_str, True, self.colors.TEXT_PRIMARY)
        self.screen.blit(value_text, (self.x + self.width - 100, y))
        y += 18
        
        # Gauge bar
        bar_x = self.x + 15
        bar_width = self.width - 30
        bar_height = 8
        
        # Background
        bg_rect = pygame.Rect(bar_x, y, bar_width, bar_height)
        pygame.draw.rect(self.screen, self.colors.PANEL_BORDER, bg_rect)
        
        # Fill
        if max_val != min_val:
            # Normalize to 0-1
            normalized = (value - min_val) / (max_val - min_val)
            normalized = max(0, min(1, normalized))
            
            # For bipolar values (like omega), center at 0.5
            if min_val < 0:
                center = -min_val / (max_val - min_val)
                if value >= 0:
                    fill_start = int(bar_x + center * bar_width)
                    fill_width = int((normalized - center) * bar_width)
                else:
                    fill_width = int((center - normalized) * bar_width)
                    fill_start = int(bar_x + normalized * bar_width)
            else:
                fill_start = bar_x
                fill_width = int(normalized * bar_width)
            
            fill_rect = pygame.Rect(fill_start, y, fill_width, bar_height)
            pygame.draw.rect(self.screen, color, fill_rect)
        
        # Border
        pygame.draw.rect(self.screen, self.colors.TEXT_SECONDARY, bg_rect, 1)
        
        return y + bar_height + 10
    
    def _draw_plot(self, y: int, title: str,
                  data: List[Tuple[str, deque, Tuple[int, int, int], Optional[float]]],
                  height: int = 60) -> int:
        """Draw a mini time-series plot."""
        # Title
        title_text = self.font_label.render(title, True, self.colors.TEXT_SECONDARY)
        self.screen.blit(title_text, (self.x + 15, y))
        y += 18
        
        plot_x = self.x + 15
        plot_width = self.width - 30
        
        # Background
        plot_rect = pygame.Rect(plot_x, y, plot_width, height)
        pygame.draw.rect(self.screen, (30, 30, 40), plot_rect)
        
        # Grid lines
        for i in range(1, 4):
            gy = y + i * height // 4
            pygame.draw.line(self.screen, self.colors.GRID,
                           (plot_x, gy), (plot_x + plot_width, gy), 1)
        
        # Zero line (if applicable)
        pygame.draw.line(self.screen, self.colors.GRID_MAJOR,
                        (plot_x, y + height // 2), (plot_x + plot_width, y + height // 2), 1)
        
        # Draw each data series
        for name, values, color, max_abs in data:
            if len(values) < 2:
                continue
            
            # Auto-scale if max_abs not provided
            if max_abs is None:
                max_abs = max(abs(v) for v in values) if values else 1.0
                max_abs = max(max_abs, 0.1)  # Avoid division by zero
            
            points = []
            for i, v in enumerate(values):
                px = plot_x + (i / self.history_length) * plot_width
                # Normalize to -1 to 1 then to screen
                normalized = v / max_abs
                normalized = max(-1, min(1, normalized))
                py = y + height // 2 - normalized * (height // 2 - 5)
                points.append((int(px), int(py)))
            
            if len(points) >= 2:
                pygame.draw.lines(self.screen, color, False, points, 1)
        
        # Border
        pygame.draw.rect(self.screen, self.colors.PANEL_BORDER, plot_rect, 1)
        
        # Legend
        legend_x = plot_x + 5
        for name, _, color, _ in data:
            pygame.draw.line(self.screen, color, 
                           (legend_x, y + 8), (legend_x + 15, y + 8), 2)
            name_text = self.font_label.render(name, True, color)
            self.screen.blit(name_text, (legend_x + 20, y + 2))
            legend_x += 60
        
        return y + height + 15
    
    def clear_history(self):
        """Clear all history data."""
        self.time_history.clear()
        self.v_history.clear()
        self.omega_history.clear()
        self.pos_error_history.clear()
        self.angle_error_history.clear()
