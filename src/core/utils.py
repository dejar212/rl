"""
Utility functions for the robot control system.
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Sequence
import math


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-π, π] range.
    
    Args:
        angle: Angle in radians
        
    Returns:
        Normalized angle in [-π, π]
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance between two 2D points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Distance between points
    """
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> list[Tuple[int, int]]:
    """
    Bresenham's line algorithm for grid-based collision checking.
    
    Args:
        x0, y0: Start point (grid coordinates)
        x1, y1: End point (grid coordinates)
        
    Returns:
        List of grid cells along the line
    """
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    
    if dx > dy:
        err = dx / 2.0
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    
    points.append((x, y))
    return points


def angle_to_target(current_pos: Tuple[float, float], target_pos: Tuple[float, float]) -> float:
    """
    Calculate angle from current position to target.
    
    Args:
        current_pos: Current (x, y) position
        target_pos: Target (x, y) position
        
    Returns:
        Angle in radians from current to target
    """
    dx = target_pos[0] - current_pos[0]
    dy = target_pos[1] - current_pos[1]
    return math.atan2(dy, dx)


def interpolate_path(path: Sequence[Tuple[float, float]], 
                     num_points: int) -> list[Tuple[float, float]]:
    """
    Interpolate a path to have a specified number of points.
    
    Args:
        path: Original path as sequence of (x, y) points
        num_points: Desired number of points
        
    Returns:
        Interpolated path
    """
    if len(path) < 2:
        return list(path)
    
    # Calculate cumulative distances
    distances = [0.0]
    for i in range(1, len(path)):
        d = euclidean_distance(path[i-1], path[i])
        distances.append(distances[-1] + d)
    
    total_length = distances[-1]
    if total_length < 1e-6:
        return [path[0]] * num_points
    
    # Generate evenly spaced points
    result = []
    for i in range(num_points):
        target_dist = (i / (num_points - 1)) * total_length if num_points > 1 else 0
        
        # Find segment containing this distance
        for j in range(1, len(distances)):
            if distances[j] >= target_dist:
                # Interpolate between path[j-1] and path[j]
                segment_length = distances[j] - distances[j-1]
                if segment_length < 1e-6:
                    result.append(path[j-1])
                else:
                    t = (target_dist - distances[j-1]) / segment_length
                    x = path[j-1][0] + t * (path[j][0] - path[j-1][0])
                    y = path[j-1][1] + t * (path[j][1] - path[j-1][1])
                    result.append((x, y))
                break
    
    return result


def smooth_path(path: Sequence[Tuple[float, float]], 
                weight_data: float = 0.5, 
                weight_smooth: float = 0.1,
                tolerance: float = 0.001) -> list[Tuple[float, float]]:
    """
    Apply gradient descent smoothing to a path.
    
    Args:
        path: Original path
        weight_data: Weight for keeping original points
        weight_smooth: Weight for smoothing
        tolerance: Convergence tolerance
        
    Returns:
        Smoothed path
    """
    if len(path) < 3:
        return list(path)
    
    # Convert to numpy for easier manipulation
    newpath = np.array(path, dtype=float)
    path_arr = np.array(path, dtype=float)
    
    change = tolerance
    while change >= tolerance:
        change = 0.0
        for i in range(1, len(path) - 1):
            for j in range(2):  # x and y
                aux = newpath[i, j]
                newpath[i, j] += weight_data * (path_arr[i, j] - newpath[i, j])
                newpath[i, j] += weight_smooth * (
                    newpath[i-1, j] + newpath[i+1, j] - 2.0 * newpath[i, j]
                )
                change += abs(aux - newpath[i, j])
    
    return [(float(p[0]), float(p[1])) for p in newpath]


def compute_curvature(path: Sequence[Tuple[float, float]]) -> list[float]:
    """
    Compute curvature at each point of a path.
    
    Args:
        path: Path as sequence of (x, y) points
        
    Returns:
        List of curvature values (κ) at each point
    """
    if len(path) < 3:
        return [0.0] * len(path)
    
    curvatures = [0.0]  # First point
    
    for i in range(1, len(path) - 1):
        p0 = path[i - 1]
        p1 = path[i]
        p2 = path[i + 1]
        
        # Compute vectors
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        
        # Cross product (z-component) and magnitudes
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        len1 = math.sqrt(v1[0]**2 + v1[1]**2)
        len2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if len1 < 1e-6 or len2 < 1e-6:
            curvatures.append(0.0)
        else:
            # Menger curvature approximation
            area = abs(cross) / 2
            side_c = euclidean_distance(p0, p2)
            if side_c < 1e-6:
                curvatures.append(0.0)
            else:
                curvature = 4 * area / (len1 * len2 * side_c)
                curvatures.append(curvature)
    
    curvatures.append(0.0)  # Last point
    return curvatures
