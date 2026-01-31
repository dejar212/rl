"""
Tests for robot kinematic model.
"""

import pytest
import numpy as np
import sys
sys.path.insert(0, '..')

from src.core.robot import Robot, RobotState, ControlInput, RobotParams


class TestRobotState:
    """Test RobotState dataclass."""
    
    def test_creation(self):
        state = RobotState(x=1.0, y=2.0, theta=0.5)
        assert state.x == 1.0
        assert state.y == 2.0
        assert state.theta == 0.5
    
    def test_to_array(self):
        state = RobotState(x=1.0, y=2.0, theta=0.5)
        arr = state.to_array()
        assert np.allclose(arr, [1.0, 2.0, 0.5])
    
    def test_from_array(self):
        arr = np.array([3.0, 4.0, 1.0])
        state = RobotState.from_array(arr)
        assert state.x == 3.0
        assert state.y == 4.0
        assert state.theta == 1.0
    
    def test_distance_to(self):
        s1 = RobotState(x=0.0, y=0.0, theta=0.0)
        s2 = RobotState(x=3.0, y=4.0, theta=0.0)
        assert np.isclose(s1.distance_to(s2), 5.0)


class TestRobot:
    """Test Robot class."""
    
    def test_initial_state(self):
        robot = Robot()
        assert robot.state.x == 0.0
        assert robot.state.y == 0.0
        assert robot.state.theta == 0.0
    
    def test_step_straight(self):
        robot = Robot(initial_state=RobotState(x=0.0, y=0.0, theta=0.0))
        control = ControlInput(v=1.0, omega=0.0)
        
        robot.step(control, dt=1.0)
        
        assert np.isclose(robot.state.x, 1.0, atol=0.01)
        assert np.isclose(robot.state.y, 0.0, atol=0.01)
    
    def test_step_turn(self):
        robot = Robot(initial_state=RobotState(x=0.0, y=0.0, theta=0.0))
        control = ControlInput(v=0.0, omega=np.pi/2)  # 90 deg/s
        
        robot.step(control, dt=1.0)
        
        assert np.isclose(robot.state.theta, np.pi/2, atol=0.01)
    
    def test_control_saturation(self):
        params = RobotParams(v_max=1.0, omega_max=1.0)
        robot = Robot(params=params)
        
        # Exceeding limits
        control = ControlInput(v=2.0, omega=2.0)
        saturated = robot.saturate_control(control)
        
        assert saturated.v == 1.0
        assert saturated.omega == 1.0
    
    def test_trajectory_prediction(self):
        robot = Robot(initial_state=RobotState(x=0.0, y=0.0, theta=0.0))
        controls = [ControlInput(v=1.0, omega=0.0) for _ in range(10)]
        
        trajectory = robot.predict_trajectory(controls, dt=0.1)
        
        assert len(trajectory) == 11  # Initial + 10 steps
        assert trajectory[-1].x > trajectory[0].x  # Moved forward
    
    def test_history_recording(self):
        robot = Robot()
        control = ControlInput(v=1.0, omega=0.0)
        
        for _ in range(5):
            robot.step(control, dt=0.1)
        
        assert len(robot.state_history) == 6  # Initial + 5 steps
        assert len(robot.control_history) == 5


class TestControlInput:
    """Test ControlInput dataclass."""
    
    def test_creation(self):
        control = ControlInput(v=1.0, omega=0.5)
        assert control.v == 1.0
        assert control.omega == 0.5
    
    def test_norm(self):
        control = ControlInput(v=3.0, omega=4.0)
        assert np.isclose(control.norm(), 5.0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
