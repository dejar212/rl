#!/usr/bin/env python3
"""
Mobile Robot Path Planning and Control Simulator
================================================

Main entry point for running simulations and algorithm comparisons.

Usage:
    python main.py                    # Interactive demo with visualization
    python main.py --scenario maze    # Run specific scenario
    python main.py --compare          # Run comparison of all algorithms
    python main.py --headless         # Run without visualization

Examples:
    # Run labyrinth with A* planner and MPC controller
    python main.py --scenario labyrinth --planner astar --controller mpc
    
    # Run comparison study
    python main.py --compare --runs 5
    
    # Quick demo
    python main.py --demo
"""

import argparse
import sys
from typing import List

# Add src to path
sys.path.insert(0, '.')

from src.simulation import Simulation, SimulationState
from src.scenarios.labyrinth import LabyrinthScenario
from src.scenarios.narrow_passage import NarrowPassageScenario
from src.scenarios.dynamic_street import DynamicStreetScenario
from src.metrics import ComparisonTable, SimulationMetrics


def get_scenario(name: str):
    """Get scenario by name."""
    scenarios = {
        'labyrinth': LabyrinthScenario,
        'maze': LabyrinthScenario,
        'narrow': NarrowPassageScenario,
        'narrow_passage': NarrowPassageScenario,
        'dynamic': DynamicStreetScenario,
        'street': DynamicStreetScenario,
    }
    
    if name.lower() not in scenarios:
        print(f"Unknown scenario: {name}")
        print(f"Available: {list(scenarios.keys())}")
        sys.exit(1)
    
    return scenarios[name.lower()]()


def run_demo():
    """Run interactive demonstration."""
    print("\n" + "="*60)
    print("MOBILE ROBOT PATH PLANNING SIMULATOR")
    print("Interactive Demonstration")
    print("="*60 + "\n")
    
    print("Available Scenarios:")
    print("  1. Labyrinth - Complex maze for testing global planning")
    print("  2. Narrow Passage - Tight spaces for precision control")
    print("  3. Dynamic Street - Moving obstacles for reactive control")
    print()
    
    print("Controls during simulation:")
    print("  [G] Toggle grid")
    print("  [L] Toggle LIDAR visualization")
    print("  [T] Toggle trajectory trail")
    print("  [P] Toggle predicted path (MPC)")
    print("  [D] Toggle algorithm debug visualization")
    print("  [H] Toggle potential field heatmap (APF)")
    print("  [ESC] Exit")
    print()
    
    # Default demo: Labyrinth with A* + MPC
    print("Starting demo: Labyrinth scenario with A* planner and MPC controller...")
    print("-"*60)
    
    scenario = LabyrinthScenario()
    sim = Simulation(scenario, visualize=True, dt=0.05)
    sim.setup(planner_type="astar", controller_type="mpc")
    
    try:
        metrics = sim.run(plan_first=True, realtime=True)
    finally:
        sim.close()
    
    return metrics


def run_single(scenario_name: str, planner: str, controller: str, 
               visualize: bool = True) -> SimulationMetrics:
    """Run single simulation with specified configuration."""
    print(f"\nRunning: {scenario_name} | {planner} + {controller}")
    print("-"*60)
    
    scenario = get_scenario(scenario_name)
    sim = Simulation(scenario, visualize=visualize, dt=0.05)
    sim.setup(planner_type=planner, controller_type=controller)
    
    try:
        metrics = sim.run(plan_first=True, realtime=visualize)
    finally:
        sim.close()
    
    return metrics


def run_comparison(scenarios: List[str] = None, 
                  runs_per_config: int = 3,
                  visualize: bool = False) -> ComparisonTable:
    """
    Run comprehensive algorithm comparison.
    
    Tests all combinations of planners and controllers across scenarios.
    """
    if scenarios is None:
        scenarios = ['labyrinth', 'narrow_passage', 'dynamic']
    
    planners = ['astar', 'rrt_star']  # 'hybrid_astar' can be added
    controllers = ['mpc', 'apf', 'pure_pursuit']
    
    comparison = ComparisonTable()
    
    total_runs = len(scenarios) * len(planners) * len(controllers) * runs_per_config
    current_run = 0
    
    print("\n" + "="*60)
    print("ALGORITHM COMPARISON STUDY")
    print("="*60)
    print(f"Scenarios: {scenarios}")
    print(f"Planners: {planners}")
    print(f"Controllers: {controllers}")
    print(f"Runs per configuration: {runs_per_config}")
    print(f"Total runs: {total_runs}")
    print("="*60 + "\n")
    
    for scenario_name in scenarios:
        for planner in planners:
            for controller in controllers:
                for run_idx in range(runs_per_config):
                    current_run += 1
                    print(f"\n[{current_run}/{total_runs}] {scenario_name} | {planner} + {controller} (run {run_idx+1})")
                    
                    try:
                        scenario = get_scenario(scenario_name)
                        sim = Simulation(scenario, visualize=visualize, dt=0.05)
                        sim.setup(planner_type=planner, controller_type=controller)
                        
                        metrics = sim.run(plan_first=True, realtime=False)
                        metrics.algorithm_name = f"{planner}+{controller}"
                        metrics.scenario_name = scenario_name
                        
                        comparison.add_result(metrics)
                        
                    except Exception as e:
                        print(f"  ERROR: {e}")
                        # Add failed result
                        failed_metrics = SimulationMetrics(
                            algorithm_name=f"{planner}+{controller}",
                            scenario_name=scenario_name,
                            success=False
                        )
                        comparison.add_result(failed_metrics)
                    finally:
                        if 'sim' in locals():
                            sim.close()
    
    # Print comparison table
    comparison.print_table()
    
    return comparison


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Mobile Robot Path Planning Simulator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo                         Run interactive demo
  python main.py --scenario labyrinth           Run labyrinth scenario
  python main.py --planner rrt_star             Use RRT* planner
  python main.py --controller apf               Use APF controller
  python main.py --compare                      Run algorithm comparison
  python main.py --headless --compare           Compare without visualization
        """
    )
    
    parser.add_argument('--demo', action='store_true',
                       help='Run interactive demonstration')
    parser.add_argument('--scenario', '-s', type=str, default='labyrinth',
                       choices=['labyrinth', 'maze', 'narrow', 'narrow_passage', 
                               'dynamic', 'street'],
                       help='Scenario to run')
    parser.add_argument('--planner', '-p', type=str, default='astar',
                       choices=['astar', 'hybrid_astar', 'rrt', 'rrt_star'],
                       help='Path planning algorithm')
    parser.add_argument('--controller', '-c', type=str, default='mpc',
                       choices=['mpc', 'apf', 'pure_pursuit'],
                       help='Motion controller')
    parser.add_argument('--compare', action='store_true',
                       help='Run comprehensive algorithm comparison')
    parser.add_argument('--runs', type=int, default=3,
                       help='Number of runs per configuration (for comparison)')
    parser.add_argument('--headless', action='store_true',
                       help='Run without visualization')
    parser.add_argument('--export', type=str, default=None,
                       help='Export comparison results to CSV file')
    
    args = parser.parse_args()
    
    visualize = not args.headless
    
    if args.demo:
        run_demo()
    elif args.compare:
        comparison = run_comparison(
            runs_per_config=args.runs,
            visualize=visualize
        )
        if args.export:
            comparison.export_csv(args.export)
    else:
        run_single(
            args.scenario,
            args.planner,
            args.controller,
            visualize=visualize
        )


if __name__ == '__main__':
    main()
