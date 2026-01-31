#!/usr/bin/env python3
"""
Демонстрация 5 различных сценариев планирования пути.
Каждый сценарий имеет уникальную конфигурацию среды.
"""

import sys
sys.path.insert(0, '.')

import os
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from PIL import Image
import io

from src.core.robot import Robot, RobotState, RobotParams, ControlInput
from src.core.environment import Environment, create_circle_obstacle, create_rectangle_obstacle, create_wall
from src.planners.astar import AStar
from src.planners.rrt import RRTStar
from src.core.utils import euclidean_distance, normalize_angle

# Output directory
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_scenario_1():
    """Сценарий 1: Открытое поле с разбросанными препятствиями."""
    env = Environment(width=12.0, height=8.0, grid_resolution=0.1)
    
    # Случайно разбросанные круглые препятствия
    env.add_obstacle(create_circle_obstacle(3, 2, 0.5))
    env.add_obstacle(create_circle_obstacle(3, 6, 0.5))
    env.add_obstacle(create_circle_obstacle(6, 4, 0.6))
    env.add_obstacle(create_circle_obstacle(9, 2, 0.5))
    env.add_obstacle(create_circle_obstacle(9, 6, 0.5))
    
    return {
        'name': 'Open Field',
        'name_ru': 'Открытое поле',
        'env': env,
        'start': RobotState(x=1, y=4, theta=0),
        'goal': (11, 4),
        'color': '#3b82f6'
    }


def create_scenario_2():
    """Сценарий 2: Широкий коридор с препятствиями."""
    env = Environment(width=14.0, height=8.0, grid_resolution=0.1)
    
    # Верхняя и нижняя стены коридора
    env.add_obstacle(create_wall(0, 0.3, 14, 0.3, 0.2))
    env.add_obstacle(create_wall(0, 7.7, 14, 7.7, 0.2))
    
    # Препятствия внутри коридора - расставлены шире
    env.add_obstacle(create_circle_obstacle(4, 2.5, 0.5))
    env.add_obstacle(create_circle_obstacle(7, 5.5, 0.5))
    env.add_obstacle(create_circle_obstacle(10, 3, 0.5))
    
    return {
        'name': 'Corridor',
        'name_ru': 'Коридор',
        'env': env,
        'start': RobotState(x=1.5, y=4, theta=0),
        'goal': (12.5, 4),
        'color': '#22c55e'
    }


def create_scenario_3():
    """Сценарий 3: Простой лабиринт."""
    env = Environment(width=14.0, height=10.0, grid_resolution=0.1)
    
    # Внешние стены
    env.add_obstacle(create_wall(0, 0, 14, 0, 0.15))
    env.add_obstacle(create_wall(0, 10, 14, 10, 0.15))
    env.add_obstacle(create_wall(0, 0, 0, 10, 0.15))
    env.add_obstacle(create_wall(14, 0, 14, 10, 0.15))
    
    # Простые внутренние стены (меньше и короче)
    env.add_obstacle(create_wall(4, 0, 4, 5, 0.12))
    env.add_obstacle(create_wall(7, 5, 7, 10, 0.12))
    env.add_obstacle(create_wall(10, 0, 10, 5, 0.12))
    
    return {
        'name': 'Maze',
        'name_ru': 'Лабиринт',
        'env': env,
        'start': RobotState(x=2, y=7, theta=0),
        'goal': (12, 3),
        'color': '#a855f7'
    }


def create_scenario_4():
    """Сценарий 4: Зигзаг между препятствиями."""
    env = Environment(width=14.0, height=10.0, grid_resolution=0.1)
    
    # Препятствия создающие зигзагообразный путь
    env.add_obstacle(create_circle_obstacle(4, 2, 0.8))
    env.add_obstacle(create_circle_obstacle(4, 8, 0.8))
    env.add_obstacle(create_circle_obstacle(7, 5, 0.9))
    env.add_obstacle(create_circle_obstacle(10, 2, 0.8))
    env.add_obstacle(create_circle_obstacle(10, 8, 0.8))
    
    return {
        'name': 'Zigzag',
        'name_ru': 'Зигзаг',
        'env': env,
        'start': RobotState(x=1.5, y=5, theta=0),
        'goal': (12.5, 5),
        'color': '#f97316'
    }


def create_scenario_5():
    """Сценарий 5: Поле с деревьями (фиксированные позиции)."""
    env = Environment(width=14.0, height=10.0, grid_resolution=0.1)
    
    # Фиксированные позиции "деревьев" для надёжного прохождения
    trees = [
        (3, 2.5, 0.4), (3, 7.5, 0.4),
        (5, 5, 0.35),
        (7, 2.5, 0.4), (7, 7.5, 0.4),
        (9, 5, 0.35),
        (11, 2.5, 0.4), (11, 7.5, 0.4),
    ]
    
    for x, y, r in trees:
        env.add_obstacle(create_circle_obstacle(x, y, r))
    
    return {
        'name': 'Tree Field',
        'name_ru': 'Поле с деревьями',
        'env': env,
        'start': RobotState(x=1.5, y=5, theta=0),
        'goal': (12.5, 5),
        'color': '#14b8a6'
    }


def simulate_robot(env, path, start, params):
    """Симуляция движения робота по пути - следует точно по waypoints."""
    robot = Robot(initial_state=RobotState(x=start.x, y=start.y, theta=start.theta), params=params)
    traj = [robot.state.copy()]
    
    # Используем все точки пути для точного следования
    waypoints = path
    wp_idx = 0
    
    for step in range(800):
        # Проверка достижения цели
        if euclidean_distance((robot.state.x, robot.state.y), path[-1]) < 0.35:
            return traj, True
        
        # Проверка коллизии
        if env.check_collision(robot.state.x, robot.state.y, params.collision_radius):
            return traj, False
        
        # Текущая целевая точка
        target = waypoints[min(wp_idx, len(waypoints)-1)]
        dist = euclidean_distance((robot.state.x, robot.state.y), target)
        
        # Переход к следующей точке
        if dist < 0.2 and wp_idx < len(waypoints)-1:
            wp_idx += 1
            target = waypoints[min(wp_idx, len(waypoints)-1)]
        
        # Вычисление направления
        dx = target[0] - robot.state.x
        dy = target[1] - robot.state.y
        desired_theta = np.arctan2(dy, dx)
        err = normalize_angle(desired_theta - robot.state.theta)
        
        # Контроль: сначала поворот, потом движение
        if abs(err) > 0.2:
            # Поворот на месте
            v = 0.02
            omega = np.sign(err) * min(abs(err) * 2.0, params.omega_max)
        else:
            # Движение вперёд с коррекцией
            v = 0.4
            omega = err * 1.2
        
        omega = np.clip(omega, -params.omega_max, params.omega_max)
        robot.step(ControlInput(v, omega), 0.1)
        traj.append(robot.state.copy())
    
    return traj, False


def draw_env(ax, env, title=""):
    """Отрисовка среды."""
    ax.set_xlim(-0.5, env.width + 0.5)
    ax.set_ylim(-0.5, env.height + 0.5)
    ax.set_aspect('equal')
    ax.set_facecolor('#0f172a')
    ax.grid(True, color='#1e293b', alpha=0.3, linewidth=0.3)
    
    for obs in env.static_obstacles:
        verts = obs.get_world_vertices()
        if len(verts) > 2:
            ax.add_patch(Polygon(verts, facecolor='#dc2626', edgecolor='#fca5a5', lw=1.5, alpha=0.9))
    
    if title:
        ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=8)
    ax.tick_params(colors='#94a3b8')


def create_animation(env, path, traj, start, goal, params, filename, title, color):
    """Создание GIF-анимации."""
    frames = []
    skip = max(1, len(traj) // 30)
    r = params.radius
    
    px, py = [p[0] for p in path], [p[1] for p in path]
    
    for i in range(0, len(traj), skip):
        fig, ax = plt.subplots(figsize=(9, 6), facecolor='#0f172a')
        draw_env(ax, env, title)
        
        ax.plot(px, py, '--', color=color, lw=2, alpha=0.5)
        ax.plot([s.x for s in traj[:i+1]], [s.y for s in traj[:i+1]], '-', color='#4ade80', lw=2.5)
        
        st = traj[i]
        th = st.theta
        ax.add_patch(Polygon([[st.x+r*1.4*np.cos(th), st.y+r*1.4*np.sin(th)],
                              [st.x+r*0.9*np.cos(th+2.3), st.y+r*0.9*np.sin(th+2.3)],
                              [st.x+r*0.9*np.cos(th-2.3), st.y+r*0.9*np.sin(th-2.3)]],
                             facecolor='#4ade80', edgecolor='white', lw=2, zorder=20))
        
        ax.plot(start.x, start.y, 'o', color='#f97316', ms=10, mec='white', mew=2)
        ax.plot(goal[0], goal[1], '*', color='#facc15', ms=14, mec='white')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=60, facecolor=fig.get_facecolor(), bbox_inches='tight')
        buf.seek(0)
        frames.append(Image.open(buf).copy())
        buf.close()
        plt.close(fig)
    
    for _ in range(8):
        frames.append(frames[-1].copy())
    
    frames[0].save(filename, save_all=True, append_images=frames[1:], duration=90, loop=0)
    gc.collect()


def run_scenario(scenario, params, scenario_num):
    """Запуск одного сценария."""
    name = scenario['name']
    name_ru = scenario['name_ru']
    env = scenario['env']
    start = scenario['start']
    goal = scenario['goal']
    color = scenario['color']
    
    print(f"\n{'='*50}")
    print(f"Сценарий {scenario_num}: {name_ru} ({name})")
    print(f"{'='*50}")
    print(f"Среда: {env.width}×{env.height}m, {len(env.static_obstacles)} препятствий")
    print(f"Старт: ({start.x:.1f}, {start.y:.1f}) → Цель: ({goal[0]:.1f}, {goal[1]:.1f})")
    
    # A* планирование
    print("\n🔵 A* планирование...")
    planner = AStar(env, params, diagonal_movement=True)
    result = planner.plan(start, goal, max_iterations=15000)
    
    if not result.success:
        print("   ✗ A* не нашёл путь")
        return None
    
    print(f"   ✓ Путь: {result.path_length:.2f}m за {result.planning_time*1000:.1f}ms")
    
    # Симуляция
    traj, success = simulate_robot(env, result.path, start, params)
    traveled = sum(euclidean_distance((traj[i].x, traj[i].y), (traj[i+1].x, traj[i+1].y)) 
                  for i in range(len(traj)-1))
    
    status = "✓ Цель достигнута" if success else "⚠ Коллизия"
    print(f"   {status}, пройдено: {traveled:.2f}m")
    
    # Создание статического изображения
    fig, ax = plt.subplots(figsize=(10, 7), facecolor='#0f172a')
    draw_env(ax, env, f"{scenario_num}. {name_ru}")
    
    # A* explored nodes
    explored = result.debug_data.get('explored_nodes', [])[-500:]
    res = env.grid_resolution
    for gx, gy in explored:
        wx = (gx + 0.5) * res
        wy = (gy + 0.5) * res
        ax.plot(wx, wy, 's', color=color, markersize=1.5, alpha=0.3)
    
    # Путь и траектория
    px, py = [p[0] for p in result.path], [p[1] for p in result.path]
    ax.plot(px, py, '--', color=color, lw=2.5, alpha=0.8, label=f'A* путь ({result.path_length:.2f}m)')
    
    tx, ty = [s.x for s in traj], [s.y for s in traj]
    ax.plot(tx, ty, '-', color='#4ade80', lw=2.5, label=f'Траектория ({traveled:.2f}m)')
    
    # Финальная позиция робота
    f = traj[-1]
    r = params.radius
    th = f.theta
    ax.add_patch(Polygon([[f.x+r*1.4*np.cos(th), f.y+r*1.4*np.sin(th)],
                          [f.x+r*0.9*np.cos(th+2.3), f.y+r*0.9*np.sin(th+2.3)],
                          [f.x+r*0.9*np.cos(th-2.3), f.y+r*0.9*np.sin(th-2.3)]],
                         facecolor='#4ade80', edgecolor='white', lw=2, zorder=20))
    
    ax.plot(start.x, start.y, 'o', color='#f97316', ms=12, mec='white', mew=2, label='Старт')
    ax.plot(goal[0], goal[1], '*', color='#facc15', ms=16, mec='white', mew=1.5, label='Цель')
    
    # Информационный блок
    info = f"Путь: {result.path_length:.2f}m\n"
    info += f"Пройдено: {traveled:.2f}m\n"
    info += f"Время: {result.planning_time*1000:.1f}ms\n"
    info += status
    ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=10, color='white', va='top',
           fontfamily='monospace', bbox=dict(boxstyle='round,pad=0.4', facecolor='#1e293b', 
                                             edgecolor='#475569', alpha=0.9))
    
    ax.set_xlabel('X [m]', color='#94a3b8')
    ax.set_ylabel('Y [m]', color='#94a3b8')
    ax.legend(loc='lower right', facecolor='#1e293b', edgecolor='#475569', labelcolor='white', fontsize=9)
    
    plt.tight_layout()
    static_file = f"{OUTPUT_DIR}/scenario_{scenario_num}_{name.lower().replace(' ', '_')}.png"
    plt.savefig(static_file, dpi=130, facecolor=fig.get_facecolor(), bbox_inches='tight')
    print(f"   📊 Сохранено: {static_file}")
    plt.close(fig)
    
    # Создание анимации
    anim_file = f"{OUTPUT_DIR}/scenario_{scenario_num}_{name.lower().replace(' ', '_')}.gif"
    create_animation(env, result.path, traj, start, goal, params, anim_file, 
                    f"{scenario_num}. {name_ru}", color)
    print(f"   🎬 Анимация: {anim_file}")
    
    gc.collect()
    
    return {
        'name': name,
        'name_ru': name_ru,
        'path_length': result.path_length,
        'traveled': traveled,
        'time': result.planning_time,
        'success': success
    }


def main():
    print("\n" + "="*60)
    print("🤖 ДЕМОНСТРАЦИЯ 5 СЦЕНАРИЕВ ПЛАНИРОВАНИЯ ПУТИ")
    print("   Mobile Robot Path Planning")
    print("="*60)
    
    # Параметры робота (большой safety margin для гарантированного прохождения)
    params = RobotParams(radius=0.12, v_max=0.8, omega_max=2.0, safety_margin=0.5)
    
    # Создание всех сценариев
    scenarios = [
        create_scenario_1(),
        create_scenario_2(),
        create_scenario_3(),
        create_scenario_4(),
        create_scenario_5(),
    ]
    
    results = []
    
    for i, scenario in enumerate(scenarios, 1):
        result = run_scenario(scenario, params, i)
        if result:
            results.append(result)
        gc.collect()
    
    # Создание сводной таблицы
    print("\n" + "="*60)
    print("📊 СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("="*60)
    print(f"\n{'№':<3} {'Сценарий':<20} {'Путь':<10} {'Пройдено':<10} {'Время':<10} {'Статус'}")
    print("-"*60)
    
    for i, r in enumerate(results, 1):
        status = "✓" if r['success'] else "⚠"
        print(f"{i:<3} {r['name_ru']:<20} {r['path_length']:<10.2f} {r['traveled']:<10.2f} {r['time']*1000:<10.1f} {status}")
    
    print("\n" + "="*60)
    print("✅ ВСЕ СЦЕНАРИИ ЗАВЕРШЕНЫ!")
    print("="*60)
    print(f"\n📁 Результаты сохранены в папке: {OUTPUT_DIR}/")
    print("   • PNG файлы - статические визуализации")
    print("   • GIF файлы - анимации движения робота")
    print("="*60 + "\n")


if __name__ == '__main__':
    try:
        main()
    except MemoryError:
        print("\n⚠ Недостаточно памяти!")
    except KeyboardInterrupt:
        print("\n⚠ Прервано пользователем")
