"""
问题2 — FY1投1枚烟幕弹干扰M1
优化FY1的飞行方向、速度、投放点和起爆点，最大化遮蔽时间
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['lines.linewidth'] = 2

from core import (
    UAV_POS, MISSILE_POS, UAV_SPEED_MIN, UAV_SPEED_MAX,
    simulate_shielding, missile_trajectory, uav_trajectory,
    cloud_center, is_shielding_effective, CLOUD_RADIUS
)
from optimizer import PSO

print("=" * 60)
print("问题2: FY1投1枚烟幕弹 — 优化投放策略")
print("=" * 60)

UAV_NAME = 'FY1'
MISSILE_NAME = 'M1'

# 决策变量: [航向角θ, 速度v, 投放时刻t_drop, 起爆延时Δt]
bounds = [
    (0, 2 * np.pi),                    # θ
    (UAV_SPEED_MIN, UAV_SPEED_MAX),    # v
    (0.0, 30.0),                       # t_drop
    (0.5, 15.0),                       # Δt
]


def fitness(params):
    angle, speed, drop_time, det_delay = params
    try:
        _, total, _, _, _ = simulate_shielding(
            MISSILE_NAME, UAV_NAME, speed, angle, drop_time, det_delay)
        return total
    except Exception:
        return 0.0


# 用Q1解作为种子
q1_angle = np.arctan2(0 - UAV_POS[UAV_NAME][1], 0 - UAV_POS[UAV_NAME][0])

print(f"\n开始PSO优化 (种子化初始解)...")
print(f"  Q1种子: 角={np.degrees(q1_angle):.1f}° 速=120m/s 投=1.5s 延=3.6s")

pso = PSO(n_particles=40, n_iter=80, bounds=bounds, seed=42)
pso.seed_particles([q1_angle, 120.0, 1.5, 3.6], n_seed=8, noise_scale=0.15)
best_params, best_fitness, history = pso.optimize(fitness, verbose=True)

best_angle, best_speed, best_drop, best_delay = best_params

# 详细仿真
periods, total_time, fly_time, det_pos, det_time = simulate_shielding(
    MISSILE_NAME, UAV_NAME, best_speed, best_angle,
    best_drop, best_delay
)

print(f"\n{'='*60}")
print(f"优化结果:")
print(f"  航向角: {np.degrees(best_angle):.2f}°")
print(f"  飞行速度: {best_speed:.2f} m/s")
print(f"  投放时刻: t={best_drop:.2f} s")
print(f"  起爆延时: {best_delay:.2f} s")
print(f"  起爆时刻: t={best_drop + best_delay:.2f} s")
print(f"  起爆位置: ({det_pos[0]:.1f}, {det_pos[1]:.1f}, {det_pos[2]:.1f}) m")
print(f"  有效遮蔽时间段: {periods}")
print(f"  ** 最优有效遮蔽时长: {total_time:.2f} s **")
print(f"  遮蔽覆盖率: {total_time/fly_time*100:.1f}%")
print(f"{'='*60}")

# ============================================================
# 可视化
# ============================================================
dt_fine = 0.05
t_max = min(fly_time + 5, 80.0)
time_axis = np.arange(0, t_max, dt_fine)

m_pos_fn, _, _ = missile_trajectory(MISSILE_NAME)
uav_pos_fn, uav_vel = uav_trajectory(UAV_NAME, best_speed, best_angle)

missile_positions = np.array([m_pos_fn(t) for t in time_axis])
uav_positions = np.array([uav_pos_fn(t) for t in time_axis])

shielded_states = np.zeros_like(time_axis)
for i, t in enumerate(time_axis):
    cloud_pos = cloud_center(det_pos, t, det_time)
    if cloud_pos is not None and (t - det_time) <= 20.0:
        shielded_states[i] = 1.0 if is_shielding_effective(missile_positions[i], cloud_pos) else 0.0

# 图1: PSO收敛 + 3D轨迹
fig1 = plt.figure(figsize=(12, 5))
ax1 = fig1.add_subplot(121)
ax1.plot(history, 'b-', linewidth=2)
ax1.set_xlabel('迭代次数', fontsize=12)
ax1.set_ylabel('最优遮蔽时长 (s)', fontsize=12)
ax1.set_title('PSO收敛曲线', fontsize=13)
ax1.grid(True, linestyle='--', alpha=0.4)

ax2 = fig1.add_subplot(122, projection='3d')
ax2.plot(missile_positions[:, 0], missile_positions[:, 1], missile_positions[:, 2],
         'r-', linewidth=2, label=f'{MISSILE_NAME}', alpha=0.7)
ax2.plot(uav_positions[:, 0], uav_positions[:, 1], uav_positions[:, 2],
         'b-', linewidth=2, label=f'{UAV_NAME}', alpha=0.7)
ax2.scatter(*det_pos, c='orange', marker='*', s=200, label='起爆点')

u_s, v_s = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
sx = det_pos[0] + CLOUD_RADIUS * np.cos(u_s) * np.sin(v_s)
sy = det_pos[1] + CLOUD_RADIUS * np.sin(u_s) * np.sin(v_s)
sz = det_pos[2] + CLOUD_RADIUS * np.cos(v_s)
ax2.plot_wireframe(sx, sy, sz, color='orange', alpha=0.2)

ax2.scatter(0, 200, 0, c='k', marker='^', s=100, label='真目标')
ax2.scatter(0, 0, 0, c='gray', marker='x', s=80, label='假目标')
ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)'); ax2.set_zlabel('Z (m)')
ax2.set_title(f'最优策略轨迹 (遮蔽 {total_time:.2f}s)', fontsize=11)
ax2.legend(fontsize=7, loc='upper left')
ax2.view_init(elev=25, azim=-45)
plt.tight_layout()
plt.savefig('figures/q2_pso_and_trajectory.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q2_pso_and_trajectory.png")


# 图2: 遮蔽时间线
fig2, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(time_axis, 0, shielded_states,
                 where=[s > 0.5 for s in shielded_states],
                 color='green', alpha=0.4, label='有效遮蔽')
ax.plot(time_axis, shielded_states, 'g-', linewidth=1.5)
ax.axvline(x=det_time, color='orange', linestyle='--', label=f'起爆 t={det_time:.1f}s')
ax.axvline(x=det_time+20, color='orange', linestyle=':', label=f'失效 t={det_time+20:.1f}s')
for start, end in periods:
    ax.axvspan(start, end, color='green', alpha=0.15)
    ax.text((start+end)/2, 0.5, f'{end-start:.1f}s', ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))
ax.set_xlabel('时间 (s)', fontsize=12)
ax.set_ylabel('遮蔽状态', fontsize=12)
ax.set_title(f'最优策略遮蔽时间图 (总 {total_time:.2f}s)', fontsize=13)
ax.set_ylim(-0.1, 1.3); ax.set_xlim(0, t_max)
ax.legend(fontsize=9); ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('figures/q2_shielding_timeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q2_shielding_timeline.png")


# 保存结果
with open('results/q2_results.txt', 'w', encoding='utf-8') as f:
    f.write("问题2: FY1投1枚烟幕弹 — 优化投放策略\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"航向角: {np.degrees(best_angle):.2f}°\n")
    f.write(f"飞行速度: {best_speed:.2f} m/s\n")
    f.write(f"投放时刻: t={best_drop:.2f} s\n")
    f.write(f"起爆延时: {best_delay:.2f} s\n")
    f.write(f"起爆时刻: t={best_drop + best_delay:.2f} s\n")
    f.write(f"起爆位置: ({det_pos[0]:.1f}, {det_pos[1]:.1f}, {det_pos[2]:.1f}) m\n\n")
    f.write(f"有效遮蔽时间段:\n")
    for start, end in periods:
        f.write(f"  {start:.2f}s → {end:.2f}s (持续 {end-start:.2f}s)\n")
    f.write(f"\n最优有效遮蔽时长: {total_time:.2f} s\n")
