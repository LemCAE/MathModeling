"""
问题3 — FY1投放3枚烟幕弹干扰M1
优化3枚弹的投放策略，使总遮蔽时间最大化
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
    UAV_POS, MISSILE_POS, UAV_SPEED_MIN, UAV_SPEED_MAX, DROP_INTERVAL,
    simulate_shielding, CLOUD_RADIUS, EFFECTIVE_DURATION, SINK_SPEED,
    missile_trajectory, uav_trajectory, bomb_detonation_pos, cloud_center,
    is_shielding_effective
)
from optimizer import PSO

print("=" * 60)
print("问题3: FY1投放3枚烟幕弹干扰M1")
print("=" * 60)

UAV_NAME = 'FY1'
MISSILE_NAME = 'M1'
N_BOMBS = 3

# 策略: 每枚弹采用相同的航向角和速度，不同的投放时刻和起爆延时
# 这样 UAV 飞行方向一致，节省搜索空间
# 决策变量: [θ, v, t_drop_0, Δt_0, t_drop_1, Δt_1, t_drop_2, Δt_2]
# 约束: t_drop_1 ≥ t_drop_0 + 1, t_drop_2 ≥ t_drop_1 + 1

bounds = [
    (0, 2 * np.pi),                      # θ: 航向角
    (UAV_SPEED_MIN, UAV_SPEED_MAX),      # v: 速度
    (0.0, 20.0),                         # t_drop_0: 第1枚投放时刻
    (0.5, 12.0),                         # Δt_0: 第1枚起爆延时
    (1.0, 25.0),                         # t_drop_1: 第2枚投放时刻
    (0.5, 12.0),                         # Δt_1: 第2枚起爆延时
    (2.0, 30.0),                         # t_drop_2: 第3枚投放时刻
    (0.5, 12.0),                         # Δt_2: 第3枚起爆延时
]


def multi_bomb_fitness(params):
    """3枚弹联合遮蔽时间"""
    angle, speed = params[0], params[1]

    # 提取各弹参数
    bombs = []
    for i in range(N_BOMBS):
        td = params[2 + 2*i]
        dd = params[3 + 2*i]
        bombs.append((td, dd))

    # 按投放时刻排序
    bombs.sort(key=lambda x: x[0])

    # 检查投放间隔
    for i in range(1, N_BOMBS):
        if bombs[i][0] - bombs[i-1][0] < DROP_INTERVAL:
            return 0.0

    try:
        # 仿真每枚弹的遮蔽效果，然后合并时间线
        dt_fine = 0.05
        m_pos_fn, fly_time, _ = missile_trajectory(MISSILE_NAME)
        uav_pos_fn, uav_vel = uav_trajectory(UAV_NAME, speed, angle)

        t_max = min(fly_time + 5, 85.0)
        time_axis = np.arange(0, t_max, dt_fine)
        shielded = np.zeros_like(time_axis, dtype=bool)

        for td, dd in bombs:
            det_time = td + dd
            uav_at_drop = uav_pos_fn(td)
            det_pos = bomb_detonation_pos(uav_at_drop, uav_vel, dd)

            for i, t in enumerate(time_axis):
                cloud_pos = cloud_center(det_pos, t, det_time)
                if cloud_pos is not None and (t - det_time) <= EFFECTIVE_DURATION:
                    m_pos = m_pos_fn(t)
                    if is_shielding_effective(m_pos, cloud_pos):
                        shielded[i] = True

        # 计算总遮蔽时间
        total = np.sum(shielded) * dt_fine
        return total

    except Exception:
        return 0.0


# 先优化单弹最佳策略作为初始化参考
print("\n[步骤1] 先优化单弹策略作为初始参考...")
single_bounds = [(0, 2*np.pi), (UAV_SPEED_MIN, UAV_SPEED_MAX), (0.0, 30.0), (0.5, 15.0)]


def single_fitness(p):
    _, total, _, _, _ = simulate_shielding(MISSILE_NAME, UAV_NAME, p[1], p[0], p[2], p[3])
    return total


pso_single = PSO(n_particles=30, n_iter=50, bounds=single_bounds, seed=42)
best_single, best_single_val, _ = pso_single.optimize(single_fitness, verbose=False)
print(f"  单弹最优遮蔽: {best_single_val:.2f}s")
print(f"  航向角: {np.degrees(best_single[0]):.1f}°, 速度: {best_single[1]:.1f}m/s")

# 多弹优化
print("\n[步骤2] 开始3枚弹PSO优化...")
pso_multi = PSO(n_particles=60, n_iter=100, bounds=bounds, seed=123)
best_multi, best_multi_val, history = pso_multi.optimize(multi_bomb_fitness, verbose=True)

best_angle = best_multi[0]
best_speed = best_multi[1]

bomb_params = []
for i in range(N_BOMBS):
    td = best_multi[2 + 2*i]
    dd = best_multi[3 + 2*i]
    bomb_params.append((td, dd))
bomb_params.sort(key=lambda x: x[0])

print(f"\n{'='*60}")
print(f"优化结果:")
print(f"  最优航向角: {np.degrees(best_angle):.2f}°")
print(f"  最优飞行速度: {best_speed:.2f} m/s")
print(f"  总遮蔽时长: {best_multi_val:.2f} s")
print(f"\n  各弹参数:")
for i, (td, dd) in enumerate(bomb_params):
    det_time = td + dd
    uav_pos_fn, uav_vel = uav_trajectory(UAV_NAME, best_speed, best_angle)
    det_pos = bomb_detonation_pos(uav_pos_fn(td), uav_vel, dd)
    print(f"    弹{i+1}: 投放t={td:.2f}s, 延时={dd:.2f}s, 起爆t={det_time:.2f}s, 位置({det_pos[0]:.0f},{det_pos[1]:.0f},{det_pos[2]:.0f})")

# -----------------------------------------------------------
# 详细仿真和可视化
# -----------------------------------------------------------
m_pos_fn, fly_time, _ = missile_trajectory(MISSILE_NAME)
uav_pos_fn, uav_vel = uav_trajectory(UAV_NAME, best_speed, best_angle)

dt_fine = 0.05
t_max = min(fly_time + 5, 85.0)
time_axis = np.arange(0, t_max, dt_fine)

# 各弹的遮蔽状态
all_cloud_centers = []
missile_positions = np.array([m_pos_fn(t) for t in time_axis])
uav_positions = np.array([uav_pos_fn(t) for t in time_axis])

shielded_combined = np.zeros_like(time_axis, dtype=bool)
bomb_periods = []
bomb_det_positions = []

for td, dd in bomb_params:
    det_time = td + dd
    uav_at_drop = uav_pos_fn(td)
    det_pos = bomb_detonation_pos(uav_at_drop, uav_vel, dd)
    bomb_det_positions.append(det_pos)

    periods = []
    in_shield = False
    start_t = None

    for i, t in enumerate(time_axis):
        cloud_pos = cloud_center(det_pos, t, det_time)
        if cloud_pos is not None and (t - det_time) <= EFFECTIVE_DURATION:
            m_pos = missile_positions[i]
            s = is_shielding_effective(m_pos, cloud_pos)
        else:
            s = False

        if s:
            shielded_combined[i] = True
            if not in_shield:
                in_shield = True
                start_t = t
        else:
            if in_shield:
                in_shield = False
                periods.append((start_t, t))

    if in_shield:
        periods.append((start_t, time_axis[-1]))

    bomb_periods.append(periods)

# 计算各弹独立遮蔽时间
for i, periods in enumerate(bomb_periods):
    total_i = sum(e - s for s, e in periods)
    print(f"    弹{i+1}独立遮蔽: {total_i:.2f}s")

# 合并遮蔽时间段
combined_periods = []
in_shield = False
start_t = None
for i, t in enumerate(time_axis):
    if shielded_combined[i] and not in_shield:
        in_shield = True
        start_t = t
    elif not shielded_combined[i] and in_shield:
        in_shield = False
        combined_periods.append((start_t, t))
if in_shield:
    combined_periods.append((start_t, time_axis[-1]))

combined_total = sum(e - s for s, e in combined_periods)
print(f"\n  合并遮蔽时间段:")
for s, e in combined_periods:
    print(f"    {s:.2f}s → {e:.2f}s ({e-s:.2f}s)")
print(f"  ** 合并有效遮蔽总时长: {combined_total:.2f} s **")
print(f"  遮蔽覆盖率: {combined_total/fly_time*100:.1f}%")
print(f"{'='*60}")


# ============================================================
# 可视化
# ============================================================

# 图1: 3D轨迹
fig1 = plt.figure(figsize=(10, 8))
ax = fig1.add_subplot(111, projection='3d')

ax.plot(missile_positions[:, 0], missile_positions[:, 1], missile_positions[:, 2],
        'r-', linewidth=2, label=f'{MISSILE_NAME}', alpha=0.7)
ax.plot(uav_positions[:, 0], uav_positions[:, 1], uav_positions[:, 2],
        'b-', linewidth=2, label=f'{UAV_NAME}', alpha=0.7)

colors = ['orange', 'purple', 'cyan']
labels = ['弹1', '弹2', '弹3']
for i, (td, dd) in enumerate(bomb_params):
    det_time = td + dd
    det_pos = bomb_det_positions[i]
    ax.scatter(*det_pos, c=colors[i], marker='*', s=200, label=f'{labels[i]}起爆点')

    # 下沉轨迹
    cloud_track = []
    for t in time_axis:
        cp = cloud_center(det_pos, t, det_time)
        if cp is not None:
            cloud_track.append(cp)
    if cloud_track:
        ct = np.array(cloud_track)
        ax.plot(ct[:, 0], ct[:, 1], ct[:, 2], '--', color=colors[i], alpha=0.5)

    # 球体示意
    u_s, v_s = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    sx = det_pos[0] + CLOUD_RADIUS * np.cos(u_s) * np.sin(v_s)
    sy = det_pos[1] + CLOUD_RADIUS * np.sin(u_s) * np.sin(v_s)
    sz = det_pos[2] + CLOUD_RADIUS * np.cos(v_s)
    ax.plot_wireframe(sx, sy, sz, color=colors[i], alpha=0.15)

ax.scatter(0, 200, 0, c='k', marker='^', s=100, label='真目标')
ax.scatter(0, 0, 0, c='gray', marker='x', s=80, label='假目标')
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
ax.set_title(f'问题3: FY1投3弹 最优策略3D轨迹 (总遮蔽 {combined_total:.2f}s)', fontsize=12)
ax.legend(fontsize=8, loc='upper left')
ax.view_init(elev=25, azim=-45)
plt.tight_layout()
plt.savefig('figures/q3_3d_trajectory.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q3_3d_trajectory.png")


# 图2: 遮蔽状态时间线
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# 各弹独立状态
colors_b = ['orange', 'purple', 'cyan']
for i in range(N_BOMBS):
    states = np.zeros_like(time_axis)
    for s, e in bomb_periods[i]:
        mask = (time_axis >= s) & (time_axis <= e)
        states[mask] = 1.0
    ax1.fill_between(time_axis, i, i + states, color=colors_b[i], alpha=0.6, label=f'弹{i+1}')

ax1.set_xlabel('时间 (s)', fontsize=12)
ax1.set_ylabel('弹编号', fontsize=12)
ax1.set_title('各烟幕弹独立遮蔽状态', fontsize=13)
ax1.set_yticks([0.5, 1.5, 2.5])
ax1.set_yticklabels(['弹1', '弹2', '弹3'])
ax1.set_ylim(0, 3)
ax1.set_xlim(0, t_max)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle='--', alpha=0.3)

# 合并状态
ax2.fill_between(time_axis, 0, shielded_combined.astype(float),
                  color='green', alpha=0.4, label='联合有效遮蔽')
ax2.plot(time_axis, shielded_combined.astype(float), 'g-', linewidth=1.5)

for s, e in combined_periods:
    ax2.axvspan(s, e, color='green', alpha=0.15)
    ax2.text((s+e)/2, 0.5, f'{e-s:.1f}s', ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))

ax2.set_xlabel('时间 (s)', fontsize=12)
ax2.set_ylabel('遮蔽状态', fontsize=12)
ax2.set_title(f'联合遮蔽效果 (总时长 {combined_total:.2f}s)', fontsize=13)
ax2.set_ylim(-0.1, 1.3)
ax2.set_xlim(0, t_max)
ax2.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/q3_shielding_timeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q3_shielding_timeline.png")


# ============================================================
# 保存结果到 result1.xlsx
# ============================================================
import openpyxl
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "投放策略"

# 表头
headers = ['弹序号', '投放时刻(s)', '起爆延时(s)', '起爆时刻(s)',
           '起爆点X(m)', '起爆点Y(m)', '起爆点Z(m)', '遮蔽时长(s)']
ws.append(headers)

for i, (td, dd) in enumerate(bomb_params):
    det_time = td + dd
    det_pos = bomb_det_positions[i]
    total_i = sum(e - s for s, e in bomb_periods[i])
    ws.append([i + 1, round(td, 2), round(dd, 2), round(det_time, 2),
               round(det_pos[0], 1), round(det_pos[1], 1),
               round(det_pos[2], 1), round(total_i, 2)])

# 汇总行
ws.append([])
ws.append(['合计遮蔽时长(s)', round(combined_total, 2)])
ws.append(['导弹', MISSILE_NAME])
ws.append(['无人机', UAV_NAME])
ws.append(['航向角(°)', round(np.degrees(best_angle), 2)])
ws.append(['飞行速度(m/s)', round(best_speed, 2)])

wb.save('results/result1.xlsx')
print("[已保存] results/result1.xlsx")


# 保存文本结果
with open('results/q3_results.txt', 'w', encoding='utf-8') as f:
    f.write("问题3: FY1投放3枚烟幕弹干扰M1\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"无人机: {UAV_NAME} | 导弹: {MISSILE_NAME}\n")
    f.write(f"航向角: {np.degrees(best_angle):.2f}° | 速度: {best_speed:.2f} m/s\n\n")
    for i, (td, dd) in enumerate(bomb_params):
        det_time = td + dd
        det_pos = bomb_det_positions[i]
        total_i = sum(e - s for s, e in bomb_periods[i])
        f.write(f"弹{i+1}: 投放t={td:.2f}s 起爆t={det_time:.2f}s 位置({det_pos[0]:.0f},{det_pos[1]:.0f},{det_pos[2]:.0f}) 遮蔽{total_i:.2f}s\n")
    f.write(f"\n合并遮蔽总时长: {combined_total:.2f} s\n")
