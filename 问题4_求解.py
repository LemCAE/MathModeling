"""
问题4 — FY1、FY2、FY3各投1枚烟幕弹干扰M1
3架无人机协同，每机1弹，最大化总遮蔽时间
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
    CLOUD_RADIUS, EFFECTIVE_DURATION,
    missile_trajectory, uav_trajectory, bomb_detonation_pos,
    cloud_center, is_shielding_effective
)
from optimizer import PSO

print("=" * 60)
print("问题4: FY1、FY2、FY3各投1枚烟幕弹干扰M1")
print("=" * 60)

UAV_NAMES = ['FY1', 'FY2', 'FY3']
N_UAV = len(UAV_NAMES)
MISSILE_NAME = 'M1'

# 每架无人机独立优化，每机: [θ, v, t_drop, Δt]
# 联合仿真评估总遮蔽时长

# 使用分步优化: 先优化每架无人机单独的最佳策略
# 然后以这些解为初始点，进行联合优化

print("\n[步骤1] 各机单独优化...")
uav_bounds = [(0, 2*np.pi), (UAV_SPEED_MIN, UAV_SPEED_MAX), (0.0, 30.0), (0.5, 15.0)]
single_results = []

for uav_name in UAV_NAMES:
    print(f"\n  优化 {uav_name}...")

    def make_fitness(name):
        def f(p):
            from core import simulate_shielding
            _, total, _, _, _ = simulate_shielding(MISSILE_NAME, name, p[1], p[0], p[2], p[3])
            return total
        return f

    pso = PSO(n_particles=30, n_iter=50, bounds=uav_bounds, seed=hash(uav_name) % 1000)
    best, val, _ = pso.optimize(make_fitness(uav_name), verbose=False)
    single_results.append((best, val))
    print(f"    {uav_name}: 角={np.degrees(best[0]):.1f}° 速={best[1]:.1f}m/s "
          f"投t={best[2]:.2f}s 延时={best[3]:.2f}s 遮蔽={val:.2f}s")

# 联合优化
print("\n[步骤2] 三机协同优化...")

# 联合决策变量: 每架 [θ, v, t_drop, Δt] → 12维
joint_bounds = uav_bounds * N_UAV


def joint_fitness(params):
    try:
        dt_fine = 0.05
        m_pos_fn, fly_time, _ = missile_trajectory(MISSILE_NAME)

        t_max = min(fly_time + 5, 85.0)
        time_axis = np.arange(0, t_max, dt_fine)
        shielded = np.zeros_like(time_axis, dtype=bool)

        for i, uav_name in enumerate(UAV_NAMES):
            angle = params[4*i]
            speed = params[4*i + 1]
            drop_time = params[4*i + 2]
            det_delay = params[4*i + 3]

            uav_pos_fn, uav_vel = uav_trajectory(uav_name, speed, angle)
            uav_at_drop = uav_pos_fn(drop_time)
            det_pos = bomb_detonation_pos(uav_at_drop, uav_vel, det_delay)
            det_time = drop_time + det_delay

            for j, t in enumerate(time_axis):
                cloud_pos = cloud_center(det_pos, t, det_time)
                if cloud_pos is not None and (t - det_time) <= EFFECTIVE_DURATION:
                    m_pos = m_pos_fn(t)
                    if is_shielding_effective(m_pos, cloud_pos):
                        shielded[j] = True

        total = np.sum(shielded) * dt_fine
        return total

    except Exception:
        return 0.0


# 用单机最优解作为初始种子
pso_joint = PSO(n_particles=60, n_iter=100, bounds=joint_bounds, seed=456)
# 注入好的初始解
init_guess = np.concatenate([r[0] for r in single_results])
for i in range(min(10, pso_joint.n_particles)):
    noise = np.random.RandomState(i).uniform(-0.1, 0.1, size=len(init_guess))
    perturbed = init_guess * (1 + noise)
    for d in range(len(joint_bounds)):
        lo, hi = joint_bounds[d]
        perturbed[d] = np.clip(perturbed[d], lo, hi)
    pso_joint.positions[i] = perturbed

best_joint, best_val, history = pso_joint.optimize(joint_fitness, verbose=True)

# 解析结果
joint_results = []
for i in range(N_UAV):
    angle = best_joint[4*i]
    speed = best_joint[4*i + 1]
    drop_time = best_joint[4*i + 2]
    det_delay = best_joint[4*i + 3]
    joint_results.append((angle, speed, drop_time, det_delay))

print(f"\n{'='*60}")
print(f"协同优化结果:")
print(f"  联合遮蔽总时长: {best_val:.2f} s")

# 详细仿真
m_pos_fn, fly_time, _ = missile_trajectory(MISSILE_NAME)

dt_fine = 0.05
t_max = min(fly_time + 5, 85.0)
time_axis = np.arange(0, t_max, dt_fine)

shielded_combined = np.zeros_like(time_axis, dtype=bool)
all_det_pos = []
all_det_times = []
individual_states = []
uav_trajectories = []

for i, uav_name in enumerate(UAV_NAMES):
    angle, speed, drop_time, det_delay = joint_results[i]
    uav_pos_fn, uav_vel = uav_trajectory(uav_name, speed, angle)
    uav_at_drop = uav_pos_fn(drop_time)
    det_pos = bomb_detonation_pos(uav_at_drop, uav_vel, det_delay)
    det_time = drop_time + det_delay
    all_det_pos.append(det_pos)
    all_det_times.append(det_time)

    # 无人机轨迹
    uav_pts = np.array([uav_pos_fn(t) for t in time_axis])
    uav_trajectories.append(uav_pts)

    # 遮蔽状态
    states = np.zeros_like(time_axis)
    for j, t in enumerate(time_axis):
        cloud_pos = cloud_center(det_pos, t, det_time)
        if cloud_pos is not None and (t - det_time) <= EFFECTIVE_DURATION:
            if is_shielding_effective(m_pos_fn(t), cloud_pos):
                states[j] = 1.0
                shielded_combined[j] = True
    individual_states.append(states)

# 计算各机遮蔽
for i, uav_name in enumerate(UAV_NAMES):
    total_i = np.sum(individual_states[i]) * dt_fine
    angle, speed, drop_time, det_delay = joint_results[i]
    print(f"\n  {uav_name}:")
    print(f"    航向角: {np.degrees(angle):.1f}°")
    print(f"    速度: {speed:.1f} m/s")
    print(f"    投放t={drop_time:.2f}s, 起爆t={drop_time+det_delay:.2f}s")
    print(f"    起爆位置: ({all_det_pos[i][0]:.0f}, {all_det_pos[i][1]:.0f}, {all_det_pos[i][2]:.0f})")
    print(f"    独立遮蔽: {total_i:.2f}s")

print(f"\n  ** 联合遮蔽总时长: {best_val:.2f} s **")
print(f"  遮蔽覆盖率: {best_val/fly_time*100:.1f}%")
print(f"{'='*60}")

# ============================================================
# 可视化
# ============================================================
missile_positions = np.array([m_pos_fn(t) for t in time_axis])

colors = ['orange', 'purple', 'cyan']
markers = ['o', 's', '^']

# 图1: 3D轨迹
fig1 = plt.figure(figsize=(12, 9))
ax = fig1.add_subplot(111, projection='3d')

ax.plot(missile_positions[:, 0], missile_positions[:, 1], missile_positions[:, 2],
        'r-', linewidth=2, label=MISSILE_NAME, alpha=0.6)

for i, uav_name in enumerate(UAV_NAMES):
    ut = uav_trajectories[i]
    ax.plot(ut[:, 0], ut[:, 1], ut[:, 2], '-', color=colors[i], linewidth=2,
            label=f'{uav_name}', alpha=0.8)
    dp = all_det_pos[i]
    ax.scatter(*dp, c=colors[i], marker='*', s=200)

    u_s, v_s = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    sx = dp[0] + CLOUD_RADIUS * np.cos(u_s) * np.sin(v_s)
    sy = dp[1] + CLOUD_RADIUS * np.sin(u_s) * np.sin(v_s)
    sz = dp[2] + CLOUD_RADIUS * np.cos(v_s)
    ax.plot_wireframe(sx, sy, sz, color=colors[i], alpha=0.12)

ax.scatter(0, 200, 0, c='k', marker='^', s=120, label='真目标')
ax.scatter(0, 0, 0, c='gray', marker='x', s=80, label='假目标')
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
ax.set_title(f'问题4: 三机协同最优策略 (联合遮蔽 {best_val:.2f}s)', fontsize=13)
ax.legend(fontsize=8, loc='upper left')
ax.view_init(elev=25, azim=-45)
plt.tight_layout()
plt.savefig('figures/q4_3d_trajectory.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q4_3d_trajectory.png")


# 图2: 遮蔽时间线
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

for i in range(N_UAV):
    ax1.fill_between(time_axis, i, i + individual_states[i],
                      color=colors[i], alpha=0.5, label=UAV_NAMES[i])
ax1.set_xlabel('时间 (s)', fontsize=12)
ax1.set_ylabel('无人机', fontsize=12)
ax1.set_title('各无人机遮蔽状态', fontsize=13)
ax1.set_yticks([0.5, 1.5, 2.5])
ax1.set_yticklabels(UAV_NAMES)
ax1.set_ylim(0, N_UAV)
ax1.set_xlim(0, t_max)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle='--', alpha=0.3)

ax2.fill_between(time_axis, 0, shielded_combined.astype(float),
                  color='green', alpha=0.4, label='联合遮蔽')
ax2.plot(time_axis, shielded_combined.astype(float), 'g-', linewidth=1.5)

# 标记各遮蔽段
in_shield = False
start_t = None
for i, t in enumerate(time_axis):
    if shielded_combined[i] and not in_shield:
        in_shield = True
        start_t = t
    elif not shielded_combined[i] and in_shield:
        in_shield = False
        mid = (start_t + t) / 2
        ax2.text(mid, 0.5, f'{t-start_t:.1f}s', ha='center', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))

ax2.set_xlabel('时间 (s)', fontsize=12)
ax2.set_ylabel('遮蔽状态', fontsize=12)
ax2.set_title(f'联合遮蔽效果 (总时长 {best_val:.2f}s)', fontsize=13)
ax2.set_ylim(-0.1, 1.3)
ax2.set_xlim(0, t_max)
ax2.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/q4_shielding_timeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q4_shielding_timeline.png")


# 图3: PSO收敛曲线
fig3, ax = plt.subplots(figsize=(8, 5))
ax.plot(history, 'b-', linewidth=2)
ax.set_xlabel('迭代次数', fontsize=12)
ax.set_ylabel('最优联合遮蔽时长 (s)', fontsize=12)
ax.set_title('PSO收敛曲线', fontsize=13)
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('figures/q4_pso_convergence.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q4_pso_convergence.png")


# ============================================================
# 保存 result2.xlsx
# ============================================================
import openpyxl
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "投放策略"

headers = ['无人机', '航向角(°)', '飞行速度(m/s)', '投放时刻(s)',
           '起爆延时(s)', '起爆时刻(s)', '起爆点X(m)', '起爆点Y(m)', '起爆点Z(m)', '遮蔽时长(s)']
ws.append(headers)

for i, uav_name in enumerate(UAV_NAMES):
    angle, speed, drop_time, det_delay = joint_results[i]
    det_time = drop_time + det_delay
    dp = all_det_pos[i]
    total_i = np.sum(individual_states[i]) * dt_fine
    ws.append([uav_name, round(np.degrees(angle), 2), round(speed, 2),
               round(drop_time, 2), round(det_delay, 2), round(det_time, 2),
               round(dp[0], 1), round(dp[1], 1), round(dp[2], 1),
               round(total_i, 2)])

ws.append([])
ws.append(['联合遮蔽总时长(s)', round(best_val, 2)])
ws.append(['目标导弹', MISSILE_NAME])

wb.save('results/result2.xlsx')
print("[已保存] results/result2.xlsx")


with open('results/q4_results.txt', 'w', encoding='utf-8') as f:
    f.write("问题4: FY1/FY2/FY3各投1枚烟幕弹干扰M1\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"目标导弹: {MISSILE_NAME}\n\n")
    for i, uav_name in enumerate(UAV_NAMES):
        angle, speed, drop_time, det_delay = joint_results[i]
        total_i = np.sum(individual_states[i]) * dt_fine
        f.write(f"{uav_name}: 角={np.degrees(angle):.1f}° 速={speed:.1f}m/s "
                f"投t={drop_time:.2f}s 遮蔽={total_i:.2f}s\n")
    f.write(f"\n联合遮蔽总时长: {best_val:.2f} s\n")
