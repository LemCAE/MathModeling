"""
问题1 — FY1以120m/s朝向假目标飞行，1.5s投弹、3.6s起爆
计算对M1的有效遮蔽时长
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
    UAV_POS, MISSILE_POS, simulate_shielding, CLOUD_RADIUS,
    TARGET_POINTS
)

# ============================================================
# Q1: 固定参数
# ============================================================
UAV_NAME = 'FY1'
MISSILE_NAME = 'M1'
SPEED = 120.0  # m/s

# FY1朝向假目标(0,0,0)的初始方向
p0 = UAV_POS[UAV_NAME]
toward_decoy = -p0
angle = np.arctan2(toward_decoy[1], toward_decoy[0])  # 航向角

DROP_TIME = 1.5     # s
DETONATION_DELAY = 3.6  # s（投放后到起爆的时间）

print("=" * 60)
print("问题1: 烟幕干扰弹对M1的有效遮蔽时长")
print("=" * 60)
print(f"\n固定参数:")
print(f"  无人机: {UAV_NAME} → 朝向假目标飞行")
print(f"  飞行速度: {SPEED} m/s")
print(f"  航向角: {np.degrees(angle):.2f}°")
print(f"  投放时刻: t={DROP_TIME}s")
print(f"  起爆延时: {DETONATION_DELAY}s (t={DROP_TIME + DETONATION_DELAY:.1f}s起爆)")
print(f"  目标导弹: {MISSILE_NAME}")
print(f"  导弹初始位置: {MISSILE_POS[MISSILE_NAME]}")
print(f"  无人机初始位置: {UAV_POS[UAV_NAME]}")

# 执行仿真
periods, total_time, fly_time, det_pos, det_time = simulate_shielding(
    MISSILE_NAME, UAV_NAME, SPEED, angle,
    DROP_TIME, DETONATION_DELAY
)

print(f"\n{'='*60}")
print(f"仿真结果:")
print(f"  导弹总飞行时间: {fly_time:.2f} s")
print(f"  烟幕弹起爆位置: ({det_pos[0]:.1f}, {det_pos[1]:.1f}, {det_pos[2]:.1f}) m")
print(f"  起爆时刻: t={det_time:.1f} s")
print(f"  有效遮蔽时间段: {periods}")
print(f"  ** 有效遮蔽总时长: {total_time:.2f} s **")
print(f"  遮蔽覆盖率: {total_time/fly_time*100:.1f}%")
print(f"{'='*60}")

# ============================================================
# 可视化
# ============================================================

# 详细的时间步分析 - 遮蔽状态
dt_fine = 0.05
t_max = min(fly_time + 5, 80.0)
time_axis = np.arange(0, t_max, dt_fine)

from core import missile_trajectory, uav_trajectory, bomb_detonation_pos, cloud_center

# 获取轨迹函数
m_pos_fn, _, _ = missile_trajectory(MISSILE_NAME)
uav_pos_fn, uav_vel = uav_trajectory(UAV_NAME, SPEED, angle)
uav_drop_pos = uav_pos_fn(DROP_TIME)

shielded_states = []
missile_x, missile_y, missile_z = [], [], []
uav_x, uav_y, uav_z = [], [], []
cloud_x, cloud_y, cloud_z = [], [], []

for t in time_axis:
    m_pos = m_pos_fn(t)
    u_pos = uav_pos_fn(t)
    missile_x.append(m_pos[0])
    missile_y.append(m_pos[1])
    missile_z.append(m_pos[2])
    uav_x.append(u_pos[0])
    uav_y.append(u_pos[1])
    uav_z.append(u_pos[2])

    cloud_pos = cloud_center(det_pos, t, det_time)
    if cloud_pos is not None:
        cloud_x.append(cloud_pos[0])
        cloud_y.append(cloud_pos[1])
        cloud_z.append(cloud_pos[2])
    else:
        cloud_x.append(np.nan)
        cloud_y.append(np.nan)
        cloud_z.append(np.nan)

    if cloud_pos is not None and (t - det_time) <= 20.0:
        from core import is_shielding_effective
        s = 1.0 if is_shielding_effective(m_pos, cloud_pos) else 0.0
    else:
        s = 0.0
    shielded_states.append(s)


# 图1：3D轨迹可视化
fig1 = plt.figure(figsize=(10, 8))
ax = fig1.add_subplot(111, projection='3d')

# 导弹轨迹
ax.plot(missile_x, missile_y, missile_z, 'r-', linewidth=2, label=f'{MISSILE_NAME}轨迹', alpha=0.8)
ax.scatter(*MISSILE_POS[MISSILE_NAME], c='r', marker='v', s=80, label=f'{MISSILE_NAME}起点')

# 无人机轨迹
ax.plot(uav_x, uav_y, uav_z, 'b-', linewidth=2, label=f'{UAV_NAME}轨迹', alpha=0.8)
ax.scatter(*UAV_POS[UAV_NAME], c='b', marker='o', s=80, label=f'{UAV_NAME}起点')
ax.scatter(*uav_drop_pos, c='g', marker='s', s=100, label='投放点')

# 烟幕云团轨迹
cloud_valid = ~np.isnan(cloud_x)
if np.any(cloud_valid):
    cx = np.array(cloud_x)[cloud_valid]
    cy = np.array(cloud_y)[cloud_valid]
    cz = np.array(cloud_z)[cloud_valid]
    ax.plot(cx, cy, cz, 'g--', linewidth=2, label='云团中心轨迹', alpha=0.7)
    ax.scatter(*det_pos, c='orange', marker='*', s=200, label='起爆点')

# 真目标
theta = np.linspace(0, 2*np.pi, 20)
cx_t = 7.0 * np.cos(theta)
cy_t = 200.0 + 7.0 * np.sin(theta)
ax.plot(cx_t, cy_t, np.zeros_like(theta), 'k-', linewidth=2, label='真目标底圆')
ax.plot(cx_t, cy_t, np.full_like(theta, 10.0), 'k--', linewidth=1.5)
ax.scatter(0, 200, 0, c='k', marker='^', s=100)
ax.scatter(0, 0, 0, c='gray', marker='x', s=100, label='假目标')

# 起爆点的云团球体（示意）
u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
sx = det_pos[0] + CLOUD_RADIUS * np.cos(u) * np.sin(v)
sy = det_pos[1] + CLOUD_RADIUS * np.sin(u) * np.sin(v)
sz = det_pos[2] + CLOUD_RADIUS * np.cos(v)
ax.plot_wireframe(sx, sy, sz, color='orange', alpha=0.2)

ax.set_xlabel('X (m)', fontsize=12)
ax.set_ylabel('Y (m)', fontsize=12)
ax.set_zlabel('Z (m)', fontsize=12)
ax.set_title(f'问题1: 3D飞行轨迹与烟幕遮蔽 (有效遮蔽 {total_time:.2f}s)', fontsize=13)
ax.legend(loc='upper left', fontsize=9)
ax.view_init(elev=25, azim=-45)

plt.tight_layout()
plt.savefig('figures/q1_3d_trajectory.png', dpi=300, bbox_inches='tight')
plt.close()
print("\n[已保存] figures/q1_3d_trajectory.png")


# 图2：遮蔽状态时间图
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

# 子图1：遮蔽状态
ax1.fill_between(time_axis, 0, shielded_states,
                  where=[s > 0.5 for s in shielded_states],
                  color='green', alpha=0.4, label='有效遮蔽')
ax1.plot(time_axis, shielded_states, 'g-', linewidth=1.5)
ax1.axvline(x=det_time, color='orange', linestyle='--', linewidth=1.5, label=f'起爆 t={det_time:.1f}s')
ax1.axvline(x=det_time + 20, color='orange', linestyle=':', linewidth=1.5, label=f'失效 t={det_time+20:.1f}s')
ax1.set_xlabel('时间 (s)', fontsize=12)
ax1.set_ylabel('遮蔽状态', fontsize=12)
ax1.set_title('烟幕遮蔽状态随时间变化', fontsize=13)
ax1.set_ylim(-0.1, 1.3)
ax1.set_xlim(0, t_max)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle='--', alpha=0.4)

# 子图2：导弹高度与云团中心高度
heights_m = np.array(missile_z)
heights_c = np.array(cloud_z)
ax2.plot(time_axis, heights_m, 'r-', linewidth=2, label=f'{MISSILE_NAME}高度', alpha=0.8)
ax2.plot(time_axis, heights_c, 'g-', linewidth=2, label='云团中心高度', alpha=0.8)

# 标记遮蔽区间
for start, end in periods:
    ax2.axvspan(start, end, color='green', alpha=0.15)
    ax2.text((start+end)/2, ax2.get_ylim()[1]*0.9,
             f'{end-start:.1f}s', ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))

ax2.set_xlabel('时间 (s)', fontsize=12)
ax2.set_ylabel('高度 Z (m)', fontsize=12)
ax2.set_title('导弹与云团高度变化', fontsize=13)
ax2.legend(fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('figures/q1_shielding_timeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q1_shielding_timeline.png")


# 保存结果到文本文件
with open('results/q1_results.txt', 'w', encoding='utf-8') as f:
    f.write("问题1: 烟幕干扰弹对M1的有效遮蔽时长\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"无人机: {UAV_NAME}\n")
    f.write(f"飞行速度: {SPEED} m/s\n")
    f.write(f"朝向: 假目标方向 (航向角 {np.degrees(angle):.2f}°)\n")
    f.write(f"投放时刻: t={DROP_TIME}s\n")
    f.write(f"起爆延时: {DETONATION_DELAY}s\n\n")
    f.write(f"起爆位置: ({det_pos[0]:.1f}, {det_pos[1]:.1f}, {det_pos[2]:.1f}) m\n")
    f.write(f"起爆时刻: t={det_time:.1f}s\n\n")
    f.write(f"有效遮蔽时间段:\n")
    for start, end in periods:
        f.write(f"  {start:.2f}s → {end:.2f}s (持续 {end-start:.2f}s)\n")
    f.write(f"\n有效遮蔽总时长: {total_time:.2f} s\n")
