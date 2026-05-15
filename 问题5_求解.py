"""
问题5 — 5架无人机每架至多3枚弹，干扰M1/M2/M3三枚导弹
任务分配 + 多弹时序优化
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
    UAV_POS, MISSILE_POS, UAV_SPEED_MIN, UAV_SPEED_MAX,
    CLOUD_RADIUS, EFFECTIVE_DURATION, DROP_INTERVAL,
    missile_trajectory, uav_trajectory, bomb_detonation_pos,
    cloud_center, is_shielding_effective, simulate_shielding
)
from optimizer import PSO

print("=" * 60)
print("问题5: 5架无人机拦截3枚来袭导弹")
print("=" * 60)

ALL_UAVS = ['FY1', 'FY2', 'FY3', 'FY4', 'FY5']
ALL_MISSILES = ['M1', 'M2', 'M3']
MAX_BOMBS_PER_UAV = 3

# ============================================================
# 任务分配策略
# ============================================================
print("\n[步骤1] 任务分配")

# 计算各无人机到各导弹初始位置的距离
print("\n  无人机→导弹初始距离 (km):")
dist_matrix = {}
for uav_name in ALL_UAVS:
    uav_p = UAV_POS[uav_name]
    row = []
    for missile_name in ALL_MISSILES:
        m_p = MISSILE_POS[missile_name]
        dist = np.linalg.norm(uav_p - m_p)
        dist_matrix[(uav_name, missile_name)] = dist
        row.append(dist)
    print(f"    {uav_name}: {[f'{d/1000:.1f}' for d in row]}")

# 简单分配策略: 将3架最近无人机分配给各导弹，剩余2架作为补充
# 对每枚导弹，选最近的无人机
assigned = {}  # missile -> list of (uav, n_bombs)
used_uavs = set()

for missile_name in ALL_MISSILES:
    # 找未分配的最近无人机
    candidates = [(u, dist_matrix[(u, missile_name)])
                  for u in ALL_UAVS if u not in used_uavs]
    candidates.sort(key=lambda x: x[1])

    if candidates:
        best_uav = candidates[0][0]
        # 给每枚导弹分配 1~2 架无人机
        n_bombs = 3 if missile_name == 'M1' else 2
        assigned.setdefault(missile_name, [])
        assigned[missile_name].append((best_uav, n_bombs))
        used_uavs.add(best_uav)

# 分配剩余无人机
remaining = [u for u in ALL_UAVS if u not in used_uavs]
for uav_name in remaining:
    # 分配给距离最近的导弹
    best_m = min(ALL_MISSILES, key=lambda m: dist_matrix[(uav_name, m)])
    assigned[best_m].append((uav_name, 2))

print(f"\n  分配结果:")
for m, uavs in assigned.items():
    print(f"    {m}: {uavs}")

# ============================================================
# 对每个导弹-无人机对，优化单弹策略
# ============================================================
print("\n[步骤2] 优化各无人机投放策略")

uav_plans = {}  # (uav, missile) -> list of (angle, speed, drop_time, det_delay)

for missile_name, uav_list in assigned.items():
    print(f"\n  --- 目标 {missile_name} ---")
    for uav_name, n_bombs in uav_list:
        print(f"\n    优化 {uav_name}→{missile_name} ({n_bombs}弹)...")

        bounds = [(0, 2*np.pi), (UAV_SPEED_MIN, UAV_SPEED_MAX),
                  (0.0, 25.0), (0.5, 12.0)]

        if n_bombs == 1:
            def make_f(m, u):
                def f(p):
                    _, total, _, _, _ = simulate_shielding(m, u, p[1], p[0], p[2], p[3])
                    return total
                return f

            pso = PSO(n_particles=30, n_iter=50, bounds=bounds, seed=abs(hash(f"{uav_name}_{missile_name}")) % (2**32))
            best, val, _ = pso.optimize(make_f(missile_name, uav_name), verbose=False)
            uav_plans[(uav_name, missile_name)] = [(best[0], best[1], best[2], best[3])]
            print(f"      θ={np.degrees(best[0]):.1f}° v={best[1]:.1f}m/s "
                  f"t_drop={best[2]:.2f}s Δt={best[3]:.2f}s → {val:.2f}s")

        elif n_bombs == 2:
            # 2弹: [θ, v, t_drop_0, Δt_0, t_drop_1, Δt_1]
            b2 = bounds + [(1.0, 28.0), (0.5, 12.0)]

            def make_f2(m, u):
                def f(p):
                    try:
                        dt = 0.05
                        fn, ft, _ = missile_trajectory(m)
                        uf, uv = uav_trajectory(u, p[1], p[0])
                        tm = min(ft+5, 85.0)
                        ta = np.arange(0, tm, dt)
                        # 确保投放间隔
                        if p[4] - p[2] < DROP_INTERVAL:
                            return 0.0
                        shielded = np.zeros_like(ta, dtype=bool)
                        for k in range(2):
                            td = p[2+2*k]; dd = p[3+2*k]; dtm = td+dd
                            dp = bomb_detonation_pos(uf(td), uv, dd)
                            for j, t in enumerate(ta):
                                cp = cloud_center(dp, t, dtm)
                                if cp is not None and (t-dtm) <= EFFECTIVE_DURATION:
                                    if is_shielding_effective(fn(t), cp):
                                        shielded[j] = True
                        return np.sum(shielded)*dt
                    except: return 0.0
                return f

            pso = PSO(n_particles=40, n_iter=60, bounds=b2, seed=abs(hash(f"{uav_name}_{missile_name}_2")) % (2**32))
            best, val, _ = pso.optimize(make_f2(missile_name, uav_name), verbose=False)
            plans = [(best[0], best[1], best[2], best[3]),
                     (best[0], best[1], best[4], best[5])]
            uav_plans[(uav_name, missile_name)] = plans
            print(f"      θ={np.degrees(best[0]):.1f}° v={best[1]:.1f}m/s → {val:.2f}s")

        else:  # 3弹
            b3 = bounds + [(1.0, 28.0), (0.5, 12.0), (2.0, 31.0), (0.5, 12.0)]

            def make_f3(m, u):
                def f(p):
                    try:
                        dt = 0.05
                        fn, ft, _ = missile_trajectory(m)
                        uf, uv = uav_trajectory(u, p[1], p[0])
                        tm = min(ft+5, 85.0)
                        ta = np.arange(0, tm, dt)
                        tds = [p[2], p[4], p[6]]
                        for k in range(1, 3):
                            if tds[k] - tds[k-1] < DROP_INTERVAL:
                                return 0.0
                        shielded = np.zeros_like(ta, dtype=bool)
                        for k in range(3):
                            td = p[2+2*k]; dd = p[3+2*k]; dtm = td+dd
                            dp = bomb_detonation_pos(uf(td), uv, dd)
                            for j, t in enumerate(ta):
                                cp = cloud_center(dp, t, dtm)
                                if cp is not None and (t-dtm) <= EFFECTIVE_DURATION:
                                    if is_shielding_effective(fn(t), cp):
                                        shielded[j] = True
                        return np.sum(shielded)*dt
                    except: return 0.0
                return f

            pso = PSO(n_particles=50, n_iter=80, bounds=b3, seed=abs(hash(f"{uav_name}_{missile_name}_3")) % (2**32))
            best, val, _ = pso.optimize(make_f3(missile_name, uav_name), verbose=False)
            plans = [(best[0], best[1], best[2], best[3]),
                     (best[0], best[1], best[4], best[5]),
                     (best[0], best[1], best[6], best[7])]
            uav_plans[(uav_name, missile_name)] = plans
            print(f"      θ={np.degrees(best[0]):.1f}° v={best[1]:.1f}m/s → {val:.2f}s")


# ============================================================
# 联合仿真评估
# ============================================================
print(f"\n{'='*60}")
print("[步骤3] 联合仿真评估")

all_results = {}
dt_fine = 0.05

for missile_name in ALL_MISSILES:
    m_pos_fn, fly_time, _ = missile_trajectory(missile_name)
    t_max = min(fly_time + 5, 85.0)
    time_axis = np.arange(0, t_max, dt_fine)
    missile_traj = np.array([m_pos_fn(t) for t in time_axis])

    shielded = np.zeros_like(time_axis, dtype=bool)
    bomb_info = []

    for uav_name, n_bombs in assigned.get(missile_name, []):
        key = (uav_name, missile_name)
        if key not in uav_plans:
            continue
        plans = uav_plans[key]

        for k, (angle, speed, drop_time, det_delay) in enumerate(plans):
            uav_pos_fn, uav_vel = uav_trajectory(uav_name, speed, angle)
            uav_at_drop = uav_pos_fn(drop_time)
            det_pos = bomb_detonation_pos(uav_at_drop, uav_vel, det_delay)
            det_time = drop_time + det_delay

            # 计算该弹遮蔽时间段
            in_shield = False
            start_t = None
            bomb_shielded = np.zeros_like(time_axis, dtype=bool)

            for j, t in enumerate(time_axis):
                cloud_pos = cloud_center(det_pos, t, det_time)
                if cloud_pos is not None and (t - det_time) <= EFFECTIVE_DURATION:
                    s = is_shielding_effective(missile_traj[j], cloud_pos)
                else:
                    s = False
                bomb_shielded[j] = s
                if s:
                    shielded[j] = True

            bomb_total = np.sum(bomb_shielded) * dt_fine
            bomb_info.append({
                'uav': uav_name, 'missile': missile_name,
                'bomb_idx': k+1,
                'angle': angle, 'speed': speed,
                'drop_time': drop_time, 'det_delay': det_delay,
                'det_time': det_time, 'det_pos': det_pos,
                'shielding_time': bomb_total,
                'shielded': bomb_shielded
            })

    total = np.sum(shielded) * dt_fine

    # 合并时间段
    periods = []
    in_shield = False
    start_t = None
    for j, t in enumerate(time_axis):
        if shielded[j] and not in_shield:
            in_shield = True
            start_t = t
        elif not shielded[j] and in_shield:
            in_shield = False
            periods.append((start_t, t))
    if in_shield:
        periods.append((start_t, time_axis[-1]))

    all_results[missile_name] = {
        'missile_traj': missile_traj,
        'time_axis': time_axis,
        'shielded': shielded,
        'total': total,
        'periods': periods,
        'bomb_info': bomb_info,
        'fly_time': fly_time
    }

    print(f"\n  {missile_name}: 遮蔽时长 {total:.2f}s / 飞行时间 {fly_time:.2f}s "
          f"({total/fly_time*100:.1f}%)")
    for bi in bomb_info:
        print(f"    {bi['uav']}弹{bi['bomb_idx']}: {bi['shielding_time']:.2f}s")


# ============================================================
# 可视化
# ============================================================
print(f"\n[步骤4] 生成可视化图表")

# 图1: 全局3D轨迹
fig1 = plt.figure(figsize=(14, 10))
ax = fig1.add_subplot(111, projection='3d')

missile_colors = {'M1': 'r', 'M2': 'darkred', 'M3': 'salmon'}
uav_colors = {'FY1': 'blue', 'FY2': 'purple', 'FY3': 'cyan',
              'FY4': 'green', 'FY5': 'orange'}
bomb_markers = ['*', 'D', 'h']

# 绘制导弹轨迹
for missile_name in ALL_MISSILES:
    res = all_results[missile_name]
    traj = res['missile_traj']
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
            '-', color=missile_colors[missile_name], linewidth=2,
            label=f'{missile_name}', alpha=0.6)
    ax.scatter(*MISSILE_POS[missile_name], c=missile_colors[missile_name],
               marker='v', s=80)

# 绘制无人机和炸弹
for missile_name in ALL_MISSILES:
    for bi in all_results[missile_name]['bomb_info']:
        uav_name = bi['uav']
        uav_col = uav_colors.get(uav_name, 'gray')
        dp = bi['det_pos']

        # 起爆点
        ax.scatter(*dp, c=uav_col, marker='*', s=150)

        # 云团球体
        u_s, v_s = np.mgrid[0:2*np.pi:15j, 0:np.pi:8j]
        sx = dp[0] + CLOUD_RADIUS * np.cos(u_s) * np.sin(v_s)
        sy = dp[1] + CLOUD_RADIUS * np.sin(u_s) * np.sin(v_s)
        sz = dp[2] + CLOUD_RADIUS * np.cos(v_s)
        ax.plot_wireframe(sx, sy, sz, color=uav_col, alpha=0.1)

ax.scatter(0, 200, 0, c='k', marker='^', s=150, label='真目标')
ax.scatter(0, 0, 0, c='gray', marker='x', s=80, label='假目标')

ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
ax.set_title('问题5: 全局3D轨迹与烟幕云团', fontsize=14)
ax.legend(fontsize=8, loc='upper left')
ax.view_init(elev=20, azim=-50)
plt.tight_layout()
plt.savefig('figures/q5_global_3d.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q5_global_3d.png")


# 图2: 各导弹遮蔽时间线
fig2, axes = plt.subplots(3, 1, figsize=(12, 10))

missile_shield_colors = {'M1': 'crimson', 'M2': 'darkorange', 'M3': 'forestgreen'}

for idx, missile_name in enumerate(ALL_MISSILES):
    ax = axes[idx]
    res = all_results[missile_name]
    ta = res['time_axis']
    sh = res['shielded']

    ax.fill_between(ta, 0, sh.astype(float),
                    color=missile_shield_colors[missile_name], alpha=0.35)
    ax.plot(ta, sh.astype(float), '-', color=missile_shield_colors[missile_name], linewidth=1.5)

    for s, e in res['periods']:
        ax.axvspan(s, e, color=missile_shield_colors[missile_name], alpha=0.15)
        ax.text((s+e)/2, 0.5, f'{e-s:.1f}s', ha='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor=missile_shield_colors[missile_name], alpha=0.2))

    ax.set_xlabel('时间 (s)', fontsize=11)
    ax.set_ylabel(f'{missile_name}遮蔽状态', fontsize=11)
    ax.set_title(f'{missile_name} — 遮蔽时长 {res["total"]:.2f}s / {res["fly_time"]:.2f}s',
                 fontsize=12)
    ax.set_ylim(-0.1, 1.3)
    ax.set_xlim(0, max(res['time_axis']))
    ax.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/q5_shielding_timelines.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q5_shielding_timelines.png")


# 图3: 汇总柱状图
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

missile_names = ALL_MISSILES
totals = [all_results[m]['total'] for m in missile_names]
fly_times = [all_results[m]['fly_time'] for m in missile_names]
coverages = [t/f*100 for t, f in zip(totals, fly_times)]

bars1 = ax1.bar(missile_names, totals, color=['crimson', 'darkorange', 'forestgreen'], alpha=0.7)
ax1.set_xlabel('导弹', fontsize=12)
ax1.set_ylabel('有效遮蔽时长 (s)', fontsize=12)
ax1.set_title('各导弹遮蔽时长', fontsize=13)
for bar, val in zip(bars1, totals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.2f}s', ha='center', fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

bars2 = ax2.bar(missile_names, coverages, color=['crimson', 'darkorange', 'forestgreen'], alpha=0.7)
ax2.set_xlabel('导弹', fontsize=12)
ax2.set_ylabel('遮蔽覆盖率 (%)', fontsize=12)
ax2.set_title('遮蔽覆盖率', fontsize=13)
for bar, val in zip(bars2, coverages):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/q5_summary_bars.png', dpi=300, bbox_inches='tight')
plt.close()
print("[已保存] figures/q5_summary_bars.png")


# ============================================================
# 保存 result3.xlsx
# ============================================================
import openpyxl
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "投放策略"

headers = ['导弹', '无人机', '弹序号', '航向角(°)', '飞行速度(m/s)',
           '投放时刻(s)', '起爆延时(s)', '起爆时刻(s)',
           '起爆点X(m)', '起爆点Y(m)', '起爆点Z(m)', '单弹遮蔽(s)']
ws.append(headers)

for missile_name in ALL_MISSILES:
    for bi in all_results[missile_name]['bomb_info']:
        ws.append([bi['missile'], bi['uav'], bi['bomb_idx'],
                   round(np.degrees(bi['angle']), 2), round(bi['speed'], 2),
                   round(bi['drop_time'], 2), round(bi['det_delay'], 2),
                   round(bi['det_time'], 2),
                   round(bi['det_pos'][0], 1), round(bi['det_pos'][1], 1),
                   round(bi['det_pos'][2], 1), round(bi['shielding_time'], 2)])

ws.append([])
for missile_name in ALL_MISSILES:
    ws.append([f'{missile_name}合计遮蔽(s)', round(all_results[missile_name]['total'], 2)])

wb.save('results/result3.xlsx')
print("[已保存] results/result3.xlsx")


# 保存文本结果
with open('results/q5_results.txt', 'w', encoding='utf-8') as f:
    f.write("问题5: 5架无人机拦截3枚来袭导弹\n")
    f.write("=" * 50 + "\n\n")
    f.write("任务分配:\n")
    for m, uavs in assigned.items():
        f.write(f"  {m}: {uavs}\n")
    f.write("\n详细结果:\n")
    for missile_name in ALL_MISSILES:
        res = all_results[missile_name]
        f.write(f"\n--- {missile_name} ---\n")
        f.write(f"  导弹飞行时间: {res['fly_time']:.2f}s\n")
        for bi in res['bomb_info']:
            f.write(f"  {bi['uav']}弹{bi['bomb_idx']}: 角={np.degrees(bi['angle']):.1f}° "
                    f"速={bi['speed']:.1f}m/s 投t={bi['drop_time']:.2f}s "
                    f"遮蔽={bi['shielding_time']:.2f}s\n")
        f.write(f"  有效遮蔽总时长: {res['total']:.2f}s\n")
        f.write(f"  遮蔽覆盖率: {res['total']/res['fly_time']*100:.1f}%\n")
