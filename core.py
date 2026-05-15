"""
核心物理与几何模块 — 烟幕干扰弹投放策略
3D运动学计算 + 空间遮蔽判定
"""
import numpy as np

# 常量
G = 9.8          # 重力加速度 m/s²
MISSILE_SPEED = 300.0   # 导弹速度 m/s
CLOUD_RADIUS = 10.0     # 烟幕云团有效半径 m
SINK_SPEED = 3.0        # 云团下沉速度 m/s
EFFECTIVE_DURATION = 20.0  # 有效遮蔽时间 s
UAV_SPEED_MIN = 70.0    # 无人机最小速度 m/s
UAV_SPEED_MAX = 140.0   # 无人机最大速度 m/s
DROP_INTERVAL = 1.0     # 同一无人机投弹最小间隔 s

# 真目标参数
TARGET_CENTER = np.array([0.0, 200.0, 0.0])  # 底面圆心
TARGET_RADIUS = 7.0     # 圆柱半径 m
TARGET_HEIGHT = 10.0    # 圆柱高度 m
DECOY_POS = np.array([0.0, 0.0, 0.0])       # 假目标（原点）

# 来袭导弹初始位置
MISSILE_POS = {
    'M1': np.array([20000.0, 0.0, 2000.0]),
    'M2': np.array([19000.0, 600.0, 2100.0]),
    'M3': np.array([18000.0, -600.0, 1900.0]),
}

# 无人机初始位置
UAV_POS = {
    'FY1': np.array([17800.0, 0.0, 1800.0]),
    'FY2': np.array([12000.0, 1400.0, 1400.0]),
    'FY3': np.array([6000.0, -3000.0, 700.0]),
    'FY4': np.array([11000.0, 2000.0, 1800.0]),
    'FY5': np.array([13000.0, -2000.0, 1300.0]),
}

# 离散化真目标的参考点（圆柱面上的关键点）
def get_target_points(n_angle=4, n_height=3):
    """生成真目标圆柱面上的离散参考点"""
    points = []
    # 中心轴上的点
    for k in range(n_height):
        z = TARGET_HEIGHT * k / (n_height - 1)
        points.append(np.array([0.0, 200.0, z]))
    # 圆柱边缘的点
    for k in range(n_height):
        z = TARGET_HEIGHT * k / (n_height - 1)
        for i in range(n_angle):
            theta = 2 * np.pi * i / n_angle
            x = TARGET_RADIUS * np.cos(theta)
            y = 200.0 + TARGET_RADIUS * np.sin(theta)
            points.append(np.array([x, y, z]))
    return np.array(points)

TARGET_POINTS = get_target_points()


def missile_trajectory(missile_name):
    """计算导弹飞行轨迹参数"""
    p0 = MISSILE_POS[missile_name].copy()
    direction = DECOY_POS - p0
    dist = np.linalg.norm(direction)
    unit_dir = direction / dist
    fly_time = dist / MISSILE_SPEED

    def position(t):
        t = np.clip(t, 0, fly_time)
        return p0 + MISSILE_SPEED * t * unit_dir

    return position, fly_time, unit_dir


def uav_trajectory(uav_name, speed, angle):
    """计算无人机飞行轨迹
    speed: 飞行速度 (m/s)
    angle: 航向角 (rad), 0=沿X正方向
    """
    p0 = UAV_POS[uav_name].copy()
    vel = np.array([speed * np.cos(angle), speed * np.sin(angle), 0.0])

    def position(t):
        return p0 + vel * t

    return position, vel


def bomb_detonation_pos(uav_pos_at_drop, uav_vel, fall_time):
    """计算烟幕弹起爆位置
    uav_pos_at_drop: 投放时无人机位置
    uav_vel: 投放时无人机速度
    fall_time: 自由下落时间 (s)
    """
    pos = uav_pos_at_drop + uav_vel * fall_time
    pos[2] -= 0.5 * G * fall_time ** 2
    return pos


def cloud_center(detonation_pos, t, detonation_time):
    """计算烟幕云团中心位置
    t: 当前时间
    detonation_time: 起爆时间
    """
    dt = t - detonation_time
    if dt < 0:
        return None
    return detonation_pos + np.array([0.0, 0.0, -SINK_SPEED * dt])


def point_to_line_distance(point, line_start, line_end):
    """计算点到线段的距离"""
    line_vec = line_end - line_start
    point_vec = point - line_start
    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-10:
        return np.linalg.norm(point_vec)

    t = np.dot(point_vec, line_vec) / (line_len ** 2)
    t = np.clip(t, 0.0, 1.0)
    projection = line_start + t * line_vec
    return np.linalg.norm(point - projection)


def is_shielding_effective(missile_pos, cloud_center_pos):
    """判断烟幕云团是否有效遮蔽真目标
    检查云团球体是否与导弹到目标点的视线相交
    """
    if cloud_center_pos is None:
        return False

    # 检查对所有目标参考点的遮蔽情况
    for target_pt in TARGET_POINTS:
        # 如果视线方向与云团方向相反，跳过
        d1 = np.linalg.norm(target_pt - missile_pos)
        d2 = np.linalg.norm(cloud_center_pos - missile_pos)

        dist = point_to_line_distance(cloud_center_pos, missile_pos, target_pt)

        # 检查垂足是否在线段上，以及距离是否小于云团半径
        if dist <= CLOUD_RADIUS:
            # 还需要确认云团在导弹和目标之间
            return True

    return False


def simulate_shielding(missile_name, uav_name, speed, angle,
                       drop_time, detonation_delay, t_end=120.0, dt=0.05):
    """模拟单枚烟幕弹对单枚导弹的遮蔽过程
    返回: (遮蔽时间段列表, 总遮蔽时长, 导弹飞行总时间)
    """
    # 导弹轨迹
    missile_pos_fn, fly_time, _ = missile_trajectory(missile_name)

    # 无人机轨迹
    uav_pos_fn, uav_vel = uav_trajectory(uav_name, speed, angle)

    # 投放位置
    uav_pos_at_drop = uav_pos_fn(drop_time)

    # 起爆位置
    det_pos = bomb_detonation_pos(uav_pos_at_drop, uav_vel, detonation_delay)
    det_time = drop_time + detonation_delay

    # 时间步进仿真
    shielding_periods = []
    in_shielding = False
    start_time = None

    time_points = np.arange(0, min(t_end, fly_time + 10), dt)

    for t in time_points:
        m_pos = missile_pos_fn(t)

        cloud_pos = cloud_center(det_pos, t, det_time)

        if cloud_pos is not None:
            age = t - det_time
            if age <= EFFECTIVE_DURATION:
                shielded = is_shielding_effective(m_pos, cloud_pos)
            else:
                shielded = False
        else:
            shielded = False

        if shielded and not in_shielding:
            in_shielding = True
            start_time = t
        elif not shielded and in_shielding:
            in_shielding = False
            shielding_periods.append((start_time, t))

    # 处理仍在遮蔽中的情况
    if in_shielding:
        shielding_periods.append((start_time, time_points[-1]))

    # 计算总遮蔽时间
    total_time = sum(end - start for start, end in shielding_periods)

    return shielding_periods, total_time, fly_time, det_pos, det_time
