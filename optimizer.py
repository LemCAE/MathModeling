"""
PSO优化器 — 用于烟幕弹投放策略优化
"""
import numpy as np


class PSO:
    """粒子群优化算法"""

    def __init__(self, n_particles=40, n_iter=80, w=0.7, c1=1.5, c2=1.5,
                 bounds=None, seed=42):
        self.n_particles = n_particles
        self.n_iter = n_iter
        self.w = w          # 惯性权重
        self.c1 = c1        # 个体学习因子
        self.c2 = c2        # 社会学习因子
        self.bounds = bounds  # [(min, max), ...]
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.n_dim = len(bounds)
        self._init_swarm()

    def _init_swarm(self):
        """初始化粒子群"""
        self.positions = np.zeros((self.n_particles, self.n_dim))
        self.velocities = np.zeros((self.n_particles, self.n_dim))

        for i in range(self.n_dim):
            lo, hi = self.bounds[i]
            self.positions[:, i] = self.rng.uniform(lo, hi, self.n_particles)
            scale = (hi - lo) * 0.2
            self.velocities[:, i] = self.rng.uniform(-scale, scale, self.n_particles)

        self.pbest_pos = self.positions.copy()
        self.pbest_val = np.full(self.n_particles, -np.inf)

        self.gbest_pos = self.positions[0].copy()
        self.gbest_val = -np.inf

        self.history = []

    def seed_particles(self, seed_params, n_seed=5, noise_scale=0.1):
        """用已知解种子化部分粒子"""
        n_seed = min(n_seed, self.n_particles)
        for i in range(n_seed):
            noise = np.random.RandomState(i * 7 + 13).uniform(
                -noise_scale, noise_scale, size=self.n_dim)
            candidate = np.array(seed_params) * (1 + noise)
            for d in range(self.n_dim):
                lo, hi = self.bounds[d]
                candidate[d] = np.clip(candidate[d], lo, hi)
            self.positions[i] = candidate

    def _clip_bounds(self):
        """将粒子位置限制在边界内"""
        for i in range(self.n_dim):
            lo, hi = self.bounds[i]
            self.positions[:, i] = np.clip(self.positions[:, i], lo, hi)

    def optimize(self, fitness_func, verbose=True):
        """执行优化"""
        for it in range(self.n_iter):
            # 评估适应度
            for i in range(self.n_particles):
                val = fitness_func(self.positions[i])
                if val > self.pbest_val[i]:
                    self.pbest_val[i] = val
                    self.pbest_pos[i] = self.positions[i].copy()
                if val > self.gbest_val:
                    self.gbest_val = val
                    self.gbest_pos = self.positions[i].copy()

            self.history.append(self.gbest_val)

            if verbose and (it + 1) % 10 == 0:
                print(f"  PSO 迭代 {it+1}/{self.n_iter}, 最佳适应度: {self.gbest_val:.4f}")

            # 更新速度和位置
            r1 = self.rng.random((self.n_particles, self.n_dim))
            r2 = self.rng.random((self.n_particles, self.n_dim))

            self.velocities = (self.w * self.velocities
                               + self.c1 * r1 * (self.pbest_pos - self.positions)
                               + self.c2 * r2 * (self.gbest_pos - self.positions))

            self.positions = self.positions + self.velocities
            self._clip_bounds()

        return self.gbest_pos, self.gbest_val, self.history
