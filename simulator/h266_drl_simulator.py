"""
H.266/VVC DRL Adaptive Optimization Simulator
ICCPR 2026 — Fernando May Fuentes (LJ2502204)
IPN UPIITA Mexico / Beihang University
"""
import numpy as np
import json, os, time
from dataclasses import dataclass

# ── Stochastic Process Models ──────────────────────────────────────────────

class VideoContentModel:
    """Markov chain for video content complexity (4 states)"""
    states = ['low', 'medium', 'high', 'scene_change']
    n = 4
    P = np.array([[0.70, 0.20, 0.05, 0.05],
                  [0.15, 0.60, 0.20, 0.05],
                  [0.05, 0.15, 0.70, 0.10],
                  [0.30, 0.30, 0.30, 0.10]])

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.state = 0

    def step(self):
        self.state = self.rng.choice(self.n, p=self.P[self.state])
        spatial  = [0.2, 0.5, 0.8, 0.6][self.state]
        temporal = [0.1, 0.4, 0.7, 0.9][self.state]
        return np.array([spatial, temporal], dtype=np.float32)

class ChannelModel:
    """Markov-modulated bandwidth & packet loss (3 states)"""
    states = ['good', 'fair', 'poor']
    n = 3
    P = np.array([[0.60, 0.30, 0.10],
                  [0.25, 0.50, 0.25],
                  [0.10, 0.30, 0.60]])
    bw = np.array([50.0, 15.0, 5.0])
    plr = np.array([0.001, 0.01, 0.05])

    def __init__(self, seed=43):
        self.rng = np.random.default_rng(seed)
        self.state = 1

    def step(self):
        self.state = self.rng.choice(self.n, p=self.P[self.state])
        bw = self.bw[self.state] + self.rng.normal(0, 2)
        return np.array([max(1, bw), self.plr[self.state]], dtype=np.float32)

# ── H.266 Encoding Environment ─────────────────────────────────────────────

class H266EncodingEnv:
    """
    MDP environment for adaptive H.266/VVC parameter selection.
    State (10-d): [spatial, temporal, bandwidth, plr, qp, gop_size,
                   buffer_occupancy, target_bitrate, latency_budget, residual]
    Action (9 discrete): 3 QP adjustments × 3 GOP types
    """
    QP_ADJ = [-3, 0, 3]
    GOP_TYPES = [1, 8, 32]
    N_ACTIONS = len(QP_ADJ) * len(GOP_TYPES)

    def __init__(self, seed=44, max_steps=50, volatile=False):
        self.video = VideoContentModel(seed)
        self.channel = ChannelModel(seed + 1)
        self.max_steps = max_steps
        self.volatile = volatile
        self.rng = np.random.default_rng(seed + 2)
        self.reset()

    def reset(self):
        self.step_count = 0
        self.qp = 32.0
        self.gop_size = 16.0
        self.buffer = 0.0
        self.video_features = np.array([0.3, 0.2], dtype=np.float32)
        self.channel_features = np.array([15.0, 0.01], dtype=np.float32)
        self.target_bitrate = 5000.0
        self.latency_budget = 100.0
        return self._get_state()

    def _get_state(self):
        return np.concatenate([
            self.video_features,
            self.channel_features,
            [self.qp / 51.0, self.gop_size / 32.0,
             self.buffer, self.target_bitrate / 20000.0,
             self.latency_budget / 200.0, self.step_count / self.max_steps]
        ]).astype(np.float32)

    def step(self, action_idx):
        self.step_count += 1

        qp_idx = action_idx // len(self.GOP_TYPES)
        gop_idx = action_idx % len(self.GOP_TYPES)

        self.qp = np.clip(self.qp + self.QP_ADJ[qp_idx], 0, 51)
        self.gop_size = float(self.GOP_TYPES[gop_idx])

        self.video_features = self.video.step()
        if self.volatile and self.rng.random() < 0.25:
            self.channel.state = self.rng.integers(0, 3)
        self.channel_features = self.channel.step()

        self.target_bitrate = self.channel_features[0] * 0.8
        self.latency_budget = max(30, 80 + self.rng.normal(0, 15))
        bitrate_mpbs = self._compute_bitrate()
        vmaf = self._compute_vmaf(actual_bitrate=bitrate_mpbs)
        latency = self._compute_latency()
        self.buffer = np.clip(self.buffer +
                              bitrate_mpbs / max(self.target_bitrate, 1) * 0.1 -
                              0.1 * (1 if bitrate_mpbs > self.target_bitrate else 0) +
                              self.rng.normal(0, 0.05), 0, 1)

        if self.target_bitrate > 0:
            bit_ratio = bitrate_mpbs / self.target_bitrate
        else:
            bit_ratio = 1e6
        over_penalty = 15 * max(0, bit_ratio - 1.0) ** 2
        under_bonus = 2 * max(0, 1.0 - bit_ratio) if bit_ratio < 0.5 else 0
        lat_penalty = 3 * max(0, (latency - self.latency_budget) / self.latency_budget) ** 2
        reward = vmaf - over_penalty + under_bonus - lat_penalty

        done = self.step_count >= self.max_steps
        info = dict(vmaf=vmaf, bitrate=bitrate_mpbs, latency=latency,
                    qp=self.qp, gop_size=self.gop_size,
                    channel_bw=self.channel_features[0])
        return self._get_state(), reward, done, info

    def _compute_vmaf(self, actual_bitrate=None):
        base = 93.0
        qp_penalty = max(0, (self.qp - 22) * 0.9)
        sp = self.video_features[0]
        tp = self.video_features[1]
        content_penalty = (sp * 3 + tp * 5)
        plr_penalty = self.channel_features[1] * 120
        gop_penalty = 3 if self.gop_size == 32 else (1 if self.gop_size == 16 else 0)
        vmaf = base - qp_penalty - content_penalty - plr_penalty - gop_penalty

        bw = self.channel_features[0]
        if actual_bitrate is not None and bw > 0.5:
            target = bw * 0.8
            ratio = actual_bitrate / target
            if ratio > 1.3:
                over_penalty = 20 * min(1, (ratio - 1.3) / 0.5)
                vmaf -= over_penalty
            elif ratio < 0.3:
                waste_penalty = 8 * (0.3 - ratio) / 0.3
                vmaf -= waste_penalty

        vmaf = vmaf * min(1, bw / 6.0)
        return np.clip(vmaf + np.random.normal(0, 0.2), 20, 98)

    def _compute_bitrate(self):
        base_bpp = 0.01 + (51 - self.qp) * 0.0015
        sp = self.video_features[0]
        tp = self.video_features[1]
        content_factor = 1 + sp * 0.2 + tp * 0.15
        gop_factor = 1.0 / np.sqrt(self.gop_size / 16)
        return base_bpp * content_factor * gop_factor * 200

    def _compute_latency(self):
        base = 20 + (51 - self.qp) * 1.5
        gop_factor = self.gop_size / 16
        return base * gop_factor + np.random.normal(0, 1)

# ── PPO Agent ──────────────────────────────────────────────────────────────

def mlp(sizes, activation='ReLU'):
    import torch.nn as nn
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(getattr(nn, activation)())
    return nn.Sequential(*layers)

class PPOBuffer:
    def __init__(self, obs_dim, act_dim, size, gamma=0.99, lam=0.95):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros(size, dtype=np.int64)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size

    def store(self, obs, act, rew, val, logp):
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.ptr += 1

    def finish_path(self, last_val=0):
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)
        gae = 0
        for t in reversed(range(len(rews) - 1)):
            delta = rews[t] + self.gamma * vals[t + 1] - vals[t]
            gae = delta + self.gamma * self.lam * gae
            self.adv_buf[self.path_start_idx + t] = gae
        self.ret_buf[path_slice] = self.adv_buf[path_slice] + self.val_buf[path_slice]
        self.path_start_idx = self.ptr

    def get(self):
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0
        adv_mean, adv_std = np.mean(self.adv_buf), np.std(self.adv_buf)
        self.adv_buf = (self.adv_buf - adv_mean) / (adv_std + 1e-8)
        return (self.obs_buf, self.act_buf, self.adv_buf, self.ret_buf, self.logp_buf)

class PPOAgent:
    def __init__(self, obs_dim, act_dim, lr=5e-4, clip_ratio=0.25,
                 train_iters=120, hidden_sizes=(256, 256), ent_coef=0.01):
        import torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.clip_ratio = clip_ratio
        self.train_iters = train_iters
        self.act_dim = act_dim
        self.ent_coef = ent_coef

        self.actor = mlp([obs_dim] + list(hidden_sizes) + [act_dim]).to(self.device)
        self.critic = mlp([obs_dim] + list(hidden_sizes) + [1]).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

    def forward(self, obs, action=None):
        import torch
        single = obs.ndim == 1
        if single:
            obs = obs[np.newaxis, :]
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.actor(obs_t)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            act = dist.sample()
        else:
            act = torch.as_tensor(action, dtype=torch.int64, device=self.device)
            if act.ndim == 0:
                act = act.unsqueeze(0)
        logp = dist.log_prob(act)
        val = self.critic(obs_t).squeeze(-1)
        act_np = act.cpu().numpy()
        val_np = val.cpu().detach().numpy()
        logp_np = logp.cpu().detach().numpy()
        if single:
            return int(act_np.item()), float(val_np.item()), float(logp_np.item())
        return act_np, val_np, logp_np

    def update(self, buf):
        import torch
        obs, act, adv, ret, logp_old = buf.get()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.int64, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        logp_t = torch.as_tensor(logp_old, dtype=torch.float32, device=self.device)

        for _ in range(self.train_iters):
            logits = self.actor(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            logp_new = dist.log_prob(act_t)
            ratio = torch.exp(logp_new - logp_t)
            clip_adv = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv_t
            loss_actor = -torch.min(ratio * adv_t, clip_adv).mean()

            val = self.critic(obs_t).squeeze(-1)
            loss_critic = ((val - ret_t) ** 2).mean()

            entropy = dist.entropy().mean()
            loss = loss_actor + loss_critic - self.ent_coef * entropy
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
            self.optimizer.step()

# ── Baselines ──────────────────────────────────────────────────────────────

def run_fixed_qp(env, qp=32, gop=16, n_episodes=30):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        while not done:
            a_idx = 1 * 3 + 1  # qp_adj=0 (QP=32), gop_idx=1 (GOP=8)
            s, r, done, info = env.step(a_idx)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
        rewards.append(ep_r)
    return dict(reward=np.mean(rewards), vmaf=np.mean(vmafs),
                bitrate=np.mean(bitrates), latency=np.mean(latencies))

def run_heuristic(env, n_episodes=30):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        while not done:
            bw = s[2]
            sp = s[0]
            if bw > 35:
                a_idx = 0 * 3 + 1  # low QP, GOP=8
            elif bw > 20:
                a_idx = 1 * 3 + 0  # mid QP, GOP=32
            elif bw > 8:
                a_idx = 1 * 3 + 1  # mid QP, GOP=8
            else:
                a_idx = 2 * 3 + 2  # high QP, GOP=32
            s, r, done, info = env.step(a_idx)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
        rewards.append(ep_r)
    return dict(reward=np.mean(rewards), vmaf=np.mean(vmafs),
                bitrate=np.mean(bitrates), latency=np.mean(latencies))

# ── Training ───────────────────────────────────────────────────────────────

def train_agent(env, seed=42, steps=10000):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)

    obs_dim = env.reset().shape[0]
    agent = PPOAgent(obs_dim, H266EncodingEnv.N_ACTIONS)
    buf = PPOBuffer(obs_dim, H266EncodingEnv.N_ACTIONS, steps)
    reward_history = []
    vmaf_history = []
    ep_rew = 0
    ep_len = 0
    ep_count = 0
    o = env.reset()

    for t in range(steps):
        a, v, logp = agent.forward(o)
        o2, r, d, info = env.step(a)
        buf.store(o, a, r, v, logp)
        ep_rew += r
        ep_len += 1
        o = o2

        if d or ep_len >= env.max_steps:
            _, v_last, _ = agent.forward(o2)
            buf.finish_path(v_last)
            reward_history.append(ep_rew)
            vmaf_history.append(np.mean([info['vmaf']]))
            ep_rew, ep_len = 0, 0
            ep_count += 1
            o = env.reset()

        if buf.ptr == steps:
            agent.update(buf)
            buf = PPOBuffer(obs_dim, H266EncodingEnv.N_ACTIONS, steps)

    return agent, np.array(reward_history), np.array(vmaf_history)

# ── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_agent(agent, env, n_episodes=30):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        while not done:
            a, _, _ = agent.forward(s)
            s, r, done, info = env.step(a)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
        rewards.append(ep_r)
    return dict(reward=np.mean(rewards), vmaf=np.mean(vmafs),
                bitrate=np.mean(bitrates), latency=np.mean(latencies))

# ── Figures ────────────────────────────────────────────────────────────────

def make_figures(agent, reward_hist, vmaf_hist, drl_res, fixed_res, heur_res,
                 output_dir='figures'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    window = 10

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(reward_hist, alpha=0.3, color='#2196F3', lw=0.5)
    if len(reward_hist) >= window:
        smooth = np.convolve(reward_hist, np.ones(window)/window, mode='valid')
        ax[0].plot(smooth, color='#1565C0', lw=2)
    ax[0].set_xlabel('Episode'); ax[0].set_ylabel('Episode Reward')
    ax[0].set_title('(a) Training Convergence'); ax[0].grid(True, alpha=0.3)

    ax[1].plot(vmaf_hist, alpha=0.3, color='#4CAF50', lw=0.5)
    if len(vmaf_hist) >= window:
        smooth = np.convolve(vmaf_hist, np.ones(window)/window, mode='valid')
        ax[1].plot(smooth, color='#2E7D32', lw=2)
    ax[1].set_xlabel('Episode'); ax[1].set_ylabel('Avg VMAF')
    ax[1].set_title('(b) Average VMAF per Episode'); ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig1_training.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    labels = ['DRL (PPO)', 'Fixed QP', 'Heuristic']
    vmaf_vals = [drl_res['vmaf'], fixed_res['vmaf'], heur_res['vmaf']]
    bit_vals = [drl_res['bitrate'], fixed_res['bitrate'], heur_res['bitrate']]
    lat_vals = [drl_res['latency'], fixed_res['latency'], heur_res['latency']]
    rew_vals = [drl_res['reward'], fixed_res['reward'], heur_res['reward']]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    colors = ['#1565C0', '#E65100', '#2E7D32']
    for ax, vals, title, yl in zip(axes.flat,
        [vmaf_vals, bit_vals, lat_vals, rew_vals],
        ['VMAF Score', 'Bitrate (Mbps)', 'Latency (ms)', 'Episode Reward'],
        ['VMAF', 'Mbps', 'ms', 'Reward']):
        bars = ax.bar(labels, vals, color=colors, width=0.5, edgecolor='white')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(title); ax.set_ylabel(yl); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig2_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    env_eval = H266EncodingEnv(seed=99)
    s = env_eval.reset()
    done = False
    states, actions, vmafs_t = [], [], []
    action_labels = ['Low QP\nGOP=32', 'Low QP\nGOP=8', 'Low QP\nGOP=1',
                     'Mid QP\nGOP=32', 'Mid QP\nGOP=8', 'Mid QP\nGOP=1',
                     'High QP\nGOP=32', 'High QP\nGOP=8', 'High QP\nGOP=1']
    while not done:
        a, _, _ = agent.forward(s)
        s2, r, d, info = env_eval.step(a)
        states.append(s2.copy())
        actions.append(a)
        vmafs_t.append(info['vmaf'])
        s = s2; done = d

    states = np.array(states)
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    t = np.arange(len(states))
    axes[0].plot(t, states[:, 0], label='Spatial Complexity', color='#E91E63')
    axes[0].plot(t, states[:, 1], label='Temporal Complexity', color='#9C27B0')
    axes[0].set_ylabel('Content Features'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[0].set_title('(a) Video Content Dynamics')

    axes[1].plot(t, states[:, 2], label='Bandwidth (Mbps)', color='#2196F3')
    axes[1].plot(t, states[:, 3], label='Packet Loss Rate', color='#FF5722')
    axes[1].set_ylabel('Channel Features'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[1].set_title('(b) Channel Conditions')

    action_cmap = plt.cm.viridis
    ax2 = axes[2]
    for i in range(H266EncodingEnv.N_ACTIONS):
        mask = np.array(actions) == i
        ax2.scatter(t[mask], np.array(actions)[mask], c=[action_cmap(i/H266EncodingEnv.N_ACTIONS)],
                    s=20, label=action_labels[i] if i in [0,4,8] else '')
    ax2.set_ylabel('Action'); ax2.set_yticks(range(H266EncodingEnv.N_ACTIONS))
    ax2.set_yticklabels(range(H266EncodingEnv.N_ACTIONS))
    ax2.set_title('(c) DRL Agent Actions'); ax2.grid(True, alpha=0.3)
    handles, labels = ax2.get_legend_handles_labels()
    if handles:
        ax2.legend(handles, labels, fontsize=7, loc='upper right')

    axes[3].plot(t, vmafs_t, color='#4CAF50', lw=1.5)
    axes[3].axhline(y=drl_res['vmaf'], color='#1565C0', ls='--', label=f'DRL Mean ({drl_res["vmaf"]:.1f})')
    axes[3].axhline(y=fixed_res['vmaf'], color='#E65100', ls='--', label=f'Fixed QP Mean ({fixed_res["vmaf"]:.1f})')
    axes[3].set_xlabel('Time Step'); axes[3].set_ylabel('VMAF')
    axes[3].set_title('(d) VMAF Trajectory'); axes[3].legend(); axes[3].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig3_adaptive.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Volatile comparison
    v_env = H266EncodingEnv(seed=200, volatile=True)
    v_drl = evaluate_agent(agent, v_env, n_episodes=30)
    v_fixed = run_fixed_qp(v_env, qp=32, gop=16, n_episodes=30)
    v_heuristic = run_heuristic(v_env, n_episodes=30)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3)
    width = 0.25
    v_vals = [v_drl['vmaf'], v_fixed['vmaf'], v_heuristic['vmaf']]
    bars = ax.bar(x - width, [drl_res['vmaf'], fixed_res['vmaf'], heur_res['vmaf']],
                  width, label='Standard', color=['#1565C0', '#E65100', '#2E7D32'], alpha=0.6)
    bars2 = ax.bar(x, v_vals, width, label='Volatile',
                   color=['#1565C0', '#E65100', '#2E7D32'], alpha=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(['DRL (PPO)', 'Fixed QP', 'Heuristic'])
    ax.set_ylabel('VMAF')
    ax.set_title('VMAF Comparison: Standard vs Volatile Channels')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for bar, v in zip(bars, [drl_res['vmaf'], fixed_res['vmaf'], heur_res['vmaf']]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{v:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar, v in zip(bars2, v_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{v:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig4_volatile.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    return dict(vmaf=drl_res['vmaf'], fixed_vmaf=fixed_res['vmaf'],
                heur_vmaf=heur_res['vmaf'],
                v_vmaf=v_drl['vmaf'], v_fixed_vmaf=v_fixed['vmaf'], v_heuristic_vmaf=v_heuristic['vmaf'])

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    import torch
    print("=" * 60)
    print("H.266/VVC DRL Adaptive Optimization Simulator")
    print("ICCPR 2026 — Fernando May Fuentes (LJ2502204)")
    print("=" * 60)

    output_dir = 'figures'
    os.makedirs(output_dir, exist_ok=True)

    print("\n[1/5] Training PPO agent...")
    t0 = time.time()
    env = H266EncodingEnv(seed=42)
    agent, reward_hist, vmaf_hist = train_agent(env, seed=42, steps=60000)
    train_time = time.time() - t0
    print(f"    Done in {train_time:.1f}s — {len(reward_hist)} episodes")

    print("\n[2/5] Evaluating DRL agent...")
    drl_res = evaluate_agent(agent, H266EncodingEnv(seed=100), n_episodes=30)

    print("\n[3/5] Running baselines...")
    fixed_res = run_fixed_qp(H266EncodingEnv(seed=100), qp=32, gop=16, n_episodes=30)
    heur_res = run_heuristic(H266EncodingEnv(seed=100), n_episodes=30)

    print("\n[4/5] Generating figures...")
    fig_results = make_figures(agent, reward_hist, vmaf_hist, drl_res, fixed_res, heur_res, output_dir)
    for f in os.listdir(output_dir):
        if f.endswith('.png'):
            print(f"    {output_dir}/{f}")

    print("\n[5/5] Saving metrics...")
    metrics = {
        'simulator': 'h266_drl_iccpr2026_package',
        'author': 'Fernando May Fuentes',
        'student_id': 'LJ2502204',
        'affiliation': 'IPN UPIITA / Beihang University',
        'conference': 'ICCPR 2026',
        'training': {
            'episodes': int(len(reward_hist)),
            'time_seconds': round(train_time, 1),
            'final_avg_reward': round(float(np.mean(reward_hist[-20:])), 2),
            'final_avg_vmaf': round(float(np.mean(vmaf_hist[-20:])), 2),
        },
        'results': {
            'drl_ppo': {
                'avg_reward': round(drl_res['reward'], 2),
                'avg_vmaf': round(drl_res['vmaf'], 2),
                'avg_bitrate_mbps': round(drl_res['bitrate'], 2),
                'avg_latency_ms': round(drl_res['latency'], 2),
            },
            'fixed_qp': {
                'avg_reward': round(fixed_res['reward'], 2),
                'avg_vmaf': round(fixed_res['vmaf'], 2),
                'avg_bitrate_mbps': round(fixed_res['bitrate'], 2),
                'avg_latency_ms': round(fixed_res['latency'], 2),
            },
            'heuristic': {
                'avg_reward': round(heur_res['reward'], 2),
                'avg_vmaf': round(heur_res['vmaf'], 2),
                'avg_bitrate_mbps': round(heur_res['bitrate'], 2),
                'avg_latency_ms': round(heur_res['latency'], 2),
            },
            'improvement_vmaf_vs_fixed': round(
                ((drl_res['vmaf'] - fixed_res['vmaf']) / fixed_res['vmaf']) * 100, 1),
            'improvement_vmaf_vs_heuristic': round(
                ((drl_res['vmaf'] - heur_res['vmaf']) / heur_res['vmaf']) * 100, 1),
            'volatile': {
                'drl_vmaf': round(fig_results['v_vmaf'], 2),
                'fixed_vmaf': round(fig_results['v_fixed_vmaf'], 2),
                'heuristic_vmaf': round(fig_results['v_heuristic_vmaf'], 2),
                'improvement_vs_fixed_volatile': round(
                    ((fig_results['v_vmaf'] - fig_results['v_fixed_vmaf']) / max(fig_results['v_fixed_vmaf'], 1)) * 100, 1),
                'improvement_vs_heuristic_volatile': round(
                    ((fig_results['v_vmaf'] - fig_results['v_heuristic_vmaf']) / max(fig_results['v_heuristic_vmaf'], 1)) * 100, 1),
            }
        }
    }
    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"    {output_dir}/metrics.json")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"DRL (PPO):     VMAF={drl_res['vmaf']:.2f}  Bitrate={drl_res['bitrate']:.2f}Mbps  "
          f"Latency={drl_res['latency']:.1f}ms  Reward={drl_res['reward']:.2f}")
    print(f"Fixed QP:      VMAF={fixed_res['vmaf']:.2f}  Bitrate={fixed_res['bitrate']:.2f}Mbps  "
          f"Latency={fixed_res['latency']:.1f}ms  Reward={fixed_res['reward']:.2f}")
    print(f"Heuristic:     VMAF={heur_res['vmaf']:.2f}  Bitrate={heur_res['bitrate']:.2f}Mbps  "
          f"Latency={heur_res['latency']:.1f}ms  Reward={heur_res['reward']:.2f}")
    print(f"VMAF improvement: +{metrics['results']['improvement_vmaf_vs_fixed']}% vs Fixed QP, "
          f"+{metrics['results']['improvement_vmaf_vs_heuristic']}% vs Heuristic")
    print(f"\nVolatile channel:")
    print(f"DRL (PPO):     VMAF={fig_results['v_vmaf']:.2f}")
    print(f"Fixed QP:      VMAF={fig_results['v_fixed_vmaf']:.2f}")
    print(f"Heuristic:     VMAF={fig_results['v_heuristic_vmaf']:.2f}")
    print(f"VMAF improvement: +{metrics['results']['volatile']['improvement_vs_fixed_volatile']}% vs Fixed QP, "
          f"+{metrics['results']['volatile']['improvement_vs_heuristic_volatile']}% vs Heuristic")
    print("=" * 60)

if __name__ == '__main__':
    main()
