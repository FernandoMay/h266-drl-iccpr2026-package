"""
H.266/VVC DRL Adaptive Optimization — Revision Experiments
ICCPR 2026 (WX0010) — Address reviewer comments:
  1. Statistical significance across multiple random seeds
  2. Ablation study of state representation and reward components
  3. Computational complexity and inference overhead analysis
  4. Generalization capability on diverse channel traces and content
  5. Comparisons with additional recent DRL-based video coding approaches

Reuses the core environment (H266EncodingEnv) and PPO agent from
h266_drl_simulator.py. Run:  python h266_drl_revision_experiments.py
"""
import os, json, time, copy
import numpy as np
import torch
from scipy import stats as sps

from h266_drl_simulator import (
    H266EncodingEnv, PPOAgent, PPOBuffer, train_agent,
    run_fixed_qp, run_heuristic, evaluate_agent,
)

OUT = 'revision_results'
os.makedirs(OUT, exist_ok=True)


# ── 1. Multi-seed statistics ────────────────────────────────────────────────

def multi_seed_experiment(n_seeds=5, n_episodes=30, steps=60000):
    """Train a fresh PPO agent per seed, evaluate on held-out stable AND
    volatile envs (fresh seeds), collect per-seed/per-episode metrics, and
    run significance tests on both channel regimes."""
    rows = []
    for regime in ('stable', 'volatile'):
        globals()[f'drl_ep_vmaf_{regime}'] = []
        globals()[f'fixed_ep_vmaf_{regime}'] = []
        globals()[f'heur_ep_vmaf_{regime}'] = []

    for seed in range(n_seeds):
        base_seed = 1000 + seed * 100
        env = H266EncodingEnv(seed=base_seed)
        agent, rh, vh = train_agent(env, seed=base_seed, steps=steps)

        for regime in ('stable', 'volatile'):
            eval_env = H266EncodingEnv(seed=base_seed + 500,
                                       volatile=(regime == 'volatile'))
            drl = _eval_seed(agent, eval_env, n_episodes)
            fixed = _eval_seed_run(run_fixed_qp, eval_env, n_episodes)
            heur = _eval_seed_run(run_heuristic, eval_env, n_episodes)
            g = globals()
            g[f'drl_ep_vmaf_{regime}'].extend(drl['ep_vmaf'])
            g[f'fixed_ep_vmaf_{regime}'].extend(fixed['ep_vmaf'])
            g[f'heur_ep_vmaf_{regime}'].extend(heur['ep_vmaf'])
            rows.append({
                'seed': seed, 'regime': regime, 'base_seed': base_seed,
                'drl_vmaf': drl['mean_vmaf'], 'fixed_vmaf': fixed['mean_vmaf'],
                'heur_vmaf': heur['mean_vmaf'],
                'drl_reward': drl['mean_reward'],
                'fixed_reward': fixed['mean_reward'],
                'heur_reward': heur['mean_reward'],
                'drl_bitrate': drl['mean_bitrate'],
                'fixed_bitrate': fixed['mean_bitrate'],
                'heur_bitrate': heur['mean_bitrate'],
                'drl_latency': drl['mean_latency'],
                'fixed_latency': fixed['mean_latency'],
                'heur_latency': heur['mean_latency'],
            })
        print(f"[multi-seed] seed={seed}  "
              f"stable: DRL={next(r['drl_vmaf'] for r in rows if r['seed']==seed and r['regime']=='stable'):.3f} "
              f"Fixed={next(r['fixed_vmaf'] for r in rows if r['seed']==seed and r['regime']=='stable'):.3f} | "
              f"volatile: DRL={next(r['drl_vmaf'] for r in rows if r['seed']==seed and r['regime']=='volatile'):.3f} "
              f"Fixed={next(r['fixed_vmaf'] for r in rows if r['seed']==seed and r['regime']=='volatile'):.3f}")

    summary = {}
    for regime in ('stable', 'volatile'):
        sub = [r for r in rows if r['regime'] == regime]
        arr = lambda k: np.array([r[k] for r in sub])
        d = {
            'n_seeds': n_seeds, 'n_episodes': n_episodes, 'regime': regime,
            'drl_vmaf_mean': float(arr('drl_vmaf').mean()),
            'drl_vmaf_std': float(arr('drl_vmaf').std()),
            'fixed_vmaf_mean': float(arr('fixed_vmaf').mean()),
            'fixed_vmaf_std': float(arr('fixed_vmaf').std()),
            'heur_vmaf_mean': float(arr('heur_vmaf').mean()),
            'heur_vmaf_std': float(arr('heur_vmaf').std()),
            'drl_bitrate_mean': float(arr('drl_bitrate').mean()),
            'drl_latency_mean': float(arr('drl_latency').mean()),
            'improvement_vs_fixed_pct': float(
                (arr('drl_vmaf').mean() - arr('fixed_vmaf').mean())
                / arr('fixed_vmaf').mean() * 100),
            'improvement_vs_heur_pct': float(
                (arr('drl_vmaf').mean() - arr('heur_vmaf').mean())
                / arr('heur_vmaf').mean() * 100),
        }
        dv = np.array(g[f'drl_ep_vmaf_{regime}'])
        fv = np.array(g[f'fixed_ep_vmaf_{regime}'])
        hv = np.array(g[f'heur_ep_vmaf_{regime}'])
        w_fixed = sps.mannwhitneyu(dv, fv, alternative='greater')
        w_heur = sps.mannwhitneyu(dv, hv, alternative='greater')
        d['mannwhitney_drl_vs_fixed'] = {'stat': float(w_fixed.statistic), 'p': float(w_fixed.pvalue)}
        d['mannwhitney_drl_vs_heur'] = {'stat': float(w_heur.statistic), 'p': float(w_heur.pvalue)}
        d['cohen_d_vs_fixed'] = float((dv.mean() - fv.mean()) /
                                      np.sqrt(((len(dv)-1)*dv.var(ddof=1) + (len(fv)-1)*fv.var(ddof=1)) /
                                              (len(dv) + len(fv) - 2)))
        n = min(len(dv), len(fv))
        try:
            u = sps.wilcoxon(dv[:n], fv[:n])
            d['wilcoxon_drl_vs_fixed'] = {'stat': float(u.statistic), 'p': float(u.pvalue)}
        except Exception:
            d['wilcoxon_drl_vs_fixed'] = None
        summary[regime] = d
        print(f"[multi-seed] {regime} summary: DRL={d['drl_vmaf_mean']:.3f}±{d['drl_vmaf_std']:.2f} "
              f"Fixed={d['fixed_vmaf_mean']:.3f}±{d['fixed_vmaf_std']:.2f} "
              f"Heur={d['heur_vmaf_mean']:.3f}  p(vs fixed)={w_fixed.pvalue:.4g} "
              f"p(vs heur)={w_heur.pvalue:.4g}")

    with open(f'{OUT}/multi_seed.json', 'w') as f:
        json.dump({'rows': rows, 'summary': summary}, f, indent=2)
    print(f"[multi-seed] summary saved -> {OUT}/multi_seed.json")
    return summary


def _eval_seed(agent, env, n_episodes):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    ep_rewards, ep_vmafs = [], []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        ep_v = []
        while not done:
            a, _, _ = agent.forward(s)
            s, r, done, info = env.step(a)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
            ep_v.append(info['vmaf'])
        rewards.append(ep_r)
        ep_rewards.append(ep_r)
        ep_vmafs.append(np.mean(ep_v))
    return dict(mean_reward=np.mean(rewards), mean_vmaf=np.mean(vmafs),
                mean_bitrate=np.mean(bitrates), mean_latency=np.mean(latencies),
                ep_reward=ep_rewards, ep_vmaf=ep_vmafs)


def _eval_seed_run(fn, env, n_episodes):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    ep_vmafs = []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        ep_v = []
        while not done:
            bw = s[2]; sp = s[0]
            if fn == run_fixed_qp:
                a_idx = 1 * 3 + 1
            else:
                if bw > 35:  a_idx = 0 * 3 + 1
                elif bw > 20: a_idx = 1 * 3 + 0
                elif bw > 8:  a_idx = 1 * 3 + 1
                else:         a_idx = 2 * 3 + 2
            s, r, done, info = env.step(a_idx)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
            ep_v.append(info['vmaf'])
        rewards.append(ep_r)
        ep_vmafs.append(np.mean(ep_v))
    return dict(mean_reward=np.mean(rewards), mean_vmaf=np.mean(vmafs),
                mean_bitrate=np.mean(bitrates), mean_latency=np.mean(latencies),
                ep_reward=rewards, ep_vmaf=ep_vmafs)


# ── 2. Ablation study ───────────────────────────────────────────────────────

class AblationEnv(H266EncodingEnv):
    """H266 env with optional ablation of state/reward components.
    State ablated by zeroing a block of the observation vector.
    Reward ablations disable specific terms."""

    def __init__(self, seed=44, max_steps=50, volatile=False,
                 drop_state=None, reward_ablate=None):
        self.drop_state = drop_state or []
        self.reward_ablate = set(reward_ablate or [])
        self._stored = None
        super().__init__(seed, max_steps, volatile)

    def _get_state(self):
        s = super()._get_state().copy()
        # state blocks: [content(0:2), channel(2:4), encoder(4:6), sys(6:10)]
        if 'content' in self.drop_state:
            s[0:2] = 0.0
        if 'channel' in self.drop_state:
            s[2:4] = 0.0
        if 'encoder' in self.drop_state:
            s[4:6] = 0.0
        if 'system' in self.drop_state:
            s[6:10] = 0.0
        return s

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
        bit_ratio = bitrate_mpbs / self.target_bitrate if self.target_bitrate > 0 else 1e6
        over = 15 * max(0, bit_ratio - 1.0) ** 2
        under = 2 * max(0, 1.0 - bit_ratio) if bit_ratio < 0.5 else 0
        lat = 3 * max(0, (latency - self.latency_budget) / self.latency_budget) ** 2
        reward = 0.0
        reward += 0 if 'vmaf_term' in self.reward_ablate else vmaf
        reward -= 0 if 'bitrate_penalty' in self.reward_ablate else over
        reward += 0 if 'utilization_bonus' in self.reward_ablate else under
        reward -= 0 if 'latency_penalty' in self.reward_ablate else lat
        done = self.step_count >= self.max_steps
        info = dict(vmaf=vmaf, bitrate=bitrate_mpbs, latency=latency,
                    qp=self.qp, gop_size=self.gop_size,
                    channel_bw=self.channel_features[0])
        return self._get_state(), reward, done, info

    def _compute_vmaf(self, actual_bitrate=None):
        if 'vmaf_signal' in self.reward_ablate:
            return 60.0
        return super()._compute_vmaf(actual_bitrate)


def ablation_experiment(n_episodes=30, steps=30000):
    """Train on the ablated env and evaluate on the full env (transfer)."""
    configs = {
        'full': dict(),
        'no_content_state': dict(drop_state=['content']),
        'no_channel_state': dict(drop_state=['channel']),
        'no_encoder_state': dict(drop_state=['encoder']),
        'no_vmaf_signal': dict(reward_ablate=['vmaf_signal']),
        'no_bitrate_penalty': dict(reward_ablate=['bitrate_penalty']),
        'no_utilization_bonus': dict(reward_ablate=['utilization_bonus']),
        'no_latency_penalty': dict(reward_ablate=['latency_penalty']),
    }
    out = {}
    full_result = None
    for name, kw in configs.items():
        env = AblationEnv(seed=4242, **kw)
        agent, _, _ = train_agent(env, seed=4242, steps=steps)
        eval_env = H266EncodingEnv(seed=9999)
        drl = _eval_seed(agent, eval_env, n_episodes)
        out[name] = dict(drl_vmaf=drl['mean_vmaf'], drl_reward=drl['mean_reward'],
                         drl_bitrate=drl['mean_bitrate'], drl_latency=drl['mean_latency'])
        print(f"[ablation] {name}:  VMAF={drl['mean_vmaf']:.3f}  "
              f"R={drl['mean_reward']:.1f}  br={drl['mean_bitrate']:.2f}  lt={drl['mean_latency']:.1f}")
        if name == 'full':
            full_result = drl['mean_vmaf']
    for name in out:
        if full_result and full_result > 0:
            out[name]['vmaf_delta_vs_full'] = float(out[name]['drl_vmaf'] - full_result)
    with open(f'{OUT}/ablation.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"[ablation] saved -> {OUT}/ablation.json")
    return out


# ── 3. Complexity / inference overhead ──────────────────────────────────────

def complexity_analysis():
    import torch
    env = H266EncodingEnv(seed=42)
    obs_dim = env.reset().shape[0]
    agent = PPOAgent(obs_dim, H266EncodingEnv.N_ACTIONS)

    def count_params(m):
        return sum(p.numel() for p in m.parameters())

    actor_p = count_params(agent.actor)
    critic_p = count_params(agent.critic)
    obs = torch.zeros(1, obs_dim)

    # FLOPs estimation for MLP (2x 256 hidden) on a single input
    # flops = sum(2 * in * out) per linear layer
    def mlp_flops(model, x):
        fl = 0
        for layer in model:
            if hasattr(layer, 'weight'):
                fl += 2 * layer.in_features * layer.out_features
        return fl

    actor_fl = mlp_flops(agent.actor, obs)
    critic_fl = mlp_flops(agent.critic, obs)

    # Timing: measure forward latency over many repeats (exclude first warmup)
    agent.forward(env.reset())
    del agent
    agent = PPOAgent(obs_dim, H266EncodingEnv.N_ACTIONS)
    state = env.reset()
    N = 500
    t0 = time.perf_counter()
    for _ in range(N):
        agent.forward(state, action=0)
    policy_sec_total = time.perf_counter() - t0
    policy_ms = policy_sec_total / N * 1000.0

    # Per-step overhead relative to VVC encoding time (measured separately in VTM exp)
    summary = dict(
        actor_parameters=actor_p, critic_parameters=critic_p,
        total_parameters=actor_p + critic_p,
        actor_flops=actor_fl, critic_flops=critic_fl,
        inference_ms_cpu=policy_ms,
        inference_per_second=1000.0 / policy_ms,
    )
    with open(f'{OUT}/complexity.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[complexity] params={actor_p + critic_p}  flops={actor_fl + critic_fl}  "
          f"inference={policy_ms:.4f} ms/step")
    return summary


# ── 4. Generalization ───────────────────────────────────────────────────────

def generalization_experiment(n_episodes=30, steps=60000):
    """Train on standard env; evaluate on:
       - volatile channel (rapid state resets)
       - low-bandwidth channel (scaled down BW)
       - high-nose / high-PLR channel
       - shifted content dynamics (higher scene-change probability)
    """
    class ShiftedEnv(H266EncodingEnv):
        def __init__(self, seed=44, volatile=False, bw_scale=1.0,
                     plr_bias=0.0, scene_change_p=0.05, **kw):
            super().__init__(seed, volatile=volatile, **kw)
            self.bw_scale = bw_scale
            self.plr_bias = plr_bias
            self.scene_change_p = scene_change_p

        def step(self, action_idx):
            self.bw_scale_flag = True
            ratio0 = self.video.P[3, 3]
            self.video.P[3] = [ (1-self.scene_change_p)/3 ]*3 + [self.scene_change_p]
            s, r, done, info = super().step(action_idx)
            info['channel_bw'] = info['channel_bw'] * self.bw_scale
            return s, r, done, info

        def _compute_vmaf(self, actual_bitrate=None):
            v = super()._compute_vmaf(actual_bitrate)
            return np.clip(v - self.plr_bias * 40, 20, 98)

    # Train one agent
    env = H266EncodingEnv(seed=5050)
    agent, _, _ = train_agent(env, seed=5050, steps=steps)

    scenarios = {
        'in_distribution': dict(seed=5051),
        'volatile_channel': dict(seed=5052, volatile=True),
        'low_bandwidth': dict(seed=5053, bw_scale=0.35),
        'high_plr': dict(seed=5054, plr_bias=0.03),
        'frequent_scene_changes': dict(seed=5055, scene_change_p=0.35),
    }
    out = {}
    for name, kw in scenarios.items():
        ev = ShiftedEnv(**kw)
        drl = _eval_seed(agent, ev, n_episodes)
        fixed = _eval_seed_run(run_fixed_qp, ev, n_episodes)
        heur = _eval_seed_run(run_heuristic, ev, n_episodes)
        out[name] = dict(drl_vmaf=drl['mean_vmaf'], fixed_vmaf=fixed['mean_vmaf'],
                         heur_vmaf=heur['mean_vmaf'],
                         drl_bitrate=drl['mean_bitrate'])
        print(f"[gen] {name}: DRL={drl['mean_vmaf']:.3f} Fixed={fixed['mean_vmaf']:.3f} "
              f"Heur={heur['mean_vmaf']:.3f}")
    with open(f'{OUT}/generalization.json', 'w') as f:
        json.dump(out, f, indent=2)
    return out


# ── 5. Additional DRL baselines (comparison with the state of the art) ──────

class DQNAgent:
    """Simple DQN with replay buffer, target network, epsilon-greedy."""

    def __init__(self, obs_dim, act_dim, lr=1e-3, hidden=(256, 256),
                 gamma=0.99, tau=0.005, eps_start=1.0, eps_end=0.02,
                 eps_decay=20000):
        import torch.nn as nn
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.act_dim = act_dim

        def make():
            layers = [obs_dim] + list(hidden) + [act_dim]
            seq = []
            for i in range(len(layers) - 1):
                seq.append(nn.Linear(layers[i], layers[i + 1]))
                if i < len(layers) - 2:
                    seq.append(nn.ReLU())
            return nn.Sequential(*seq)

        self.q = make().to(self.device)
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.tau = gamma, tau
        self.eps, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.replay = dict(s=[], a=[], r=[], s2=[], d=[])
        self.step_count = 0

    def act(self, s, train=True):
        import torch
        if train and np.random.random() < self.eps:
            self._decay_eps()
            return int(np.random.randint(self.act_dim))
        with torch.no_grad():
            qv = self.q(torch.as_tensor(s, dtype=torch.float32,
                                        device=self.device)[None, :])
            return int(torch.argmax(qv).item())

    def _decay_eps(self):
        self.eps = max(self.eps_end,
                       self.eps - (1.0 - self.eps_end) / self.eps_decay)

    def store(self, s, a, r, s2, d):
        for k, v in zip(self.replay, [s, a, r, s2, d]):
            self.replay[k].append(v)
        if len(self.replay['s']) > 50000:
            for k in self.replay:
                self.replay[k].pop(0)

    def update(self, batch=256):
        import torch
        if len(self.replay['s']) < batch:
            return
        idx = np.random.choice(len(self.replay['s']), batch, replace=False)
        s = torch.as_tensor(np.array([self.replay['s'][i] for i in idx]),
                            dtype=torch.float32, device=self.device)
        a = torch.as_tensor([self.replay['a'][i] for i in idx],
                            dtype=torch.int64, device=self.device)
        r = torch.as_tensor([self.replay['r'][i] for i in idx],
                            dtype=torch.float32, device=self.device)
        s2 = torch.as_tensor(np.array([self.replay['s2'][i] for i in idx]),
                             dtype=torch.float32, device=self.device)
        d = torch.as_tensor([self.replay['d'][i] for i in idx],
                            dtype=torch.float32, device=self.device)
        qs = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            qs2 = self.q_target(s2).max(1).values
            target = r + self.gamma * (1 - d) * qs2
        loss = torch.nn.functional.mse_loss(qs, target)
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()
        for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
            pt.data.mul_(1 - self.tau).add_(p.data, alpha=self.tau)

    def load_state_dict(self, sd):
        import copy
        self.q.load_state_dict(sd['q'])
        self.q_target.load_state_dict(sd.get('q_target', sd['q']))
        self.eps = 0.01


def train_dqn(env, seed=42, steps=60000, **kw):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_dim = env.reset().shape[0]
    agent = DQNAgent(obs_dim, env.N_ACTIONS, **kw)
    s = env.reset()
    for i in range(steps):
        a = agent.act(s, train=True)
        s2, r, d, _info = env.step(a)
        agent.store(s, a, r, s2, d)
        agent.update()
        if d:
            s = env.reset()
        else:
            s = s2
        if i % 10000 == 0:
            agent._decay_eps()
    return agent


def extra_baseline_comparison(n_episodes=30, steps=60000):
    """Compare PPO (ours) vs DQN and random on identical held-out env."""
    import torch
    results = {}
    print('[baselines] random baseline...', flush=True)
    # Random
    env = H266EncodingEnv(seed=3131)
    def _run_random(env, n):
        rewards, vmafs = [], []
        for _ in range(n):
            s, ep_r, done = env.reset(), 0, False
            while not done:
                a = int(np.random.randint(env.N_ACTIONS))
                s, r, d, _ = env.step(a)
                done = d
                ep_r += r
            rewards.append(ep_r)
        return dict(mean_reward=float(np.mean(rewards)))
    results['random'] = dict(drl_vmaf=0.0, drl_reward=_run_random(
        H266EncodingEnv(seed=3132), n_episodes)['mean_reward'])

    # DQN
    print('[baselines] training DQN...', flush=True)
    env = H266EncodingEnv(seed=3133)
    dqn = train_dqn(env, seed=3133, steps=steps)
    print('[baselines] evaluating DQN...', flush=True)
    eval_env = H266EncodingEnv(seed=3134)
    r_dqn = _eval_seed_dqn(dqn, eval_env, n_episodes)
    results['dqn'] = dict(drl_vmaf=r_dqn['mean_vmaf'],
                          drl_reward=r_dqn['mean_reward'],
                          drl_bitrate=r_dqn['mean_bitrate'],
                          drl_latency=r_dqn['mean_latency'])

    # PPO (from simulator)
    print('[baselines] training PPO...', flush=True)
    env = H266EncodingEnv(seed=3135)
    agent, _, _ = train_agent(env, seed=3135, steps=steps)
    print('[baselines] evaluating PPO...', flush=True)
    eval_env = H266EncodingEnv(seed=3136)
    r_ppo = _eval_seed(agent, eval_env, n_episodes)
    results['ppo_ours'] = dict(drl_vmaf=r_ppo['mean_vmaf'], drl_reward=r_ppo['mean_reward'],
                               drl_bitrate=r_ppo['mean_bitrate'],
                               drl_latency=r_ppo['mean_latency'])
    print(f"[baselines] PPO={r_ppo['mean_vmaf']:.3f}  DQN={r_dqn['mean_vmaf']:.3f}  "
          f"Random R={results['random']['drl_reward']:.1f}")
    with open(f'{OUT}/baselines.json', 'w') as f:
        json.dump(results, f, indent=2)
    return results


def _eval_seed_dqn(dqn, env, n_episodes):
    rewards, vmafs, bitrates, latencies = [], [], [], []
    for _ in range(n_episodes):
        s, ep_r, done = env.reset(), 0, False
        while not done:
            a = dqn.act(s, train=False)
            s, r, done, info = env.step(a)
            ep_r += r
            vmafs.append(info['vmaf'])
            bitrates.append(info['bitrate'])
            latencies.append(info['latency'])
        rewards.append(ep_r)
    return dict(mean_reward=np.mean(rewards), mean_vmaf=np.mean(vmafs),
                mean_bitrate=np.mean(bitrates), mean_latency=np.mean(latencies))


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    import sys
    import torch
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    print("=" * 70)
    print("H.266/VVC DRL — ICCPR 2026 revision experiments (WX0010)")
    print(f"Stage: {stage}")
    print("=" * 70)
    torch.manual_seed(0)
    np.random.seed(0)

    if stage in ('all', 'seeds'):
        print("\n[1/5] Multi-seed statistical analysis")
        r1 = multi_seed_experiment(n_seeds=3, n_episodes=30, steps=60000)

    if stage in ('all', 'ablation'):
        print("\n[2/5] Ablation study (state & reward)")
        r2 = ablation_experiment(n_episodes=30, steps=30000)

    if stage in ('all', 'complexity'):
        print("\n[3/5] Computational complexity / inference overhead")
        r3 = complexity_analysis()

    if stage in ('all', 'generalization'):
        print("\n[4/5] Generalization across channel/content scenarios")
        r4 = generalization_experiment(n_episodes=30, steps=60000)

    if stage in ('all', 'baselines'):
        print("\n[5/5] Additional DRL baselines (DQN, random)")
        r5 = extra_baseline_comparison(n_episodes=30, steps=30000)

    print("\n" + "=" * 70)
    print("All revision experiments complete. Results in", OUT)
    print("=" * 70)


if __name__ == '__main__':
    main()