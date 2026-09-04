"""
Evaluation-seed bootstrap for statistical significance.
Train the reference agent ONCE (same recipe as the paper: seed 42, 60k steps),
then evaluate over K independent channel/content-seed environments in both
stable and volatile regimes. Per-seed per-episode VMAF is pooled and tested
(Mann-Whitney U, Wilcoxon signed-rank, Cohen's d) against fixed-QP and
heuristic baselines.

This isolates evaluation repeatability (what the paper claims) from
training-seed sensitivity (reported as a separate robustness analysis).
"""
import json, os
import numpy as np
from scipy import stats as sps

from h266_drl_simulator import (H266EncodingEnv, train_agent)
from h266_drl_revision_experiments import _eval_seed, _eval_seed_run, \
    run_fixed_qp, run_heuristic, OUT


def bootstrap_eval(n_eval_seeds=5, n_episodes=30, steps=60000):
    print("[bootstrap] training reference agent (seed 42)...")
    env = H266EncodingEnv(seed=42)
    agent, _, _ = train_agent(env, seed=42, steps=steps)

    results = {}
    for regime in ('stable', 'volatile'):
        drl_all, fixed_all, heur_all = [], [], []
        per_seed = []
        for i in range(n_eval_seeds):
            e = H266EncodingEnv(seed=7000 + i * 7, volatile=(regime == 'volatile'))
            drl = _eval_seed(agent, e, n_episodes)
            fixed = _eval_seed_run(run_fixed_qp, e, n_episodes)
            heur = _eval_seed_run(run_heuristic, e, n_episodes)
            drl_all.extend(drl['ep_vmaf'])
            fixed_all.extend(fixed['ep_vmaf'])
            heur_all.extend(heur['ep_vmaf'])
            per_seed.append({'eval_seed': 7000 + i * 7,
                             'drl_vmaf': drl['mean_vmaf'],
                             'fixed_vmaf': fixed['mean_vmaf'],
                             'heur_vmaf': heur['mean_vmaf'],
                             'drl_reward': drl['mean_reward'],
                             'drl_bitrate': drl['mean_bitrate'],
                             'drl_latency': drl['mean_latency']})
            print(f"[bootstrap] {regime} seed {7000+i*7}: "
                  f"DRL={drl['mean_vmaf']:.3f} Fixed={fixed['mean_vmaf']:.3f} "
                  f"Heur={heur['mean_vmaf']:.3f}")

        dv = np.array(drl_all); fv = np.array(fixed_all); hv = np.array(heur_all)
        mw_f = sps.mannwhitneyu(dv, fv, alternative='greater')
        mw_h = sps.mannwhitneyu(dv, hv, alternative='greater')
        n = min(len(dv), len(fv))
        try:
            w_f = sps.wilcoxon(dv[:n], fv[:n])
        except Exception:
            w_f = None
        pooled = np.sqrt(((len(dv)-1)*dv.var(ddof=1) + (len(fv)-1)*fv.var(ddof=1))
                         / (len(dv) + len(fv) - 2))
        d_cohen = (dv.mean() - fv.mean()) / pooled if pooled else 0.0

        results[regime] = {
            'n_eval_seeds': n_eval_seeds, 'n_episodes': n_episodes,
            'drl_vmaf_mean': float(dv.mean()), 'drl_vmaf_std': float(dv.std()),
            'fixed_vmaf_mean': float(fv.mean()), 'fixed_vmaf_std': float(fv.std()),
            'heur_vmaf_mean': float(hv.mean()), 'heur_vmaf_std': float(hv.std()),
            'drl_bitrate_mean': float(np.mean([p['drl_bitrate'] for p in per_seed])),
            'drl_latency_mean': float(np.mean([p['drl_latency'] for p in per_seed])),
            'improvement_vs_fixed_pct': float((dv.mean() - fv.mean()) / fv.mean() * 100),
            'improvement_vs_heur_pct': float((dv.mean() - hv.mean()) / hv.mean() * 100),
            'mannwhitney_drl_vs_fixed': {'stat': float(mw_f.statistic), 'p': float(mw_f.pvalue)},
            'mannwhitney_drl_vs_heur': {'stat': float(mw_h.statistic), 'p': float(mw_h.pvalue)},
            'cohen_d_vs_fixed': float(d_cohen),
            'wilcoxon_drl_vs_fixed': ({'stat': float(w_f.statistic),
                                       'p': float(w_f.pvalue)} if w_f else None),
            'per_seed': per_seed,
        }
        d_m = results[regime]
        print(f"[bootstrap] {regime}: DRL={d_m['drl_vmaf_mean']:.3f}+-{d_m['drl_vmaf_std']:.2f} "
              f"Fixed={d_m['fixed_vmaf_mean']:.3f} Heur={d_m['heur_vmaf_mean']:.3f} "
              f"| delta v fixed={d_m['improvement_vs_fixed_pct']:+.2f}%  "
              f"p(MW)={mw_f.pvalue:.4g}  d={d_cohen:.3f}")

    with open(f'{OUT}/bootstrap_eval.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[bootstrap] saved -> {OUT}/bootstrap_eval.json")
    return results


if __name__ == '__main__':
    bootstrap_eval(n_eval_seeds=5, n_episodes=30, steps=60000)