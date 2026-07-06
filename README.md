# H.266/VVC DRL Adaptive Optimization — ICCPR 2026

Deep Reinforcement Learning framework for adaptive H.266/VVC video coding parameter optimization.

## Contents

| Directory | Description |
|-----------|-------------|
| `simulator/` | PPO-based DRL agent, stochastic environment, training/evaluation scripts |
| `paper/` | CCIS Springer format paper (10 pages), compiled PDF |
| `pres/` | Beamer presentation (13 slides), compiled PDF |
| `templates/` | llncs.cls, splncs04.bst |

## Simulator

```bash
cd simulator
pip install -r requirements.txt
python h266_drl_simulator.py
```

Generates figures and metrics in `simulator/figures/`.

## Results

| Method | VMAF | Bitrate | VMAF (Volatile) |
|--------|------|---------|-----------------|
| DRL (PPO) | 67.93 | 20.75 Mbps | **69.51** |
| Fixed QP | 68.03 | 12.86 Mbps | 68.83 |
| Heuristic | 66.34 | 12.18 Mbps | 66.69 |

**Author:** Fernando May Fuentes — IPN UPIITA / Beihang University  
**Conference:** ICCPR 2026, Wuxi, China (Oct 29–Nov 1)  
**Contact:** fmayf1500@alumno.ipn.mx
