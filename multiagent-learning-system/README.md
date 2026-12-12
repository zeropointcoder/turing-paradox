# Multi-agent Learning System

A cooperative reinforcement learning system where multiple agents learn joint behaviour within a shared grid environment.


## Overview
- Environment is a discrete `2D` grid with a shared terminal goal
- Each agent observes its own position only
- Agents act simultaneously at each timestep
- Reward is shared implicitly via environment termination

**Learning method**
- Independent `Q-Learning` per agent
- Update rule:
    `Q(s,a) ← Q(s,a) + α[r + γ·maxₐ′Q(s′,a′) − Q(s,a)]`
- `ε-greedy` exploration balances exploitation and exploration
- Training ends when any agent reaches the goal


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 multiagent_learning_system.py
```
