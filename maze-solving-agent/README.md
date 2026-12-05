# Maze-Solving RL Agent

A 2D reinforcement learning agent learns to navigate mazes, visualised with a colourful path and goal.


## Overview
- Environment (MazeEnv): Generates a square grid maze; `agent` starts at `top-left`, `goal` is `bottom-right`.

- States: Agent position `(x, y)`.

- Actions: `Up`, `Down`, `Left`, `Right`.

- Rewards: 
    - `+1` for `reaching` the goal
    - `-0.1` for `each` step

- Agent (QLearningAgent):
    - Uses `Q`-Learning:  
        $$ Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_a Q(s', a) - Q(s, a)] $$
    - $\alpha$: learning rate, $\gamma$: discount factor
    - Chooses actions via $\epsilon$-greedy strategy

- Training: Iteratively updates `Q`-table to maximise cumulative reward.

- Visualisation: Path and goal are shown as a colourful 2D grid:
    - `Blue` = agent path  
    - `Green` = agent final position  
    - `Red` = goal  
    - `White` = empty space


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```