# Autonomous Drone Path Planning

Autonomous Drone Path Planning using Reinforcement Learning on a 2D Grid Environment.


## Overview
- The drone navigates a grid environment with obstacles.

- Uses `Q`-learning (tabular `RL`) to learn optimal paths from start to goal.

- The agent is trained on randomly generated grids.

- The interface allows users to visualise the environment and learned paths interactively.

- After training, the agent can plan paths autonomously on new grids of similar size and obstacle density.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```