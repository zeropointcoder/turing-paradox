# Multi-agent Swarm

Simulates multiple agents moving in a 2D space to study collective behaviour patterns.


## Overview
- Each agent is initialised with random coordinates (x, y) in a bounded 2D space.

- Agents move randomly at each step:
    - `𝑥𝑛𝑒𝑤 = 𝑥 + 𝑠𝑡𝑒𝑝_𝑠𝑖𝑧𝑒⋅cos⁡(𝜃)`
    - `𝑦𝑛𝑒𝑤 = 𝑦 + 𝑠𝑡𝑒𝑝_𝑠𝑖𝑧𝑒⋅sin⁡(𝜃)`
    - where `𝜃 ∼ 𝑈(0,2𝜋)`

- Boundary conditions ensure agents stay within the environment.

- The average pairwise distance is calculated:
    `avg_dist = 1/(𝑁(𝑁−1)/2) * ∑(𝑖<𝑗) distance(𝑖,𝑗)`

- Users can specify the number of agents and steps via CLI arguments.


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 multi_agent_swarm.py [steps] [num_agents] [show_map]

e.g., python3 multi_agent_swarm.py 5 5 True

```