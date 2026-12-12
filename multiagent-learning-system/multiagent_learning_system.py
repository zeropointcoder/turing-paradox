import random
import argparse
from collections import defaultdict
from typing import List, Tuple


class GridWorld:
    def __init__(self, size: int, goal: Tuple[int, int]):
        self.size = size
        self.goal = goal

    def reset(self, n_agents: int):
        return [(0, i) for i in range(n_agents)]

    def step(self, positions: List[Tuple[int, int]], actions: List[int]):
        new_positions = []
        rewards = []
        done = False

        for pos, act in zip(positions, actions):
            x, y = pos
            if act == 0:
                x = max(0, x - 1)
            elif act == 1:
                x = min(self.size - 1, x + 1)
            elif act == 2:
                y = max(0, y - 1)
            elif act == 3:
                y = min(self.size - 1, y + 1)

            new_pos = (x, y)
            new_positions.append(new_pos)

            if new_pos == self.goal:
                rewards.append(10.0)
                done = True
            else:
                rewards.append(-0.1)

        return new_positions, rewards, done


class Agent:
    def __init__(self, actions: int, alpha=0.1, gamma=0.95, epsilon=0.1):
        self.q = defaultdict(float)
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.actions - 1)
        qs = [self.q[(state, a)] for a in range(self.actions)]
        return qs.index(max(qs))

    def update(self, state, action, reward, next_state):
        best_next = max(self.q[(next_state, a)] for a in range(self.actions))
        self.q[(state, action)] += self.alpha * (
            reward + self.gamma * best_next - self.q[(state, action)]
        )


class MultiAgentTrainer:
    def __init__(self, env: GridWorld, n_agents: int, episodes: int):
        self.env = env
        self.n_agents = n_agents
        self.episodes = episodes
        self.agents = [Agent(actions=4) for _ in range(n_agents)]

    def train(self):
        for ep in range(self.episodes):
            positions = self.env.reset(self.n_agents)
            done = False

            while not done:
                actions = []
                for agent, pos in zip(self.agents, positions):
                    actions.append(agent.select_action(pos))

                next_positions, rewards, done = self.env.step(positions, actions)

                for i, agent in enumerate(self.agents):
                    agent.update(
                        positions[i],
                        actions[i],
                        rewards[i],
                        next_positions[i],
                    )

                positions = next_positions

            if (ep + 1) % 50 == 0:
                print(f"\nEpisode {ep + 1}/{self.episodes} completed")
        print("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--size", type=int, default=5)
    args = parser.parse_args()

    env = GridWorld(size=args.size, goal=(args.size - 1, args.size - 1))
    trainer = MultiAgentTrainer(env, args.agents, args.episodes)
    trainer.train()


if __name__ == "__main__":
    main()
