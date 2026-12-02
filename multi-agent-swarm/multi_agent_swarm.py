import random
import math
import sys
import numpy as np


class Agent:
    def __init__(self, agent_id, x, y, state_bins, actions, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.id = agent_id
        self.x = x
        self.y = y
        self.state_bins = state_bins
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((state_bins, len(actions)))

    def get_state(self, avg_distance, max_distance):
        bin_size = max_distance / self.state_bins
        return min(int(avg_distance / bin_size), self.state_bins - 1)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, len(self.actions) - 1)
        return int(np.argmax(self.q_table[state]))

    def update_q(self, state, action, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        self.q_table[state, action] += self.alpha * (td_target - self.q_table[state, action])

    def move(self, action, step_size=1.0):
        angle = self.actions[action]
        self.x += step_size * math.cos(angle)
        self.y += step_size * math.sin(angle)

    def distance(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


class Swarm:
    def __init__(self, num_agents=10, bounds=(100, 100), state_bins=10):
        self.bounds = bounds
        self.max_distance = math.hypot(bounds[0], bounds[1])
        actions = [0, math.pi/2, math.pi, 3*math.pi/2]
        self.agents = [
            Agent(
                i,
                random.uniform(0, bounds[0]),
                random.uniform(0, bounds[1]),
                state_bins,
                actions
            ) for i in range(num_agents)
        ]

    def clamp(self, agent):
        agent.x = max(0, min(agent.x, self.bounds[0]))
        agent.y = max(0, min(agent.y, self.bounds[1]))

    def average_distance(self):
        total, count = 0, 0
        for i, a1 in enumerate(self.agents):
            for a2 in self.agents[i + 1:]:
                total += a1.distance(a2)
                count += 1
        return total / count if count else 0

    def step(self):
        avg_dist = self.average_distance()
        for agent in self.agents:
            state = agent.get_state(avg_dist, self.max_distance)
            action = agent.choose_action(state)

            agent.move(action)
            self.clamp(agent)

            new_avg_dist = self.average_distance()
            reward = avg_dist - new_avg_dist  # reward cohesion
            next_state = agent.get_state(new_avg_dist, self.max_distance)

            agent.update_q(state, action, reward, next_state)

    def run(self, steps=100):
        for step in range(steps):
            self.step()
            if step % 10 == 0:
                print(f"\nStep {step} | Avg distance: {self.average_distance():.2f}")
        print("\n")


class Simulation:
    def __init__(self, steps, agents):
        self.swarm = Swarm(num_agents=agents)
        self.steps = steps

    def start(self):
        print(f"\nTraining swarm with {len(self.swarm.agents)} agents")
        self.swarm.run(self.steps)


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    agents = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    sim = Simulation(steps, agents)
    sim.start()
