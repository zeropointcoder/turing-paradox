import streamlit as st
import numpy as np
import random
import matplotlib.pyplot as plt


# Maze Environment
class MazeEnv:
    def __init__(self, size=6):
        self.size = size
        self.reset()

    def reset(self):
        self.agent_pos = [0, 0]
        self.goal_pos = [self.size - 1, self.size - 1]
        self.state = np.zeros((self.size, self.size), dtype=int)
        self.state[self.goal_pos[0], self.goal_pos[1]] = 2  # Goal
        self.state[self.agent_pos[0], self.agent_pos[1]] = 1  # Agent
        return self.agent_pos.copy()

    def step(self, action):
        x, y = self.agent_pos
        if action == 0 and x > 0: x -= 1  # Up
        elif action == 1 and x < self.size - 1: x += 1  # Down
        elif action == 2 and y > 0: y -= 1  # Left
        elif action == 3 and y < self.size - 1: y += 1  # Right
        self.agent_pos = [x, y]

        reward = 1 if self.agent_pos == self.goal_pos else -0.1
        done = self.agent_pos == self.goal_pos
        return self.agent_pos.copy(), reward, done


# Q-Learning Agent
class QLearningAgent:
    def __init__(self, env, lr=0.1, gamma=0.9, epsilon=0.2):
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((env.size, env.size, 4))

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        x, y = state
        return int(np.argmax(self.q_table[x, y]))

    def learn(self, state, action, reward, next_state):
        x, y = state
        nx, ny = next_state
        predict = self.q_table[x, y, action]
        target = reward + self.gamma * np.max(self.q_table[nx, ny])
        self.q_table[x, y, action] += self.lr * (target - predict)


# Maze Plotting Function
def plot_maze(path, goal, size):
    maze_display = np.zeros((size, size, 3), dtype=int)

    # Colour coding: background=white, path=blue, agent=green, goal=red
    for pos in path:
        maze_display[pos[0], pos[1]] = [0, 0, 255]  # Blue path
    maze_display[path[-1][0], path[-1][1]] = [0, 255, 0]  # Agent final position = green
    maze_display[goal[0], goal[1]] = [255, 0, 0]  # Goal = red

    plt.figure(figsize=(4, 4))
    plt.imshow(maze_display)
    plt.xticks([])
    plt.yticks([])
    st.pyplot(plt)


# Streamlit Interface
st.title("Maze-Solving RL Agent (2D)")

size = st.slider("Maze size", 4, 10, 6)
episodes = st.number_input("Training Episodes", 100, 5000, 500, step=100)

env = MazeEnv(size=size)
agent = QLearningAgent(env)

# Train agent button
if st.button("Train Agent"):
    with st.spinner("Training agent... Please wait!"):  # <-- Loader added
        for ep in range(episodes):
            state = env.reset()
            done = False
            while not done:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                agent.learn(state, action, reward, next_state)
                state = next_state
    st.success("Training Completed!")


# Show solution button
if st.button("Show Solution"):
    with st.spinner("Generating solution... Please wait!"):  # <-- Loader added
        state = env.reset()
        done = False
        path = [state.copy()]
        while not done:
            action = agent.choose_action(state)
            state, _, done = env.step(action)
            path.append(state.copy())

        st.subheader("Maze Path Visualisation")
        plot_maze(path, env.goal_pos, size)
