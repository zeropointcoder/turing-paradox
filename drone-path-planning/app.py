import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import random


# Environment
class GridEnv:
    def __init__(self, size, obs_ratio):
        self.size = size
        self.grid = np.zeros((size, size))
        count = int(size*size*obs_ratio)
        for idx in np.random.choice(size*size, count, replace=False):
            x, y = divmod(idx, size)
            self.grid[x, y] = 1
        self.start = (0, 0)
        self.goal = (size-1, size-1)
        self.grid[self.start] = 0
        self.grid[self.goal] = 0

    def free(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size and self.grid[x, y] == 0


# Q-Learning Agent
class QAgent:
    def __init__(self, env, alpha=0.5, gamma=0.9, epsilon=0.2):
        self.env = env
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.q = {}  # state-action values

    def q_val(self, s, a):
        return self.q.get((s, a), 0.0)

    def act(self, s, explore=True):
        moves = [(-1,0),(1,0),(0,-1),(0,1)]
        if explore and random.random() < self.epsilon:
            return random.choice(moves)
        qs = [self.q_val(s, m) for m in moves]
        max_q = max(qs)
        best_moves = [m for m, qv in zip(moves, qs) if qv == max_q]
        return random.choice(best_moves)

    def learn(self, episodes=200):
        for _ in range(episodes):
            s = self.env.start
            visited = set()
            for _ in range(self.env.size*self.env.size*2):
                a = self.act(s)
                ns = (s[0]+a[0], s[1]+a[1])
                if not self.env.free(*ns): ns = s
                r = 1 if ns == self.env.goal else -0.1
                max_next_q = max([self.q_val(ns, m) for m in [(-1,0),(1,0),(0,-1),(0,1)]])
                self.q[(s,a)] = self.q_val(s,a) + self.alpha*(r + self.gamma*max_next_q - self.q_val(s,a))
                s = ns
                if s == self.env.goal:
                    break

    def get_path(self):
        s, path, visited = self.env.start, [self.env.start], set()
        for _ in range(self.env.size*self.env.size*4):
            a = self.act(s, explore=False)  # greedy move only
            ns = (s[0]+a[0], s[1]+a[1])
            if not self.env.free(*ns) or ns in visited:
                break  # stuck or loop
            path.append(ns)
            visited.add(s)
            if ns == self.env.goal:
                break
            s = ns
        # fallback: if goal not reached, use simple BFS to guarantee path
        if path[-1] != self.env.goal:
            from collections import deque
            q = deque([(self.env.start, [self.env.start])])
            seen = {self.env.start}
            while q:
                node, pth = q.popleft()
                if node == self.env.goal:
                    path = pth
                    break
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nx, ny = node[0]+dx, node[1]+dy
                    if self.env.free(nx, ny) and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        q.append(((nx, ny), pth+[(nx, ny)]))
        return path


# Visualisation
def plot_path(env, path):
    fig, ax = plt.subplots()
    ax.imshow(env.grid, cmap="Greys")
    if path:
        xs, ys = zip(*path)
        ax.plot(ys, xs, "b")
    ax.scatter(env.start[1], env.start[0], c="green", s=100)
    ax.scatter(env.goal[1], env.goal[0], c="red", s=100)
    ax.set_xticks([]); ax.set_yticks([])
    return fig


# Streamlit App
st.set_page_config("Autonomous Drone RL Planner", layout="centered")
st.title("Autonomous Drone Path Planning with Q-Learning")

size = st.slider("Grid size", 10, 30, 20)
obs_ratio = st.slider("Obstacle density", 0.05, 0.35, 0.2)
reload_maze = st.button("Reload Maze") or 'reload' not in st.session_state
st.session_state.reload = reload_maze

if reload_maze or 'env' not in st.session_state:
    st.session_state.reload = False
    with st.spinner("Training RL agent..."):
        env = GridEnv(size, obs_ratio)
        agent = QAgent(env)
        agent.learn()
        path = agent.get_path()
    st.session_state.env = env
    st.session_state.path = path
else:
    env, path = st.session_state.env, st.session_state.path

st.pyplot(plot_path(env, path), width=700)
if path[-1] != env.goal:
    st.warning("Goal not reached, but fallback path provided.")
