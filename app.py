import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ---------------- ENVIRONMENT ----------------
class GridEnv:
    def __init__(self, size=5):
        self.size = size
        self.goal = (size-1, size-1)

    def step(self, state, action):
        x, y = state

        if action == 0: x = max(0, x-1)
        elif action == 1: x = min(self.size-1, x+1)
        elif action == 2: y = max(0, y-1)
        elif action == 3: y = min(self.size-1, y+1)

        next_state = (x, y)

        if next_state == self.goal:
            return next_state, 50, True

        return next_state, -1, False


# ---------------- TRAINING ----------------
def train(env, episodes, alpha, gamma, epsilon):
    q_table = np.zeros((env.size, env.size, 4))
    rewards = []

    for _ in range(episodes):
        state = (0, 0)
        total_reward = 0

        for _ in range(100):
            if np.random.rand() < epsilon:
                action = np.random.randint(4)
            else:
                action = np.argmax(q_table[state])

            next_state, reward, done = env.step(state, action)

            q_table[state][action] += alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state][action]
            )

            state = next_state
            total_reward += reward

            if done:
                break

        rewards.append(total_reward)

        # epsilon decay
        epsilon = max(0.01, epsilon * 0.995)

    return q_table, rewards


# ---------------- POLICY ----------------
def get_policy(q_table):
    arrows = ['↑','↓','←','→']
    policy = []

    for i in range(q_table.shape[0]):
        row = []
        for j in range(q_table.shape[1]):
            best_action = np.argmax(q_table[i, j])
            row.append(arrows[best_action])
        policy.append(row)

    return policy


# ---------------- TABLE DISPLAY ----------------
def draw_grid(policy):
    st.subheader("🎯 Optimal Policy")
    st.table(policy)


# ---------------- STREAMLIT UI ----------------
st.title("🧠 Reinforcement Learning - Grid Navigation")

st.sidebar.header("⚙️ Controls")

size = st.sidebar.slider("Grid Size", 4, 8, 5)
alpha = st.sidebar.slider("Learning Rate (α)", 0.01, 1.0, 0.3)
gamma = st.sidebar.slider("Discount Factor (γ)", 0.01, 1.0, 0.9)
epsilon = st.sidebar.slider("Exploration (ε)", 0.01, 1.0, 0.2)
episodes = st.sidebar.slider("Episodes", 100, 1000, 300)

# ---------------- CSV UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload CSV (optional)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())


# ---------------- TRAIN BUTTON ----------------
if st.button("🚀 Train Agent"):
    env = GridEnv(size=size)

    q_table, rewards = train(env, episodes, alpha, gamma, epsilon)

    st.success("Training Completed!")

    # reward graph
    fig, ax = plt.subplots()
    ax.plot(rewards)
    ax.set_title("📈 Reward vs Episodes")
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Reward")

    st.pyplot(fig)

    # optimal policy table (ONLY arrows)
    policy = get_policy(q_table)
    draw_grid(policy)
