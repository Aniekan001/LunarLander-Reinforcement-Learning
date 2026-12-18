import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# 1. CREATE ENVIRONMENT
#1000 episodes completed, average reward was 205.3, best reward was 297.4, worst reward was -99.8


env = gym.make("LunarLander-v3")

STATE_SIZE = env.observation_space.shape[0]
ACTION_SIZE = env.action_space.n

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("State size:", STATE_SIZE)
print("Action size:", ACTION_SIZE)


# 2. HYPERPARAMETERS

GAMMA = 0.99
LEARNING_RATE = 0.001

EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995

EPISODES = 1000
MAX_STEPS = 1000

BATCH_SIZE = 64
MEMORY_SIZE = 100000

TARGET_UPDATE = 1000


# 3. REPLAY MEMORY

memory = deque(maxlen=MEMORY_SIZE)


def store_experience(state, action, reward,
                     next_state, terminated):

    memory.append((
        state,
        action,
        reward,
        next_state,
        terminated
    ))


# 4. NEURAL NETWORK

class DQN(nn.Module):

    def __init__(self):

        super(DQN, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(STATE_SIZE, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, ACTION_SIZE)
        )

    def forward(self, state):

        return self.network(state)


# Initialize networks

policy_network = DQN().to(device)

target_network = DQN().to(device)

target_network.load_state_dict(
    policy_network.state_dict()
)

target_network.eval()


# Optimizer and loss function

optimizer = optim.Adam(
    policy_network.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.SmoothL1Loss()


# 5. EPSILON-GREEDY POLICY

def choose_action(state, epsilon):

    if random.random() < epsilon:

        return env.action_space.sample()

    else:

        state_tensor = torch.FloatTensor(
            state
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            q_values = policy_network(state_tensor)

        return q_values.argmax(dim=1).item()


# 6. EXPERIENCE REPLAY

def train_network():

    if len(memory) < BATCH_SIZE:
        return

    batch = random.sample(memory, BATCH_SIZE)

    states, actions, rewards, next_states, terminated = zip(*batch)

    states = torch.FloatTensor(
        np.array(states)
    ).to(device)

    actions = torch.LongTensor(
        actions
    ).unsqueeze(1).to(device)

    rewards = torch.FloatTensor(
        rewards
    ).unsqueeze(1).to(device)

    next_states = torch.FloatTensor(
        np.array(next_states)
    ).to(device)

    terminated = torch.FloatTensor(
        terminated
    ).unsqueeze(1).to(device)


    # Current Q-values

    current_q = policy_network(states).gather(
        1, actions
    )


    # Target Q-values

    with torch.no_grad():

        next_q = target_network(
            next_states
        ).max(dim=1, keepdim=True)[0]

        target_q = rewards + GAMMA * next_q * (1 - terminated)


    # Calculate loss

    loss = loss_function(
        current_q,
        target_q
    )


    # Backpropagation

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()


# 7. TRAINING

episode_rewards = []

step_count = 0

for episode in range(EPISODES):

    state, info = env.reset()

    total_reward = 0

    for step in range(MAX_STEPS):

        # Select action

        action = choose_action(state, EPSILON)

        # Perform action

        next_state, reward, terminated, truncated, info = env.step(action)

        # Store experience

        store_experience(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        # Train neural network

        train_network()

        state = next_state

        total_reward += reward

        step_count += 1


        # Update target network periodically

        if step_count % TARGET_UPDATE == 0:

            target_network.load_state_dict(
                policy_network.state_dict()
            )


        if terminated or truncated:
            break


    episode_rewards.append(total_reward)


    # Decay epsilon

    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )


    if (episode + 1) % 10 == 0:

        average_reward = np.mean(
            episode_rewards[-10:]
        )

        print(
            f"Episode: {episode + 1}, "
            f"Average Reward: {average_reward:.2f}, "
            f"Epsilon: {EPSILON:.3f}"
        )


# 8. TRAINING GRAPH

moving_average = [
    np.mean(episode_rewards[max(0, i-99):i+1])
    for i in range(len(episode_rewards))
]

plt.figure(figsize=(10, 5))

plt.plot(
    episode_rewards,
    alpha=0.4,
    label="Episode Reward"
)

plt.plot(
    moving_average,
    label="100 Episode Average"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.title("DQN Training Performance")

plt.legend()
plt.grid()

plt.show()


# 9. SAVE TRAINED MODEL

torch.save(
    policy_network.state_dict(),
    "dqn_lunarlander.pth"
)

print("Model saved successfully!")


# 10. TEST TRAINED AGENT

test_rewards = []

for episode in range(100):

    state, info = env.reset()

    total_reward = 0

    for step in range(MAX_STEPS):

        # Greedy action selection

        action = choose_action(state, 0.0)

        next_state, reward, terminated, truncated, info = env.step(action)

        state = next_state

        total_reward += reward

        if terminated or truncated:
            break

    test_rewards.append(total_reward)


# Testing results

print("\nTEST RESULTS")

print("Average Reward:", np.mean(test_rewards))

print("Best Reward:", np.max(test_rewards))

print("Worst Reward:", np.min(test_rewards))


# Testing graph

plt.figure(figsize=(10, 5))

plt.plot(test_rewards, marker="o")

plt.xlabel("Testing Episode")
plt.ylabel("Total Reward")

plt.title("DQN Testing Performance")

plt.grid()

plt.show()


env.close()