import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict


# 1. CREATE ENVIRONMENT
#10000 iterations completed, average reward was 45.717, best reward was 265.7, worst reward was -217.9
#Policy iteration implementation builds a transition model from 6,000 random training episodes which creates a potential problem: the model may not accurately represent the actual LunarLander environment.

env = gym.make("LunarLander-v3")

STATE_SIZE = env.observation_space.shape[0]
ACTION_SIZE = env.action_space.n


# 2. HYPERPARAMETERS

ALPHA = 0.1   #range from 0 to 1, needs to be smaller for stable but slower updates
GAMMA = 0.99

EPSILON = 1.0     #exploration probability
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995

EPISODES = 10000
MAX_STEPS = 1000


# 3. STATE DISCRETIZATION

BINS = [
    np.linspace(-1.5, 1.5, 8),
    np.linspace(0, 2.5, 8),
    np.linspace(-1, 1, 8),
    np.linspace(-1, 1, 10),
    np.linspace(-1, 1, 10),
    np.linspace(-2, 2, 8),
]


def discretize_state(state):

    discrete_state = []

    for i in range(6):
        discrete_state.append(
            np.digitize(state[i], BINS[i])
        )

    discrete_state.append(int(state[6]))
    discrete_state.append(int(state[7]))

    return tuple(discrete_state)


# 4. INITIALIZE Q-TABLE

Q = defaultdict(lambda: np.zeros(ACTION_SIZE))


# 5. EPSILON-GREEDY POLICY

def choose_action(state, epsilon):

    if random.random() < epsilon:
        return env.action_space.sample()

    return int(np.argmax(Q[state]))


# 6. Q-LEARNING TRAINING

episode_rewards = []

for episode in range(EPISODES):

    state, info = env.reset()
    state = discretize_state(state)

    total_reward = 0

    for step in range(MAX_STEPS):

        # Choose action using epsilon-greedy
        action = choose_action(state, EPSILON)

        # Perform action
        next_state, reward, terminated, truncated, info = env.step(action)

        next_state = discretize_state(next_state)

        # Q-LEARNING UPDATE
        if terminated or truncated:

            target = reward

        else:

            target = reward + GAMMA * np.max(Q[next_state])

        Q[state][action] += ALPHA * (
            target - Q[state][action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    # Reduce exploration over time
    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )

    if (episode + 1) % 100 == 0:

        average_reward = np.mean(episode_rewards[-100:])

        print(
            f"Episode: {episode + 1}, "
            f"Average Reward: {average_reward:.2f}, "
            f"Epsilon: {EPSILON:.3f}"
        )


# 7. PLOT TRAINING REWARDS

plt.figure(figsize=(10, 5))

plt.plot(episode_rewards, alpha=0.4, label="Episode Reward")

moving_average = [
    np.mean(episode_rewards[max(0, i-99):i+1])
    for i in range(len(episode_rewards))
]

plt.plot(moving_average, label="100 Episode Average")

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning Training Performance")
plt.legend()
plt.grid()

plt.show()


# 8. TEST TRAINED AGENT

test_rewards = []

for episode in range(100):

    state, info = env.reset()
    state = discretize_state(state)

    total_reward = 0

    for step in range(MAX_STEPS):

        # GREEDY POLICY: No exploration
        action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, info = env.step(action)

        state = discretize_state(next_state)

        total_reward += reward

        if terminated or truncated:
            break

    test_rewards.append(total_reward)


print("\nTEST RESULTS")
print("Average Reward:", np.mean(test_rewards))
print("Best Reward:", np.max(test_rewards))
print("Worst Reward:", np.min(test_rewards))


env.close()