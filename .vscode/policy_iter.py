import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
from collections import defaultdict


# 1. CREATE THE ENVIRONMENT
#The policy iteration convergence graph has a saw tooth pattern because of the policy evaluation and improvement stage.
#This is because delta which is the instant converging value changes as the policy is been improved
#11 policy iterations completed, average reward was -128.418. This is better than value iteration because its policy is updated each time

env = gym.make("LunarLander-v3")

STATE_SIZE = env.observation_space.shape[0]
ACTION_SIZE = env.action_space.n

GAMMA = 0.95     #value of GAMMA, shows the importance given to future reward
THETA = 0.001    #determines when the iteration should stop when the difference between 2 successful state values is 0.001

TRAINING_EPISODES = 6000
MAX_STEPS = 1000

print("State size:", STATE_SIZE)
print("Action size:", ACTION_SIZE)


# 2. DISCRETIZE THE STATE

# Each continuous observation has its own bins.

BINS = [
    np.linspace(-1.5, 1.5, 8),   # Horizontal position
    np.linspace(0, 2.5, 8),      # Vertical position
    np.linspace(-1, 1, 8),       # Horizontal velocity
    np.linspace(-1, 1, 10),       # Vertical velocity
    np.linspace(-1, 1, 10),       # Angle
    np.linspace(-2, 2, 8),       # Angular velocity
]  #linspace(min, max, 8 divisions) where numbers below 8 is less accurate but faster while above 8 discretize the state better but consume more memory

def discretize_state(state):

    discrete = []

    for i in range(6):

        value = np.digitize(state[i], BINS[i])

        discrete.append(value)

    # The last two observations represent leg contact.
    discrete.append(int(state[6]))
    discrete.append(int(state[7]))

    return tuple(discrete)


# 3. COLLECT EXPERIENCE

# Model:
# (state, action) -> possible next states

model = defaultdict(dict)

visited_states = set()


def collect_experience():

    print("\nCollecting environment experience")

    for episode in range(TRAINING_EPISODES):

        state, info = env.reset()

        state = discretize_state(state)

        done = False

        for step in range(MAX_STEPS):

            action = env.action_space.sample()

            next_state, reward, terminated, truncated, info = env.step(action)

            next_state = discretize_state(next_state)

            done = terminated or truncated

            visited_states.add(state)
            visited_states.add(next_state)

            key = (state, action)

            outcome = (next_state, done)

            if outcome not in model[key]:

                model[key][outcome] = [0, 0.0]

            model[key][outcome][0] += 1
            model[key][outcome][1] += reward

            state = next_state

            if done:
                break

        if (episode + 1) % 500 == 0:

            print(f"Collected {episode + 1}/{TRAINING_EPISODES} episodes")


    print("\nExperience collection completed.")

    print("Number of visited states:", len(visited_states))


# 4. POLICY ITERATION
def policy_iteration():

    print("\nStarting Policy Iteration...")

    V = defaultdict(float)
    policy = {}

    states = list(visited_states)

    # Find the actions that have been observed for each state
    available_actions = {}

    for state in states:
        actions = []

        for action in range(ACTION_SIZE):
            if (state, action) in model:
                actions.append(action)

        if actions:
            available_actions[state] = actions

    # Initialise a random policy using observed actions
    for state in available_actions:
        policy[state] = random.choice(available_actions[state])

    policy_iteration_count = 0
    delta_history = []

    while True:

        # 1. POLICY EVALUATION

        print("\nEvaluating current policy...")

        while True:

            delta = 0
            new_values = {}

            for state in states:

                if state not in policy:
                    new_values[state] = 0
                    continue

                action = policy[state]

                key = (state, action)

                total_count = sum(
                    data[0] for data in model[key].values()
                )

                state_value = 0

                for (next_state, done), data in model[key].items():

                    count = data[0]

                    average_reward = data[1] / count

                    probability = count / total_count

                    future_value = 0 if done else V[next_state]

                    state_value += probability * (
                        average_reward + GAMMA * future_value
                    )

                new_values[state] = state_value

                delta = max(
                    delta,
                    abs(state_value - V[state])
                )

            # Update all state values
            for state in states:
                V[state] = new_values[state]

            delta_history.append(delta)

            if delta < THETA:
                break

        # 2. POLICY IMPROVEMENT

        print("Improving policy...")

        policy_stable = True

        for state in available_actions:

            old_action = policy[state]

            best_action = old_action
            best_value = float("-inf")

            for action in available_actions[state]:

                key = (state, action)

                total_count = sum(
                    data[0] for data in model[key].values()
                )

                action_value = 0

                for (next_state, done), data in model[key].items():

                    count = data[0]

                    average_reward = data[1] / count

                    probability = count / total_count

                    future_value = 0 if done else V[next_state]

                    action_value += probability * (
                        average_reward + GAMMA * future_value
                    )

                if action_value > best_value:

                    best_value = action_value
                    best_action = action

            policy[state] = best_action

            if old_action != best_action:
                policy_stable = False

        policy_iteration_count += 1

        print(
            f"Policy Iteration: {policy_iteration_count}, "
            f"Policy Stable: {policy_stable}"
        )

        # Stop when the policy no longer changes
        if policy_stable:
            break

    print("\nPolicy Iteration completed!")

    print("Total policy iterations:", policy_iteration_count)

    # Plot convergence
    plt.figure(figsize=(10, 5))

    plt.plot(delta_history)

    plt.xlabel("Evaluation Sweeps")
    plt.ylabel("Delta")

    plt.title("Policy Iteration Convergence")

    plt.yscale("log")
    plt.grid(True)

    plt.show()

    return V, policy

# 5. TEST THE LEARNED POLICY

def test_policy(policy, episodes=100):

    print("\nTesting learned policy...")

    rewards = []

    for episode in range(episodes):

        state, info = env.reset()

        state = discretize_state(state)

        total_reward = 0

        for step in range(MAX_STEPS):

            action = policy.get(state)

            # If the state was never explored,
            # use a random action.

            if action is None:

                action = env.action_space.sample()

            next_state, reward, terminated, truncated, info = env.step(action)

            state = discretize_state(next_state)

            total_reward += reward

            if terminated or truncated:

                break

        rewards.append(total_reward)


        print(
            f"Episode {episode + 1}: "
            f"Reward = {total_reward:.2f}"
        )

    plt.figure(figsize=(10, 5))
    
    plt.plot(range(1, episodes + 1), rewards, marker='o')
    
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    
    plt.title("LunarLander Performance")
    
    plt.grid(True)
    
    plt.show()

    print("\nAverage reward:", np.mean(rewards))


# 6. MAIN PROGRAM

if __name__ == "__main__":

    collect_experience()

    V, policy = policy_iteration()

    test_policy(policy)

    env.close()
