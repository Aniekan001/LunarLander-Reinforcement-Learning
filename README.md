# REINFORCEMENT LEARNING PROJECT REPORT

In our team’s project, four reinforcement learning approaches were implemented and experimented to solve the LunarLander –v3 environment using Gymnasium. We investigated how different reinforcement learning algorithms learn to control a lunar lander. These are as follows:

1. Value Iteration
2. Policy Iteration
3. Q-learning
4. Deep Q-Network (DQN)

# ENVIRONMENT AND PROBLEM

The project uses `env = gym.make("LunarLander-v3")` which creates the environment from Gymnasium. The environment gives feedback to the autonomous agent through rewards and penalties after every action.

Our code gets the state size of the environment using:

```python
state_size = env.observation_space.shape[0]
```

The agent then gets 8 observations showing the current condition of the spacecraft. The agent observes the following:

1. Horizontal position: the position of the agent relative to the landing platform.
2. Vertical position: the height of the agent above the ground
3. Horizontal velocity: the speed and direction of the horizontal movement
4. Vertical velocity: the speed and direction of the vertical movement
5. Angle: the tilt of the agent at any position
6. Left leg contact: this shows if the left landing leg touches the ground
7. Right leg contact: this shows if the right landing leg touches the ground

These observations are continuous which means that they can change to different values, they are not restricted to few predefined state. This property of the environment create a problem for tabular reinforcement learning algorithms such as value iteration, policy iteration, q-learning and so on.

The autonomous agent can take different actions and it is gotten from:

```python
action_size = env.action_space.n
```

This gives a result of 4 and the actions the agent can take are as follows:

1. Do nothing
2. Fire the left orientation engine
3. Fire the main engine
4. Fire the right orientation engine

The agent current state determines the further action it has to take to go to the next state. For example, if the agent is tilted left, the right orientation engine can correct its angle. These actions are improved after consistent learning.

The agent goal is to find an optimal policy that maximizes the cumulative reward obtained during an episode. An agent is successful if it lands safely and minimize unnecessary movement and engine usage.

# METHODS

## VALUE ITERATION

Value iteration is a model-based reinforcement learning approach that tries to determine the optimal value of each state. It does not directly learn from individual action selections during policy execution, it first gets experiences to build an approximate model of the environment. This was implemented in `val_iterate.py`.

The environment uses continuous observations and our code converts them to discrete states, this causes some precisions to be lost. This is done by declaring `BINS` which divides the first 6 observations into intervals, since the final 2 observations are already in binary, they are converted directly. This is important because value iteration works on only discrete states.

All state values are initially set to a value of 0. The equation of Value Iteration is the Bellman equation which is:

\[
V_{k+1}(s)= \max_a \sum_{s'}P(s'|s,a) [r+\gamma V_k(s')]
\]

Where Gamma determines the importance of future rewards, while average reward refers to the expected immediate reward and future reward is the estimated value of the next state. The resulting maximum value becomes the updated value for the next state. When the approximate change in successive state values is less than 0.001 as was defined, the algorithm stops.

## POLICY ITERATION

Policy iteration is also a model based approach. This iteration alternates between two major operations which are: Policy evaluation and Policy improvement. This implementation also has to discretize states and collect environmental experiences. After collecting experiences in this approach, the actions observed for each state are identified. The policy can then be initialized randomly from the experience collected.

Policy evaluation determines how good the current policy is and update it if need be to a better one.

The Bellman equation used is:

\[
V^\pi(s)= \sum_{s'}P(s'|s,\pi(s)) [r+\gamma V^\pi(s')]
\]

The policy select the action to use in each state and the code retrieves the action and calculates the expected value of the resulting transitions.

Policy improvement is set to improve the current policy by examining the available actions and selects the action with the highest expected value.

Mathematically,

\[
\pi_{\text{new}}(s)= \arg\max_a \sum_{s'}P(s'|s,a) [r+\gamma V^\pi(s')]
\]

The algorithm ends when successive policy’s actions do not change. This is implemented in `policy_iter.py`

## Q-LEARNING

Q-learning is a model-free reinforcement learning algorithm which does not need to construct a transition model before learning instead it learns directly from interactions with the environment. The q-table is initialized with 0s for all actions in each state then as the agent interacts with the environment, the values are updated. The implementation uses an Epsilon-greedy policy by selecting a random action with probability epsilon or selecting an action with the highest estimated Q-value with probability 1-epsilon. This approximates the fraction of times meant for exploration and the fraction of time meant for exploitation. In this implementation, the agent start exploring and gradually learn to use its gained knowledge. The mathematical equation for Q update is:

\[
Q(s,a)\leftarrow Q(s,a)+ \alpha[ r+\gamma\max_{a'}Q(s',a') -Q(s,a)]
\]

Where alpha is the learning rate and gamma is the discount factor. A smaller learning rate tends to produce smaller updates but a larger learning rate gives more aggressive updates. The agent always select the action with the highest estimated Q-value. This is implemented in `q_learning_td.py`

## DEEP Q-NETWORK (DQN)

DQN is a complex form of Q-learning that uses neural network instead of a Q-table. This gives better results because it deals with continuous state spaces or problems that have too many possible states for a lookup table. The implementation has 4 layers where the first layer receives the states, the hidden layers extracts the features of the states, learn some complex relationships and the output layer predicts Q values for each actions. The neural network function, ReLU activation function introduce non-linearity into the network which allows the model to learn complex relationships between observation and actions. The policy network predicts 4 Q-values for every state and the agent only needs the value corresponding to the action it performs. To calculates the target Q-value, this equation used is:

\[
y=r+\gamma(1-d)\max_{a'}Q_{\text{target}}(s',a')
\]

Where d is the terminal indicator and Q is the target network prediction. This is implemented in `dqn_learning.py`

## REWARD AND PENALTY DESIGN

The environment has built in rewards to encourage the agent to land safely and several factors are put into consideration. The agent receives better rewards as it approaches the landing platform while moving away from the platform reduces it reward. The environment also discourages excessive fast movement to prevent crashing. The agent also has to maintain a relatively upright orientation to get a reward. When the landing leg touches the ground, a +10 reward is also given to encourage stable landing. The environment also encourages the agent use its engines efficiently. Terminal rewards for successful landing is also given and a penalty for crashing or leaving the viewport is given. The agent is rewarded for improving its position, reducing its velocity and maintaining stability at each movement. This is represented mathematically by the following formulae:

\[
F(s)= -100\sqrt{x^2+y^2} -100\sqrt{v_x^2+v_y^2} -100|\theta| +10L+10R
\]

The reward function provides feedbacks before the spacecraft successfully lands which makes learning informative.

## EXPLORATION

For the value iteration and policy iteration, random experiences are collected and then used to construct a transition model. In q-learning and DQN, epsilon-greedy principle is used where the agent initially explores only and as training progresses, epsilon decreases which means learning from existing knowledge begins to start. Mathematically:

\[
\epsilon_{new}= \max(\epsilon_{min}, \epsilon_{old}\times decay)
\]

## EXPERIMENTS AND COMPARISONS

In value iteration, the state values are updated using the maximum expected action values while in policy iteration, the current policy is first evaluated then it is improved. Value iteration took 10,296 iterations while policy iteration took just 11 iterations and the average reward for value iteration was      -284.89 while for policy iteration, it was -128.42 when the discount factor was 0.99. Policy iteration performed better because it repeatedly evaluates it current action before improving it which makes it use less iterations.

<img width="303" height="158" alt="image" src="https://github.com/user-attachments/assets/eda6d766-384a-4d1c-a32e-31f189d17156" />


<img width="320" height="167" alt="image" src="https://github.com/user-attachments/assets/1934a1e1-4f9b-4b0d-8356-4768daedd9d5" />


*Figure 1: Value Iteration-Delta against Iteration*

*Figure 2: Value Iteration Performance*

<img width="320" height="166" alt="image" src="https://github.com/user-attachments/assets/eaea3859-77dd-49d8-837d-4c93aa4f579f" />


<img width="295" height="156" alt="image" src="https://github.com/user-attachments/assets/4877f921-81ec-4e59-9639-311a189148e3" />


*Figure 3: Policy Iteration Convergence Graph*

*Figure 4: Policy Iteration Performance*

In the delta against iteration graph, the decreasing trend shows that the value estimates are approaching convergence. The policy iteration convergence graph has a sawtooth appearance because policy evaluation and improvement alternate.

Q-learning and DQN estimate their action values differently, q-learning stores discretized state values while DQN learns a function that estimates action values from the continuous observations. Q-learning is not stable because discretization reduces observations’ precisions, and this prevents Q-learning to differentiate between situations that require different actions. DQN have some challenges where hyperparameter selection becomes complicated and neural network training require more computation.

Q-learning performed better than value iteration and policy iteration because it learned directly through interactions with the environment while policy iteration used a model-based environment.

<img width="433" height="230" alt="image" src="https://github.com/user-attachments/assets/eaff45b6-d561-4cef-be21-1a92c643710e" />


*Figure 5: Q-learning Episodes Reward*

<img width="454" height="239" alt="image" src="https://github.com/user-attachments/assets/6cb9e19f-dc52-47a5-be13-70a696a80586" />


*Figure 6: DQN Episodes Rewards*

## RESULTS

| ALGORITHM | TRAINING EPISODE | RECORDED ITERATIONS | RECORDED AVERAGE REWARD | BEST REWARD | WORST REWARD |
|---|---|---|---|---|---|
| Value Iteration | 6000 | 10,296 | -284.89 | - | - |
| Policy Iteration | 6000 | 11 policy iteration | -128.42 | - | - |
| Q-learning | 10000 | 10,000 | 45.72 | 265.7 | -217.9 |
| DQN | 1000 | 1,000 | 205.3 | 297.4 | -99.8 |

## STEPS TO RUN THE PROJECT

This project uses Python, Gymnasium, NumPy, Matplotlib and PyTorch.

1. Install the dependencies: On VS Code terminal, install the following:

   ```bash
   pip install numpy matplotlib "gymnasium[box2d]" torch
   ```

2. Run Value Iteration:

   ```bash
   python val_iterate.py
   ```

3. Run Policy Iteration:

   ```bash
   python policy_iter.py
   ```

4. Run Q-learning:

   ```bash
   python q_learning_td.py
   ```

5. Run DQN:

   ```bash
   python dqn_learning.py
   ```

Here the trained network is saved as **`dqn_lunarlander.pth`**

## CONCLUSION

In q-learning, the model was constructed from random exploratory actions over 6000 episodes. The model is just an approximation of the actual environment since it was discretized, which has limits on the accuracy of the learned policy. Policy iteration became stable after 11 policy improvement iterations but the result is still low illustrating that the learned policy did not achieve successful landings. DQN has the best recorded average reward among the four algorithms because it uses the original continuous observations and its neural network approximated the Q-values of different state-action pairs. This captured more complex relationships in the environment.

The results therefore show the disadvantages of discretization and the importance of effective policy learning in continuous environment.
