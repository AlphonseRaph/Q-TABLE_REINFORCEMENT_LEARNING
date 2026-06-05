import numpy as np
import random

num_states = 16
num_actions=4

q_table = np.zeros((num_states, num_actions)) # creates a 2D matrix

exploration_rate = 1.0 
learning_rate = 0.1
discount_factor = 0.9
min_exploration_rate = 0.01
decay_rate = 0.995

for i in range(10000): # episodes
    state = np.random.randint(1, 15) # start from a random state
    done = False

    # e-greedy policy
    while not done:
        num = np.random.random() # generates a random number between 0 and 1
        if num < exploration_rate: # e-greedy action selection
            action = np.random.randint(0, num_actions)
        else:
            action = np.argmax(q_table[state])
    
        # GRID physics
        # convert state to x and y coordinates
        x = state % 4
        y = state // 4

        # update x and y coordinates based on action
        if action == 0: # Up
            y -= 1
        elif action == 1: # Down
            y += 1
        elif action == 2: # Left
            x -= 1
        else: # Right
            x += 1

        # move to the next state, if it's out of bounds, stay in the same state
        if x < 0 or x > 3 or y < 0 or y > 3:
            next_state = state
        else:
            next_state = y * 4 + x

        
        reward = -1
        if next_state == 15 or next_state == 0:
            done = True
            #  exploration–exploitation trade-off
            exploration_rate = max(min_exploration_rate, exploration_rate * decay_rate)
        
        # update Q-table using the Q-learning formula
        max_future_value = np.max(q_table[next_state])
        temporal_difference = reward + (discount_factor * max_future_value) 
        q_table[state, action] = q_table[state, action] + learning_rate * (temporal_difference - q_table[state, action])

        # update state
        state = next_state

print(q_table)

