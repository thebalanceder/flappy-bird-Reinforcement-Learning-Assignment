# Flappy Bird solved with Deep Q-Network (DQN)  
**Reinforcement Learning Assignment**

*The trained DQN agent flies perfectly through pipes (score 50-100+ consistently)*

## Project Overview  
This project implements a **Deep Q-Network (DQN)** agent that learns to play Flappy Bird using only a 3-dimensional state vector (no pixel input).  
The agent successfully solves the game (score ≥ 100) in under 3000 episodes.

## Live Training Graph (Real Example from My Run)  
![Training Progress](result.png)  
*Test score (greedy policy) every 10 episodes. The agent solves the game around episode 1800–2500.*

## How to Run (Super Simple)

### 1. Play the game yourself (feel the difficulty!)  
```bash
python3 play.py
Use SPACE or UP arrow to flap.
```

### 2. Train the DQN agent + watch live progress
```bash
python3 main.py
```
Trains up to 3000 episodes
Shows live Matplotlib graph (updated every 10 episodes)
Automatically saves the trained model as flappy_dqn_ori.pth
Stops early if score ≥ 100
Training usually finishes in 5–15 minutes on a normal laptop.

3. Watch the trained AI fly perfectly (inference only)
```bash
python3 test.py
```
Loads flappy_dqn_ori.pth and runs the agent with ε = 0 (pure greedy).
You will see flawless flight!

File Structure
```text
.
├── play.py               → Play as a human (press SPACE to flap)
├── main.py               → Train the agent + live graph + auto-save model
├── test.py               → Load saved model and watch perfect AI demo
├── game.py               → Game environment and rendering
├── dqn_agent.py          → DQN model, replay buffer, training logic
├── config.py             → All constants
├── objects.py            → Bird, Pipe, Ground classes
├── agents/               → user_agent.py, random_agent.py, dqn_agent.py
├── assets/               → Images, demo.gif, training_graph.png
└── flappy_dqn_ori.pth 
```



## Credits & Acknowledgment
Original repository (adapted from):
https://github.com/Dschobby/flappy_bird_reinforcement_learning
(We kept the clean game engine, added clear file separation, improved training stability, added a separate test script, and created a live training graph.)

