# main.py - FINAL VERSION

import game
import torch
import os

# 1. TRAIN THE AGENT (optional)

g = game.Game("dqn_agent", "cpu")  # or "cuda"

# BETTER HYPERPARAMETERS (actually learns!)
hyperparameter = {
    "eps_start": 1.0,
    "eps_end": 0.05,
    "gamma": 0.99,           # ← Very important!
    "batch_size": 128
}

MODEL_PATH = "flappy_dqn_ori.pth"

print("Starting training... (this may take 5-20 minutes)")
g.train_agent(
    draw=False,           # Set True if you want to watch training live
    episodes=3000,        # 2000-4000 usually enough
    batches=50,
    hyperparameter=hyperparameter
)

# SAVE THE TRAINED MODEL
torch.save(g.agent.model.state_dict(), MODEL_PATH)
print(f"MODEL SAVED → {MODEL_PATH}")

print("\nTRAINING DONE! Now watching LIVE DEMO of the trained agent...\n")
input("Press Enter to start demo...")  # Optional pause


# 2. LOAD & RUN LIVE DEMO (perfect flight!)

# Create new game instance
demo = game.Game("dqn_agent", "cpu")

# Load the trained weights
if os.path.exists(MODEL_PATH):
    demo.agent.model.load_state_dict(torch.load(MODEL_PATH))
    demo.agent.epsilon = 0.0  # No exploration → perfect play
    print("Loaded trained model! Watching expert agent...")
else:
    print("No saved model found. Running random agent...")

# RUN LIVE DEMO (you will see the bird fly like a pro!)
score = demo.main(draw=True)
print(f"\nFINAL SCORE: {score}  (should be 50-100+ with good training)")
