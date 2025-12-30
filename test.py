import torch
import game
import os

MODEL_PATH="flappy_dqn_ori.pth"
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
