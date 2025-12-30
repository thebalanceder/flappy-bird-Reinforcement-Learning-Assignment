import torch
import os
import game

g = game.Game("user_agent", "cpu")  # or "cuda"
score = g.main(draw=True)
print(f"\nFINAL SCORE: {score}")
