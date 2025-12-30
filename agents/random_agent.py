import numpy as np

class Random_agent:
    def __init__(self):
        pass

    def act(self, state, train):
        # Prefer free-fall, occasionally single or double jump
        prob = np.random.randint(0, 100)
        if prob < 5:
            return 2  # double jump (rare)
        if prob < 20:
            return 1  # single jump (infrequent)
        return 0  # free-fall (most of the time)