import pygame
from pygame.locals import *

class User_agent:
    def __init__(self):
        pass

    def act(self, state, train):
        # FIXED: Return 1 IMMEDIATELY if space/UP pressed (don't drain event queue)
        keys = pygame.key.get_pressed()
        for event in pygame.event.get():
            if event.type == QUIT:
                return -1
            if event.type == KEYDOWN:
                if event.key == K_SPACE or event.key == K_UP:
                    return 1
        # Continuous flap if holding space/UP
        if keys[K_SPACE] or keys[K_UP]:
            return 1
        return 0
