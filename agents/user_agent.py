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
                if event.key == K_DOWN or event.key == K_RCTRL or event.key == K_LCTRL:
                    return 2
        # Continuous flap if holding space/UP
        if keys[K_SPACE] or keys[K_UP]:
            return 1
        # Hold down for double-jump
        if keys[K_DOWN] or keys[K_RCTRL] or keys[K_LCTRL]:
            return 2
        return 0
