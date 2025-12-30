from config import *
import objects
import pygame
from pygame.locals import *
import random
import sys
import time
import numpy as np
import torch
import agents.user_agent, agents.random_agent, agents.dqn_agent

# LIVE TRAINING GRAPH (matplotlib)
import matplotlib.pyplot as plt
plt.ion()
fig, ax = plt.subplots(figsize=(8, 5))
line, = ax.plot([], [], 'b-', lw=2, label="Test Score")
ax.set_xlim(0, 50)
ax.set_ylim(0, 110)
ax.set_xlabel("Test Episode (every 10 training eps)")
ax.set_ylabel("Score")
ax.set_title("Flappy Bird DQN - Live Training Progress")
ax.grid(True, alpha=0.3)
ax.legend()
scores_history = []
episode_counter = 0

# Agents
AGENTS = ["user_agent", "random_agent", "dqn_agent"]

# Image loading (FIXED PIPE_WIDTH!)
bird_image = pygame.image.load('assets/bird.png')
bird_image = pygame.transform.scale(bird_image, (BIRD_WIDTH, BIRD_HEIGHT))
pipe_image = pygame.image.load('assets/pipe.png')
pipe_image = pygame.transform.scale(pipe_image, (PIPE_WIDTH, PIPE_HEIGHT))
ground_image = pygame.image.load('assets/ground.png')
ground_image = pygame.transform.scale(ground_image, (GROUND_WIDTH, GROUND_HEIGHT))
BACKGROUND = pygame.image.load('assets/background.png')
BACKGROUND = pygame.transform.scale(BACKGROUND, (SCREEN_WIDTH, SCREEN_HEIGHT))


class Game:
    def __init__(self, agent_name, device):
        if agent_name not in AGENTS:
            sys.exit("Agent not defined")
        if device not in ["cpu", "cuda"]:
            sys.exit("Computing device not available")

        if agent_name == "user_agent":
            self.agent = agents.user_agent.User_agent()
            print("Initialize game with: User_agent")
        elif agent_name == "random_agent":
            self.agent = agents.random_agent.Random_agent()
            print("Initialize game with: Random_agent")
        elif agent_name == "dqn_agent":
            self.agent = agents.dqn_agent.DQN_agent(device)
            print("Initialize game with: DQN_agent")
            print(f"Trainable parameters: {sum(p.numel() for p in self.agent.model.parameters())}")

        self.device = device
        self.train = False
        self.current_episode = 0
        self.last_test_score = 0
        self.avg_loss = 0

    def init_game(self):
        self.bird = objects.Bird(bird_image)
        self.ground = objects.Ground(ground_image, 0)
        self.pipes = []
        self.score = 0
        self.turn = 0

        for i in range(3):
            xpos = PIPE_DISTANCE * i + PIPE_DISTANCE
            ysize = random.randint(150, 350)
            self.pipes.append(objects.Pipe(pipe_image, False, xpos, ysize))
            self.pipes.append(objects.Pipe(pipe_image, True, xpos, SCREEN_HEIGHT - ysize - PIPE_GAP))

    def draw_countdown(self, screen, clock):
        font_big = pygame.font.SysFont("freesansbold", 120, bold=True)
        font_score = pygame.font.SysFont("freesansbold", 80, bold=True)

        for i in range(3, 0, -1):
            screen.blit(BACKGROUND, (0, 0))
            self.ground.draw(screen)
            self.bird.draw(screen)
            for p in self.pipes: p.draw(screen)
            self._draw_score(screen, font_score)
            txt = font_big.render(str(i), True, (255, 215, 0))
            outline = font_big.render(str(i), True, (0, 0, 0))
            rect = txt.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 + 50))
            for dx, dy in [(4,4),(4,-4),(-4,4),(-4,-4),(0,4),(4,0),(0,-4),(-4,0)]:
                screen.blit(outline, (rect.x + dx, rect.y + dy))
            screen.blit(txt, rect)
            pygame.display.update()
            time.sleep(1)

        screen.blit(BACKGROUND, (0, 0))
        self.ground.draw(screen)
        self.bird.draw(screen)
        for p in self.pipes: p.draw(screen)
        self._draw_score(screen, font_score)
        go = font_big.render("GO!", True, (0, 255, 100))
        go_o = font_big.render("GO!", True, (0, 0, 0))
        go_r = go.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 + 50))
        for dx, dy in [(5,5),(5,-5),(-5,5),(-5,-5)]:
            screen.blit(go_o, (go_r.x + dx, go_r.y + dy))
        screen.blit(go, go_r)
        pygame.display.update()
        time.sleep(0.7)

    def _draw_score(self, screen, font):
        txt = font.render(str(self.score), True, (255, 255, 255))
        outline = font.render(str(self.score), True, (0, 0, 0))
        rect = txt.get_rect(center=(SCREEN_WIDTH//2, 60))
        for dx, dy in [(3,3),(-3,3),(3,-3),(-3,-3),(0,3),(3,0),(0,-3),(-3,0)]:
            screen.blit(outline, (rect.x + dx, rect.y + dy))
        screen.blit(txt, rect)

    def _draw_training_info(self, screen, font_small):
        lines = [
            f"Episode: {self.current_episode}",
            f"Test Score: {self.last_test_score}",
            f"Avg Loss: {self.avg_loss:.5f}",
            "Training..." if self.train else "Testing..."
        ]
        for i, line in enumerate(lines):
            txt = font_small.render(line, True, (255, 255, 255))
            screen.blit(txt, (10, 10 + i * 25))

    def pipe_handling(self):
        if self.pipes and self.pipes[0].pos[0] <= -100:
            del self.pipes[0]
            del self.pipes[0]
            xpos = PIPE_DISTANCE * 3 - 100
            ysize = random.randint(150, 350)
            self.pipes.append(objects.Pipe(pipe_image, False, xpos, ysize))
            self.pipes.append(objects.Pipe(pipe_image, True, xpos, SCREEN_HEIGHT - ysize - PIPE_GAP))

    def collision(self):
        bird_rect = self.bird.pos

        # Ground & ceiling
        if bird_rect.top < 0 or bird_rect.bottom > SCREEN_HEIGHT - GROUND_HEIGHT:
            return True

        # FIXED: Now checks BOTH top and bottom pipes correctly!
        for pipe in self.pipes:
            pipe_rect = pipe.pos
            if bird_rect.colliderect(pipe_rect):
                return True
        return False

    def score_update(self):
        if self.pipes and self.bird.pos.centerx > self.pipes[0].pos.centerx and not hasattr(self.pipes[0], '_scored'):
            self.pipes[0]._scored = True
            self.pipes[1]._scored = True
            self.score += 1

    def game_state(self):
        state = [0, 0, 0]
        bird_x = self.bird.pos.centerx
        bird_y = self.bird.pos.centery
        for pipe in self.pipes:
            if pipe.pos.right > bird_x:
                dist_x = pipe.pos.left - bird_x
                if not pipe.inverted:
                    lower_y = pipe.pos.bottom
                    dist_y = lower_y - bird_y
                    state = [dist_x / 500, dist_y / 600, self.bird.speed / 20]
                break
        return state

    def reward(self):
        if self.collision():
            return -10
        return 0.1

    def main(self, draw):
        global episode_counter, scores_history, line

        if draw:
            pygame.init()
            screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption('Flappy Bird - DQN Training Live')
            clock = pygame.time.Clock()
            font_big = pygame.font.SysFont("freesansbold", 80, bold=True)
            font_small = pygame.font.SysFont("freesansbold", 24)

        self.init_game()
        active = True

        if draw and isinstance(self.agent, agents.user_agent.User_agent):
            self.draw_countdown(screen, clock)

        while active:
            if draw:
                clock.tick(30)
                screen.blit(BACKGROUND, (0, 0))

                for event in pygame.event.get():
                    if event.type == QUIT:
                        active = False

            state = self.game_state()
            action = self.agent.act(state, self.train)
            # Actions: 0 = free-fall, 1 = single jump, 2 = double jump
            if action == 1:
                self.bird.bump()
            elif action == 2:
                # double jump impulse
                if hasattr(self.bird, 'double_bump'):
                    self.bird.double_bump()
                else:
                    self.bird.bump()
            if action == -1:
                active = False

            self.bird.update()
            for pipe in self.pipes:
                pipe.update()

            self.ground.pos[0] -= GAME_SPEED
            if self.ground.pos[0] <= -GROUND_WIDTH + SCREEN_WIDTH:
                self.ground.pos[0] = 0

            self.score_update()
            self.pipe_handling()

            if self.collision():
                active = False

            if self.train:
                next_state = self.game_state()
                reward = self.reward()
                self.agent.buffer[0].append(state)
                self.agent.buffer[1].append(next_state)
                self.agent.buffer[2].append(reward)
                self.agent.buffer[3].append(action)

            if draw:
                self.bird.draw(screen)
                self.ground.draw(screen)
                screen.blit(ground_image, (self.ground.pos[0] + GROUND_WIDTH, self.ground.pos[1]))
                for pipe in self.pipes:
                    pipe.draw(screen)

                self._draw_score(screen, font_big)
                if isinstance(self.agent, agents.dqn_agent.DQN_agent):
                    self._draw_training_info(screen, font_small)

                pygame.display.update()

            if self.score >= 100:
                active = False

        if draw:
            pygame.quit()

        # UPDATE LIVE GRAPH (only after test episodes)
        if not self.train and isinstance(self.agent, agents.dqn_agent.DQN_agent):
            global episode_counter, scores_history, line
            episode_counter += 10
            scores_history.append(self.score)
            xs = list(range(10, episode_counter + 1, 10))
            line.set_data(xs[:len(scores_history)], scores_history)
            ax.set_xlim(0, max(50, episode_counter + 20))
            ax.set_ylim(0, max(110, max(scores_history, default=0) + 10))
            fig.canvas.draw()
            fig.canvas.flush_events()

        return self.score

    def train_agent(self, draw, episodes, batches, hyperparameter):
        if not isinstance(self.agent, agents.dqn_agent.DQN_agent):
            sys.exit("Agent not trainable")

        self.train = True
        print("Starting DQN training with live visualization...")

        # Apply hyperparameters to agent if provided
        if isinstance(hyperparameter, dict):
            if "gamma" in hyperparameter:
                self.agent.gamma = hyperparameter["gamma"]
            if "batch_size" in hyperparameter:
                self.agent.batch_size = hyperparameter["batch_size"]
            if "lr" in hyperparameter:
                # update optimizer with new learning rate
                self.agent.lr = hyperparameter["lr"]
                self.agent.optimizer = torch.optim.Adam(self.agent.model.parameters(), lr=self.agent.lr)

        for ep in range(1, episodes + 1):
            self.current_episode = ep

            # Decay epsilon
            eps = hyperparameter["eps_end"] + (hyperparameter["eps_start"] - hyperparameter["eps_end"]) * np.exp(-ep / episodes * 8)
            self.agent.epsilon = eps

            # Training episode
            self.main(draw=False)

            # Train network
            total_loss = 0
            for _ in range(batches):
                total_loss += self.agent.train()
            self.avg_loss = total_loss / batches if batches > 0 else 0

            # Test every 10 episodes
            if ep % 10 == 0 or ep == 1:
                self.train = False
                self.last_test_score = self.main(draw=False)
                self.train = True
                print(f"Episode {ep:4d} | Loss: {self.avg_loss:.5f} | Test Score: {self.last_test_score}")

            if self.last_test_score >= 100:
                print("SOLVED! Agent reached score 100!")
                break

        self.train = False
        print("Training finished!")
