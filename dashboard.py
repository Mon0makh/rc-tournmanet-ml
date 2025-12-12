"""
Dashboard for Car Arena Tournament - displays car parameters, camera views, and tournament standings.
"""

import pygame
import numpy as np
import math
import pybullet as p
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from core.arena_env import CarArenaEnv
from core.base_agent import BaseAgent, RandomAgent


@dataclass
class TournamentStats:
    """Tournament statistics for each agent."""
    wins: int = 0
    total_score: float = 0.0
    total_crystals: int = 0
    matches_played: int = 0
    rating: float = 1000.0  # ELO-like rating


class Dashboard:
    """
    Visual dashboard showing:
    - Car camera views (Grayscale + Depth)
    - Energy bars
    - Score
    - Speed
    - Mini-map with car positions
    - Tournament standings
    """

    # Colors
    BG_COLOR = (30, 30, 35)
    PANEL_COLOR = (45, 45, 50)
    TEXT_COLOR = (220, 220, 220)
    ENERGY_COLOR = (50, 200, 80)
    ENERGY_LOW_COLOR = (200, 80, 50)
    SCORE_COLOR = (80, 150, 220)
    BORDER_COLOR = (70, 70, 80)
    GOLD_COLOR = (255, 215, 0)
    SILVER_COLOR = (192, 192, 192)
    BRONZE_COLOR = (205, 127, 50)

    CAR_COLORS = [
        (200, 60, 60),    # Red
        (60, 60, 200),    # Blue
        (60, 200, 60),    # Green
        (200, 200, 60),   # Yellow
    ]

    def __init__(self, num_cars: int = 4, width: int = 1400, height: int = 850):
        pygame.init()
        pygame.display.set_caption("Car Arena Tournament")

        self.width = width
        self.height = height
        self.num_cars = num_cars

        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 22)
        self.font_tiny = pygame.font.Font(None, 18)

        # Layout calculations
        self.cam_scale = 3  # Scale up 85x50 camera
        self.cam_width = 85 * self.cam_scale
        self.cam_height = 50 * self.cam_scale

        # Panel dimensions
        self.panel_width = self.cam_width + 40
        self.panel_height = self.cam_height * 2 + 180

        # Mini-map
        self.minimap_size = 250
        self.minimap_x = width - self.minimap_size - 20
        self.minimap_y = 20

    def _draw_panel(self, x: int, y: int, car_idx: int,
                    name: str, grayscale: np.ndarray, depth: np.ndarray,
                    energy: float, max_energy: float,
                    score: float, speed: float, alive: bool) -> None:
        """Draw a single car panel."""
        # Panel background
        panel_rect = pygame.Rect(x, y, self.panel_width, self.panel_height)
        pygame.draw.rect(self.screen, self.PANEL_COLOR, panel_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.BORDER_COLOR, panel_rect, 2, border_radius=10)

        # Car name and status
        color = self.CAR_COLORS[car_idx % len(self.CAR_COLORS)]
        status = "ALIVE" if alive else "DEAD"
        status_color = (100, 200, 100) if alive else (200, 100, 100)

        # Title bar
        title_rect = pygame.Rect(x, y, self.panel_width, 35)
        pygame.draw.rect(self.screen, color, title_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PANEL_COLOR,
                        pygame.Rect(x, y + 20, self.panel_width, 20))

        title_text = self.font_medium.render(f"{name}", True, (255, 255, 255))
        self.screen.blit(title_text, (x + 10, y + 8))

        status_text = self.font_small.render(status, True, status_color)
        self.screen.blit(status_text, (x + self.panel_width - 60, y + 10))

        curr_y = y + 40

        # Grayscale Camera view
        gray_label = self.font_small.render("Camera (Grayscale)", True, self.TEXT_COLOR)
        self.screen.blit(gray_label, (x + 10, curr_y))
        curr_y += 22

        if alive and grayscale is not None:
            # grayscale уже 2D (50, 85) uint8 — конвертируем в RGB для pygame
            gray_rgb = np.stack([grayscale, grayscale, grayscale], axis=-1)
            gray_surface = pygame.surfarray.make_surface(
                np.transpose(gray_rgb, (1, 0, 2))
            )
            gray_surface = pygame.transform.scale(gray_surface, (self.cam_width, self.cam_height))
        else:
            gray_surface = pygame.Surface((self.cam_width, self.cam_height))
            gray_surface.fill((50, 50, 50))
            if not alive:
                dead_text = self.font_large.render("DEAD", True, (150, 50, 50))
                text_rect = dead_text.get_rect(center=(self.cam_width // 2, self.cam_height // 2))
                gray_surface.blit(dead_text, text_rect)

        self.screen.blit(gray_surface, (x + 20, curr_y))
        pygame.draw.rect(self.screen, self.BORDER_COLOR,
                        pygame.Rect(x + 20, curr_y, self.cam_width, self.cam_height), 1)
        curr_y += self.cam_height + 10

        # Depth Camera view
        depth_label = self.font_small.render("Depth Map", True, self.TEXT_COLOR)
        self.screen.blit(depth_label, (x + 10, curr_y))
        curr_y += 22

        if alive and depth is not None:
            depth_normalized = np.clip(depth / 20.0, 0, 1)
            depth_colored = self._colorize_depth(depth_normalized)
            depth_surface = pygame.surfarray.make_surface(
                np.transpose(depth_colored, (1, 0, 2))
            )
            depth_surface = pygame.transform.scale(depth_surface, (self.cam_width, self.cam_height))
        else:
            depth_surface = pygame.Surface((self.cam_width, self.cam_height))
            depth_surface.fill((30, 30, 30))

        self.screen.blit(depth_surface, (x + 20, curr_y))
        pygame.draw.rect(self.screen, self.BORDER_COLOR,
                        pygame.Rect(x + 20, curr_y, self.cam_width, self.cam_height), 1)
        curr_y += self.cam_height + 15

        # Stats
        # Energy bar
        energy_pct = max(0, energy / max_energy)
        bar_width = self.panel_width - 100
        bar_height = 18

        energy_label = self.font_small.render(f"Energy: {energy:.0f}", True, self.TEXT_COLOR)
        self.screen.blit(energy_label, (x + 10, curr_y))

        bar_x = x + 100
        bar_color = self.ENERGY_COLOR if energy_pct > 0.3 else self.ENERGY_LOW_COLOR

        pygame.draw.rect(self.screen, (60, 60, 60),
                        pygame.Rect(bar_x, curr_y, bar_width, bar_height), border_radius=4)
        if energy_pct > 0:
            pygame.draw.rect(self.screen, bar_color,
                            pygame.Rect(bar_x, curr_y, int(bar_width * energy_pct), bar_height),
                            border_radius=4)
        pygame.draw.rect(self.screen, self.BORDER_COLOR,
                        pygame.Rect(bar_x, curr_y, bar_width, bar_height), 1, border_radius=4)
        curr_y += 25

        # Score
        score_label = self.font_small.render(f"Score: {score:.0f}", True, self.SCORE_COLOR)
        self.screen.blit(score_label, (x + 10, curr_y))

        # Speed
        speed_label = self.font_small.render(f"Speed: {speed:.1f}", True, self.TEXT_COLOR)
        self.screen.blit(speed_label, (x + 130, curr_y))

    def _colorize_depth(self, depth: np.ndarray) -> np.ndarray:
        """Convert normalized depth to colored image."""
        r = np.clip((1 - depth) * 100 + depth * 250, 0, 255).astype(np.uint8)
        g = np.clip((1 - depth) * 50 + depth * 200, 0, 255).astype(np.uint8)
        b = np.clip((1 - depth) * 150 + depth * 50, 0, 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    def _draw_minimap(self, env: CarArenaEnv, car_positions: List[tuple]) -> None:
        """Draw mini-map with car positions and crystals."""
        minimap_rect = pygame.Rect(self.minimap_x, self.minimap_y,
                                   self.minimap_size, self.minimap_size)
        pygame.draw.rect(self.screen, self.PANEL_COLOR, minimap_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.BORDER_COLOR, minimap_rect, 2, border_radius=10)

        title = self.font_medium.render("Arena Map", True, self.TEXT_COLOR)
        self.screen.blit(title, (self.minimap_x + 10, self.minimap_y + 5))

        map_margin = 30
        map_size = self.minimap_size - map_margin * 2
        map_x = self.minimap_x + map_margin
        map_y = self.minimap_y + map_margin

        pygame.draw.rect(self.screen, (40, 50, 40),
                        pygame.Rect(map_x, map_y, map_size, map_size))

        arena_size = env.ARENA_SIZE
        scale = map_size / arena_size

        def to_map_coords(x, y):
            mx = map_x + map_size / 2 + x * scale
            my = map_y + map_size / 2 - y * scale
            return int(mx), int(my)

        # Draw hills as elevation circles
        for hill in getattr(env, 'hills_info', []):
            hx, hy = to_map_coords(hill['x'], hill['y'])
            r = int(hill['radius'] * scale)
            r = max(3, r)
            # Draw concentric circles to show elevation
            for i in range(3, 0, -1):
                inner_r = r * i // 3
                intensity = 45 + i * 12
                pygame.draw.circle(self.screen, (intensity, intensity + 15, intensity - 5),
                                 (hx, hy), inner_r)

        # Dashed border to indicate wrap-around
        pygame.draw.rect(self.screen, (100, 100, 120),
                        pygame.Rect(map_x, map_y, map_size, map_size), 2)

        # Draw mud zones
        for mx, my, radius in env.mud_zones:
            cx, cy = to_map_coords(mx, my)
            r = int(radius * scale)
            pygame.draw.circle(self.screen, (80, 50, 30), (cx, cy), r)

        # Draw ice zones
        for ix, iy, radius in env.ice_zones:
            cx, cy = to_map_coords(ix, iy)
            r = int(radius * scale)
            pygame.draw.circle(self.screen, (100, 150, 180), (cx, cy), r)

        # Draw obstacles (rocks and ramps)
        for obs in getattr(env, 'obstacle_info', []):
            ox, oy = to_map_coords(obs['x'], obs['y'])
            if obs['type'] == 'rock':
                # Gray square for rocks
                size = int(obs['size'] * scale * 2)
                size = max(3, size)
                rect = pygame.Rect(ox - size//2, oy - size//2, size, size)
                pygame.draw.rect(self.screen, (120, 120, 120), rect)
                pygame.draw.rect(self.screen, (80, 80, 80), rect, 1)
            elif obs['type'] == 'ramp':
                # Brown rectangle for ramps (rotated)
                w = int(obs['width'] * scale * 2)
                h = int(obs['height'] * scale * 2)
                w, h = max(4, w), max(2, h)
                # Draw rotated ramp indicator
                angle = obs.get('angle', 0)
                import math as m
                cos_a, sin_a = m.cos(angle), m.sin(angle)
                # Simple rotated rectangle as 4 points
                hw, hh = w/2, h/2
                points = [
                    (ox + cos_a*hw - sin_a*hh, oy - (sin_a*hw + cos_a*hh)),
                    (ox + cos_a*hw + sin_a*hh, oy - (sin_a*hw - cos_a*hh)),
                    (ox - cos_a*hw + sin_a*hh, oy - (-sin_a*hw - cos_a*hh)),
                    (ox - cos_a*hw - sin_a*hh, oy - (-sin_a*hw + cos_a*hh)),
                ]
                pygame.draw.polygon(self.screen, (140, 100, 60), points)
                pygame.draw.polygon(self.screen, (100, 70, 40), points, 1)

        # Draw crystals with different shapes
        for crystal in env.crystals:
            if crystal.collected:
                continue
            cx, cy = to_map_coords(crystal.position[0], crystal.position[1])
            if crystal.crystal_type == 'green':
                # Ромб (diamond)
                color = (50, 200, 80)
                pts = [(cx, cy-5), (cx+4, cy), (cx, cy+5), (cx-4, cy)]
                pygame.draw.polygon(self.screen, color, pts)
            elif crystal.crystal_type == 'blue':
                # Пирамида вверх (triangle pointing up)
                color = (80, 150, 230)
                pts = [(cx, cy-5), (cx+4, cy+4), (cx-4, cy+4)]
                pygame.draw.polygon(self.screen, color, pts)
            else:
                # Перевёрнутая пирамида (triangle pointing down)
                color = (200, 80, 80)
                pts = [(cx-4, cy-4), (cx+4, cy-4), (cx, cy+5)]
                pygame.draw.polygon(self.screen, color, pts)

        # Draw cars
        for i, (pos, forward, alive) in enumerate(car_positions):
            if not alive:
                continue
            cx, cy = to_map_coords(pos[0], pos[1])
            color = self.CAR_COLORS[i % len(self.CAR_COLORS)]

            pygame.draw.circle(self.screen, color, (cx, cy), 6)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 6, 1)

            fx = cx + int(forward[0] * 12)
            fy = cy - int(forward[1] * 12)
            pygame.draw.line(self.screen, (255, 255, 255), (cx, cy), (fx, fy), 2)

        # Legend with crystal shapes
        legend_y = self.minimap_y + self.minimap_size - 55
        legend_x = self.minimap_x + 8

        # Draw legend items with different shapes for crystals
        legend_items = [
            ('diamond', (50, 200, 80), "Green"),    # Ромб
            ('pyramid', (80, 150, 230), "Blue"),    # Пирамида
            ('inv_pyr', (200, 80, 80), "Red"),      # Перевёрнутая
            ('square', (120, 120, 120), "Rock"),
            ('rect', (140, 100, 60), "Ramp"),
            ('circle', (70, 85, 65), "Hill"),
        ]
        for i, (shape, color, label) in enumerate(legend_items):
            x = legend_x + (i % 3) * 80
            y = legend_y + (i // 3) * 14

            if shape == 'diamond':
                # Ромб
                pts = [(x+5, y), (x+9, y+5), (x+5, y+10), (x+1, y+5)]
                pygame.draw.polygon(self.screen, color, pts)
            elif shape == 'pyramid':
                # Пирамида вверх
                pts = [(x+5, y), (x+9, y+10), (x+1, y+10)]
                pygame.draw.polygon(self.screen, color, pts)
            elif shape == 'inv_pyr':
                # Перевёрнутая пирамида
                pts = [(x+1, y), (x+9, y), (x+5, y+10)]
                pygame.draw.polygon(self.screen, color, pts)
            elif shape == 'square':
                pygame.draw.rect(self.screen, color, pygame.Rect(x+1, y+1, 8, 8))
            elif shape == 'rect':
                pygame.draw.rect(self.screen, color, pygame.Rect(x, y+2, 10, 6))
            else:  # circle
                pygame.draw.circle(self.screen, color, (x + 5, y + 5), 4)

            txt = self.font_tiny.render(label, True, (180, 180, 180))
            self.screen.blit(txt, (x + 12, y))

    def _draw_tournament_info(self, match_num: int, total_matches: int,
                              step: int, max_steps: int, fps: float) -> None:
        """Draw tournament and match info."""
        info_x = self.minimap_x
        info_y = self.minimap_y + self.minimap_size + 20

        info_rect = pygame.Rect(info_x, info_y, self.minimap_size, 140)
        pygame.draw.rect(self.screen, self.PANEL_COLOR, info_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.BORDER_COLOR, info_rect, 2, border_radius=10)

        title = self.font_medium.render("Tournament", True, self.TEXT_COLOR)
        self.screen.blit(title, (info_x + 10, info_y + 8))

        # Match number
        match_text = self.font_small.render(f"Match: {match_num} / {total_matches}", True, self.GOLD_COLOR)
        self.screen.blit(match_text, (info_x + 15, info_y + 38))

        # Step counter
        step_text = self.font_small.render(f"Step: {step} / {max_steps}", True, self.TEXT_COLOR)
        self.screen.blit(step_text, (info_x + 15, info_y + 60))

        # Progress bar
        progress = step / max_steps
        bar_width = self.minimap_size - 30
        bar_x = info_x + 15
        bar_y = info_y + 85

        pygame.draw.rect(self.screen, (60, 60, 60),
                        pygame.Rect(bar_x, bar_y, bar_width, 12), border_radius=3)
        pygame.draw.rect(self.screen, (100, 150, 200),
                        pygame.Rect(bar_x, bar_y, int(bar_width * progress), 12), border_radius=3)

        # FPS
        fps_text = self.font_small.render(f"FPS: {fps:.0f}", True, self.TEXT_COLOR)
        self.screen.blit(fps_text, (info_x + 15, info_y + 110))

        # Wrap indicator
        wrap_text = self.font_tiny.render("Toroidal Map", True, (100, 150, 100))
        self.screen.blit(wrap_text, (info_x + 130, info_y + 112))

    def _draw_tournament_standings(self, agents: List[BaseAgent],
                                   stats: Dict[int, TournamentStats],
                                   env: CarArenaEnv) -> None:
        """Draw tournament standings."""
        lb_x = self.minimap_x
        lb_y = self.minimap_y + self.minimap_size + 175
        lb_height = 40 + len(agents) * 45

        lb_rect = pygame.Rect(lb_x, lb_y, self.minimap_size, lb_height)
        pygame.draw.rect(self.screen, self.PANEL_COLOR, lb_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.BORDER_COLOR, lb_rect, 2, border_radius=10)

        title = self.font_medium.render("Standings", True, self.TEXT_COLOR)
        self.screen.blit(title, (lb_x + 10, lb_y + 8))

        # Sort by rating
        rankings = sorted(range(len(agents)),
                         key=lambda i: stats[i].rating, reverse=True)

        medal_colors = [self.GOLD_COLOR, self.SILVER_COLOR, self.BRONZE_COLOR]

        for rank, i in enumerate(rankings):
            agent = agents[i]
            stat = stats[i]
            car = env.cars[i]
            color = self.CAR_COLORS[i % len(self.CAR_COLORS)]

            y = lb_y + 38 + rank * 45

            # Rank medal
            if rank < 3:
                pygame.draw.circle(self.screen, medal_colors[rank], (lb_x + 18, y + 15), 10)
                rank_text = self.font_small.render(str(rank + 1), True, (30, 30, 30))
                self.screen.blit(rank_text, (lb_x + 13, y + 7))
            else:
                rank_text = self.font_small.render(f"{rank + 1}.", True, self.TEXT_COLOR)
                self.screen.blit(rank_text, (lb_x + 10, y + 7))

            # Color indicator
            pygame.draw.circle(self.screen, color, (lb_x + 45, y + 15), 6)

            # Name
            name_text = self.font_small.render(f"{agent.name}", True, self.TEXT_COLOR)
            self.screen.blit(name_text, (lb_x + 60, y))

            # Stats line 2: Wins and Rating
            wins_text = self.font_tiny.render(f"Wins: {stat.wins}", True, self.ENERGY_COLOR)
            self.screen.blit(wins_text, (lb_x + 60, y + 22))

            rating_text = self.font_tiny.render(f"Rating: {stat.rating:.0f}", True, self.SCORE_COLOR)
            self.screen.blit(rating_text, (lb_x + 130, y + 22))

            # Current match score
            score_text = self.font_small.render(f"{car.score:.0f}", True, self.SCORE_COLOR)
            self.screen.blit(score_text, (lb_x + self.minimap_size - 45, y + 7))

    def update(self, env: CarArenaEnv, agents: List[BaseAgent],
               observations: Dict[int, Dict], step: int,
               match_num: int = 1, total_matches: int = 1,
               stats: Dict[int, TournamentStats] = None) -> bool:
        """Update dashboard display. Returns False if window was closed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False

        self.screen.fill(self.BG_COLOR)

        # Title
        title = self.font_large.render(f"CAR ARENA TOURNAMENT - Match {match_num}/{total_matches}",
                                       True, self.TEXT_COLOR)
        self.screen.blit(title, (20, 15))

        # Car panels
        panel_margin = 15
        start_x = 20
        start_y = 60
        panels_per_row = 2
        car_positions = []

        for i, (car, agent) in enumerate(zip(env.cars, agents)):
            pos, orn = p.getBasePositionAndOrientation(car.body_id)
            vel, _ = p.getBaseVelocity(car.body_id)
            rot_matrix = p.getMatrixFromQuaternion(orn)
            forward = [rot_matrix[0], rot_matrix[3]]
            speed = math.sqrt(vel[0]**2 + vel[1]**2)

            car_positions.append((pos, forward, car.alive))

            obs = observations.get(i, {})
            grayscale = obs.get('grayscale', None)
            depth = obs.get('depth', None)

            row = i // panels_per_row
            col = i % panels_per_row
            x = start_x + col * (self.panel_width + panel_margin)
            y = start_y + row * (self.panel_height + panel_margin)

            self._draw_panel(
                x, y, i, agent.name, grayscale, depth,
                car.energy, env.MAX_ENERGY,
                car.score, speed, car.alive
            )

        # Mini-map
        self._draw_minimap(env, car_positions)

        # Tournament info
        fps = self.clock.get_fps()
        self._draw_tournament_info(match_num, total_matches, step, env.max_steps, fps)

        # Tournament standings
        if stats:
            self._draw_tournament_standings(agents, stats, env)

        pygame.display.flip()
        self.clock.tick(60)

        return True

    def show_match_result(self, agents: List[BaseAgent], env: CarArenaEnv,
                          winner_idx: Optional[int], match_num: int) -> bool:
        """Show match result screen for a few seconds."""
        for _ in range(120):  # ~2 seconds at 60fps
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return False
                    if event.key == pygame.K_SPACE:
                        return True  # Skip wait

            self.screen.fill(self.BG_COLOR)

            # Result box
            box_w, box_h = 500, 300
            box_x = (self.width - box_w) // 2
            box_y = (self.height - box_h) // 2

            pygame.draw.rect(self.screen, self.PANEL_COLOR,
                            pygame.Rect(box_x, box_y, box_w, box_h), border_radius=15)
            pygame.draw.rect(self.screen, self.GOLD_COLOR,
                            pygame.Rect(box_x, box_y, box_w, box_h), 3, border_radius=15)

            # Title
            title = self.font_large.render(f"Match {match_num} Complete!", True, self.GOLD_COLOR)
            title_rect = title.get_rect(center=(self.width // 2, box_y + 40))
            self.screen.blit(title, title_rect)

            # Winner
            if winner_idx is not None:
                winner_text = self.font_large.render(f"Winner: {agents[winner_idx].name}",
                                                     True, self.CAR_COLORS[winner_idx])
                winner_rect = winner_text.get_rect(center=(self.width // 2, box_y + 90))
                self.screen.blit(winner_text, winner_rect)

            # Results
            y = box_y + 130
            for i, agent in enumerate(agents):
                car = env.cars[i]
                color = self.CAR_COLORS[i % len(self.CAR_COLORS)]
                status = "WINNER" if i == winner_idx else ("ALIVE" if car.alive else "DEAD")

                result_text = self.font_medium.render(
                    f"{agent.name}: Score={car.score:.0f}, Energy={car.energy:.0f} [{status}]",
                    True, color
                )
                self.screen.blit(result_text, (box_x + 30, y))
                y += 35

            # Continue hint
            hint = self.font_small.render("Press SPACE to continue...", True, self.TEXT_COLOR)
            hint_rect = hint.get_rect(center=(self.width // 2, box_y + box_h - 30))
            self.screen.blit(hint, hint_rect)

            pygame.display.flip()
            self.clock.tick(60)

        return True

    def show_final_results(self, agents: List[BaseAgent],
                           stats: Dict[int, TournamentStats]) -> None:
        """Show final tournament results."""
        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_RETURN):
                        waiting = False

            self.screen.fill(self.BG_COLOR)

            # Title
            title = self.font_large.render("TOURNAMENT FINAL RESULTS", True, self.GOLD_COLOR)
            title_rect = title.get_rect(center=(self.width // 2, 50))
            self.screen.blit(title, title_rect)

            # Rankings
            rankings = sorted(range(len(agents)),
                             key=lambda i: stats[i].rating, reverse=True)

            medal_colors = [self.GOLD_COLOR, self.SILVER_COLOR, self.BRONZE_COLOR]

            y = 120
            for rank, i in enumerate(rankings):
                agent = agents[i]
                stat = stats[i]
                color = self.CAR_COLORS[i % len(self.CAR_COLORS)]

                # Medal/rank
                if rank < 3:
                    medal_size = 40 - rank * 8
                    pygame.draw.circle(self.screen, medal_colors[rank],
                                      (100, y + 30), medal_size)
                    rank_text = self.font_large.render(str(rank + 1), True, (30, 30, 30))
                    rank_rect = rank_text.get_rect(center=(100, y + 30))
                    self.screen.blit(rank_text, rank_rect)
                else:
                    rank_text = self.font_large.render(f"{rank + 1}.", True, self.TEXT_COLOR)
                    self.screen.blit(rank_text, (80, y + 15))

                # Agent name
                name_text = self.font_large.render(agent.name, True, color)
                self.screen.blit(name_text, (180, y + 10))

                # Stats
                stats_text = self.font_medium.render(
                    f"Wins: {stat.wins}  |  Rating: {stat.rating:.0f}  |  Total Score: {stat.total_score:.0f}",
                    True, self.TEXT_COLOR
                )
                self.screen.blit(stats_text, (180, y + 45))

                y += 90

            # Exit hint
            hint = self.font_medium.render("Press any key to exit...", True, self.TEXT_COLOR)
            hint_rect = hint.get_rect(center=(self.width // 2, self.height - 50))
            self.screen.blit(hint, hint_rect)

            pygame.display.flip()
            self.clock.tick(60)

    def close(self):
        """Close dashboard."""
        pygame.quit()


def update_ratings(stats: Dict[int, TournamentStats], winner_idx: Optional[int],
                   scores: Dict[int, float], num_agents: int) -> None:
    """Update ELO-like ratings after a match."""
    K = 32  # ELO K-factor

    for i in range(num_agents):
        stats[i].matches_played += 1
        stats[i].total_score += scores[i]

        if winner_idx is not None:
            if i == winner_idx:
                stats[i].wins += 1
                stats[i].rating += K * 0.75
            else:
                stats[i].rating -= K * 0.25
        else:
            # Draw - small boost for high scorers
            avg_score = sum(scores.values()) / num_agents
            if scores[i] > avg_score:
                stats[i].rating += K * 0.1


def run_with_dashboard(num_matches: int = 5, max_steps: int = 1500):
    """Run a tournament with the dashboard using student agents."""
    import os
    import importlib.util

    print("=" * 60)
    print("       CAR ARENA TOURNAMENT")
    print("=" * 60)

    # Load agents from students folder
    agents = []
    students_dir = os.path.join(os.path.dirname(__file__), "students")

    if os.path.exists(students_dir):
        for name in sorted(os.listdir(students_dir)):
            folder_path = os.path.join(students_dir, name)
            agent_file = os.path.join(folder_path, 'agent.py')
            if os.path.isdir(folder_path) and os.path.exists(agent_file) and name != '__pycache__':
                try:
                    spec = importlib.util.spec_from_file_location("agent_module", agent_file)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    if hasattr(module, 'load_agent'):
                        agent = module.load_agent()
                        agents.append(agent)
                        print(f"Loaded: {agent.name}")
                except Exception as e:
                    print(f"Error loading {name}: {e}")

    # Fill with random agents if needed
    while len(agents) < 2:
        agents.append(RandomAgent(name=f"Bot_{len(agents)+1}"))
        print(f"Added bot: {agents[-1].name}")

    print(f"\nAgents: {[a.name for a in agents]}")
    print(f"Matches: {num_matches}")
    print(f"Map: Toroidal (no boundaries)")

    # Initialize tournament stats
    stats = {i: TournamentStats() for i in range(len(agents))}

    # Create dashboard
    dashboard = Dashboard(num_cars=len(agents))

    # Run matches
    for match_num in range(1, num_matches + 1):
        print(f"\n--- Match {match_num}/{num_matches} ---")

        # Create environment for this match
        # render=True opens PyBullet 3D window alongside dashboard
        env = CarArenaEnv(num_cars=len(agents), render=True,
                         seed=42 + match_num * 100, max_steps=max_steps)
        observations = env.reset()

        # Reset agents
        for agent in agents:
            agent.reset()

        step = 0
        running = True

        while running and step < env.max_steps:
            # Get actions
            actions = {}
            for i, agent in enumerate(agents):
                if i in observations and env.cars[i].alive:
                    actions[i] = agent.act(observations[i])
                else:
                    actions[i] = np.zeros(3, dtype=np.float32)

            # Step environment
            observations, rewards, dones, info = env.step(actions)
            step += 1

            # Update 3D camera to follow the leader or first alive car
            if env.render_mode:
                # Find leader (highest score) or first alive car
                leader_idx = 0
                max_score = -1
                for i, car in enumerate(env.cars):
                    if car.alive and car.score > max_score:
                        max_score = car.score
                        leader_idx = i

                if env.cars[leader_idx].alive:
                    pos = env.cars[leader_idx].position
                    # Update PyBullet camera to look at leader
                    p.resetDebugVisualizerCamera(
                        cameraDistance=15,
                        cameraYaw=45 + step * 0.1,  # Slowly rotate
                        cameraPitch=-35,
                        cameraTargetPosition=[pos[0], pos[1], pos[2] + 1]
                    )

            # Update dashboard
            running = dashboard.update(env, agents, observations, step,
                                       match_num, num_matches, stats)

            if all(dones.values()):
                break

        if not running:
            break

        # Match results
        winner_idx = info.get('winner', None)
        scores = {i: env.cars[i].score for i in range(len(agents))}

        # Update ratings
        update_ratings(stats, winner_idx, scores, len(agents))

        print(f"Winner: {agents[winner_idx].name if winner_idx is not None else 'None'}")
        for i, agent in enumerate(agents):
            print(f"  {agent.name}: Score={env.cars[i].score:.0f}, Rating={stats[i].rating:.0f}")

        env.close()

        # Show match result (brief pause)
        if running and match_num < num_matches:
            import time
            time.sleep(1)

    # Show final results
    if running:
        dashboard.show_final_results(agents, stats)

    dashboard.close()

    # Print final standings
    print("\n" + "=" * 60)
    print("       FINAL TOURNAMENT STANDINGS")
    print("=" * 60)

    rankings = sorted(range(len(agents)),
                     key=lambda i: stats[i].rating, reverse=True)

    for rank, i in enumerate(rankings):
        medal = ["1st", "2nd", "3rd", "4th"][rank]
        print(f"{medal}: {agents[i].name} - Wins: {stats[i].wins}, Rating: {stats[i].rating:.0f}")

    print("\nDone!")


if __name__ == "__main__":
    run_with_dashboard(num_matches=5, max_steps=1500)
