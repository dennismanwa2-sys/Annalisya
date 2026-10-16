"""A map built by touch (and sight): every bump marks a wall, every place
rolled through marks open floor, and every laser reading marks the floor it
looked across as open and the spot it hit as a wall. Then paths can be planned
around the walls it found.

The map is a grid of small squares in the ball's own frame: (0, 0) is where it
started, facing +x (the same frame as brain/odometry.py).
"""

import heapq

import numpy as np

UNKNOWN, FREE, WALL = 0, 1, 2


class BumpMap:
    def __init__(self, size_m=9.0, cell_m=0.05):
        self.cell = cell_m
        self.n = int(round(size_m / cell_m))
        self.origin = self.n // 2  # the start is in the middle of the grid
        self.free_count = np.zeros((self.n, self.n), np.int32)
        self.wall_count = np.zeros((self.n, self.n), np.int32)
        self.seen_free = np.zeros((self.n, self.n), np.int32)   # laser looked across
        self.seen_hit = np.zeros((self.n, self.n), np.int32)    # laser hit something here

    def index(self, x, y):
        i = int(np.floor(x / self.cell)) + self.origin
        j = int(np.floor(y / self.cell)) + self.origin
        return min(max(i, 0), self.n - 1), min(max(j, 0), self.n - 1)

    def center(self, i, j):
        return (i - self.origin + 0.5) * self.cell, (j - self.origin + 0.5) * self.cell

    def rolled_through(self, x, y):
        self.free_count[self.index(x, y)] += 1

    def bumped(self, x, y):
        self.wall_count[self.index(x, y)] += 1

    def laser_ray(self, x, y, heading, distance, max_range):
        """One laser reading from (x, y) looking along `heading`: the floor it
        looked across is open; if it hit something before max_range, that
        spot is a wall."""
        hit = distance < max_range - 1e-6
        reach = distance - (self.cell * 0.5 if hit else 0.0)
        steps = max(int(reach / (self.cell * 0.5)), 1)
        seen = set()
        for k in range(steps):
            d = reach * k / steps
            cell = self.index(x + d * np.cos(heading), y + d * np.sin(heading))
            if cell not in seen:
                seen.add(cell)
                self.seen_free[cell] += 1
        if hit:
            self.seen_hit[self.index(x + distance * np.cos(heading),
                                     y + distance * np.sin(heading))] += 1

    def state(self):
        """UNKNOWN / FREE / WALL for every square. A square is a wall once it was
        bumped and not rolled through much more often than that."""
        state = np.full((self.n, self.n), UNKNOWN, np.int8)
        state[(self.free_count > 0) | (self.seen_free >= 2)] = FREE
        state[(self.wall_count > 0) & (self.wall_count * 20 >= self.free_count)] = WALL
        # Laser: hit at least twice, and hit more often than it was looked across
        # (a few bad readings land anywhere; a real wall gets hit again and again)
        state[(self.seen_hit >= 2) & (self.seen_hit * 2 >= self.seen_free)
              & (self.free_count == 0)] = WALL
        return state

    def plan(self, start, goal, clearance_m=0.15):
        """Shortest path from start to goal (x, y in meters) that keeps
        `clearance_m` away from known walls (A* search). Unknown squares are
        allowed but cost a bit more than known floor. Returns a list of (x, y)
        waypoints, or None if the walls block every way."""
        state = self.state()
        blocked = np.zeros_like(state, bool)
        r = int(np.ceil(clearance_m / self.cell))
        for i, j in zip(*np.nonzero(state == WALL)):
            blocked[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = True
        cost = np.where(state == FREE, 1.0, 1.5)
        s, g = self.index(*start), self.index(*goal)
        blocked[s] = blocked[g] = False
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.41), (1, -1, 1.41), (-1, 1, 1.41), (-1, -1, 1.41)]
        best = {s: 0.0}
        came_from = {}
        frontier = [(0.0, s)]
        while frontier:
            _, cur = heapq.heappop(frontier)
            if cur == g:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                return [self.center(i, j) for i, j in reversed(path)]
            for di, dj, step in moves:
                nxt = (cur[0] + di, cur[1] + dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or blocked[nxt]:
                    continue
                new_cost = best[cur] + step * cost[nxt]
                if new_cost < best.get(nxt, np.inf):
                    best[nxt] = new_cost
                    came_from[nxt] = cur
                    heapq.heappush(frontier, (new_cost + np.hypot(g[0] - nxt[0], g[1] - nxt[1]),
                                              nxt))
        return None
