import matplotlib
matplotlib.use("TkAgg")   # o "Qt5Agg" si usas PyQt5
import matplotlib.pyplot as plt
import numpy as np
import heapq


INF = float('inf')

class DStarLite:
    def __init__(self, grid, start, goal):
        """
        grid: lista de listas con 0 (libre) y 1 (obstáculo)
        start, goal: tuplas (x, y) -> (columna, fila)
        """
        self.grid = grid
        self.h = len(grid)
        self.w = len(grid[0])
        self.start = start
        self.goal = goal
        self.k_m = 0.0   # en este ejemplo básico no movemos el start

        # g y rhs: coste conocido y coste "one-step lookahead"
        self.g = {}
        self.rhs = {}

        # cola de prioridad U con ((k1, k2), (x, y))
        self.U = []

        # inicializar todos a infinito
        for y in range(self.h):
            for x in range(self.w):
                s = (x, y)
                self.g[s] = INF
                self.rhs[s] = INF

        # condición de frontera
        self.rhs[self.goal] = 0.0
        self._insert(self.goal, self._calculate_key(self.goal))

    # ==========================
    # utilidades de grid
    # ==========================
    def _heuristic(self, a, b):
        # Distancia manhattan: consistente en grid 4-conexo
        (x1, y1), (x2, y2) = a, b
        return abs(x1 - x2) + abs(y1 - y2)

    def _in_bounds(self, s):
        x, y = s
        return 0 <= x < self.w and 0 <= y < self.h

    def _is_free(self, s):
        x, y = s
        return self.grid[y][x] == 0

    def _neighbors(self, s):
        x, y = s
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            n = (x + dx, y + dy)
            if self._in_bounds(n) and self._is_free(n):
                yield n

    def _cost(self, a, b):
        # coste unitario si ambas celdas son libres
        if not self._is_free(a) or not self._is_free(b):
            return INF
        return 1.0

    # ==========================
    # núcleo D* Lite
    # ==========================
    def _calculate_key(self, s):
        g = self.g[s]
        rhs = self.rhs[s]
        min_g_rhs = min(g, rhs)
        return (min_g_rhs + self._heuristic(self.start, s) + self.k_m, min_g_rhs)

    def _insert(self, s, key):
        heapq.heappush(self.U, (key, s))

    def _update_vertex(self, s):
        if s != self.goal:
            # rhs(s) = min_{s'} (c(s,s') + g(s'))
            min_rhs = INF
            for sp in self._neighbors(s):
                c = self._cost(s, sp)
                val = c + self.g[sp]
                if val < min_rhs:
                    min_rhs = val
            self.rhs[s] = min_rhs

        # eliminación vaga de la cola: solo reinsertamos si g != rhs
        if self.g[s] != self.rhs[s]:
            self._insert(s, self._calculate_key(s))

    def _top_key(self):
        if not self.U:
            return (INF, INF)
        (k, s) = self.U[0]
        return k

    def _key_less(self, a, b):
        # comparación lexicográfica
        return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])

    def compute_shortest_path(self):
        while self._key_less(self._top_key(), self._calculate_key(self.start)) or \
              self.rhs[self.start] != self.g[self.start]:
            (k_old, u) = heapq.heappop(self.U)
            k_new = self._calculate_key(u)
            if self._key_less(k_old, k_new):
                # key desactualizada, reinsertar
                self._insert(u, k_new)
            elif self.g[u] > self.rhs[u]:
                # mejora de g(u)
                self.g[u] = self.rhs[u]
                # predecesores: vecinos que pueden llegar a u
                for s in self._neighbors(u):
                    if s != self.goal:
                        min_rhs = INF
                        for sp in self._neighbors(s):
                            c = self._cost(s, sp)
                            val = c + self.g[sp]
                            if val < min_rhs:
                                min_rhs = val
                        self.rhs[s] = min_rhs
                    self._update_vertex(s)
            else:
                # empeora g(u)
                g_old = self.g[u]
                self.g[u] = INF
                affected = set(self._neighbors(u))
                affected.add(u)
                for s in affected:
                    if self.rhs[s] == self._cost(s, u) + g_old:
                        if s != self.goal:
                            min_rhs = INF
                            for sp in self._neighbors(s):
                                c = self._cost(s, sp)
                                val = c + self.g[sp]
                                if val < min_rhs:
                                    min_rhs = val
                            self.rhs[s] = min_rhs
                    self._update_vertex(s)

    def get_path(self):
        """Reconstruye un camino desde start hasta goal siguiendo g-values."""
        if self.g[self.start] == INF:
            return None
        path = [self.start]
        s = self.start
        while s != self.goal:
            best = None
            best_val = INF
            for sp in self._neighbors(s):
                c = self._cost(s, sp)
                val = c + self.g[sp]
                if val < best_val:
                    best_val = val
                    best = sp
            if best is None or best_val == INF:
                return None
            s = best
            path.append(s)
        return path


def plot_grid_and_path(grid, path=None, agent=None, goal=None):
    grid_np = np.array(grid)

    plt.imshow(grid_np, cmap="gray_r", origin="upper")
    plt.xticks(range(len(grid[0])))
    plt.yticks(range(len(grid)))
    plt.grid(True, which="both", linewidth=0.5)

    # Camino
    if path:
        xs, ys = zip(*path)
        plt.plot(xs, ys, "-o", linewidth=2, markersize=5)

    # Agente actual
    if agent is not None:
        plt.scatter(agent[0], agent[1], s=120, marker="s",
                    edgecolors="black", facecolors="cyan", label="Agente")

    # Meta
    if goal is not None:
        plt.scatter(goal[0], goal[1], s=120, marker="s",
                    edgecolors="black", facecolors="red", label="Goal")

    plt.legend(loc="upper right")
    plt.title("D* Lite dinámico")

def simulate_dynamic(grid, start, goal):
    # Diccionario: paso -> lista de nuevas celdas bloqueadas
    # (x, y) en coordenadas de grid
    dynamic_obstacles = {
        #4: [(0, 2)],   # en el paso 4 bloquea la celda (2,2)
        3: [(4, 3)],   # en el paso 8 bloquea (3,2)
    }

    current = start
    step = 0

    plt.ion()  # modo interactivo

    while True:
        # Recalcular planificador desde la posición actual
        planner = DStarLite(grid, current, goal)
        planner.compute_shortest_path()
        path = planner.get_path()

        if path is None:
            print("No hay camino disponible desde", current)
            break

        # Dibujar
        plt.clf()
        plot_grid_and_path(grid, path, agent=current, goal=goal)
        plt.pause(0.5)

        # Si ya estamos en la meta, salir
        if current == goal:
            print("Llegó a la meta")
            break

        # Mover una celda a lo largo del camino
        if len(path) > 1:
            current = path[1]  # siguiente celda
        else:
            # camino tiene solo current, algo raro
            print("Camino degenerado")
            break

        # Introducir obstáculos dinámicos en este paso (si hay)
        if step in dynamic_obstacles:
            for (ox, oy) in dynamic_obstacles[step]:
                print(f"Nuevo obstáculo en {ox, oy} en step {step}")
                grid[oy][ox] = 1  # bloquear celda

        step += 1

    plt.ioff()
    plt.show()

if __name__ == "__main__":
    grid = [
        [0,0,0,0,1],
        [0,1,1,0,0],
        [0,0,0,1,0],
        [0,1,0,0,0],
        [0,0,0,0,0],
    ]
    start = (0, 0)
    goal  = (4, 4)

    simulate_dynamic(grid, start, goal)

