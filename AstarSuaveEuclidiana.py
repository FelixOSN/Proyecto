import json # para leer GeoJSON
import numpy as np # para manejar arrays 2D
from shapely.geometry import shape, box, mapping, LineString # convierte geometrías GeoJSON a shapely, crea celdas en coordenadas lon/lat, convierte Geo Shapely a dict (Para folium)
from shapely.ops import unary_union # para unir polígonos en uno solo (obstáculos)
import folium # Para dibujar en mapas (OpenStreetMap)
import heapq # para la cola de prioridad en A*
import math
from folium.plugins import Draw


INF = float('inf') # representación de infinito para costos

# ============================================================
# A* SOBRE GRID
# ============================================================

class AStar:
    def __init__(self, grid):
        """
        grid: lista de listas con 0 (libre) y 1 (obstáculo)
        """
        self.grid = grid
        self.h = len(grid)
        self.w = len(grid[0])

    def _heuristic(self, a, b):
        # Distancia Manhattan
        #(x1, y1), (x2, y2) = a, b
        #return abs(x1 - x2) + abs(y1 - y2)
        # Dinsrancia Euclidiana
        (x1, y1), (x2, y2) = a, b
        return ((x1 - x2)**2 + (y1 - y2)**2) ** 0.5

    def _in_bounds(self, s):
        x, y = s
        return 0 <= x < self.w and 0 <= y < self.h

    def _is_free(self, s):
        x, y = s
        return self.grid[y][x] == 0

    def _neighbors(self, s):
        x, y = s
        # 8-conexo: 4 ortogonales + 4 diagonales
        for dx, dy in [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]:
            n = (x + dx, y + dy)
            if self._in_bounds(n) and self._is_free(n):
                yield n


    def _cost(self, a, b):
        if not self._is_free(a) or not self._is_free(b):
            return INF
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        # diagonal → √2, ortogonal → 1
        if dx == 1 and dy == 1:
            return 2**0.5
        return 1.0


    def search(self, start, goal):
        """
        A* clásico.
        start, goal: tuplas (x, y)
        Devuelve lista de celdas [(x,y), ...] o None si no hay ruta.
        """
        open_set = []
        # (f_score, g_score, nodo)
        heapq.heappush(open_set, (self._heuristic(start, goal), 0.0, start))

        came_from = {}
        g_score = {start: 0.0}

        while open_set:
            f, g, current = heapq.heappop(open_set)

            if current == goal:
                # reconstruir camino
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            # si este g no es el mejor conocido, se ignora
            if g > g_score.get(current, INF):
                continue

            for nb in self._neighbors(current):
                tentative_g = g + self._cost(current, nb)
                if tentative_g < g_score.get(nb, INF):
                    g_score[nb] = tentative_g
                    came_from[nb] = current
                    f_nb = tentative_g + self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f_nb, tentative_g, nb))

        return None

# ============================================================
# MAPA
# ============================================================

def show_grid_on_map(
    grid,
    bbox,
    obstacles,
    start_latlon,
    goal_latlon,
    cell_path=None,
    ij_to_latlon=None,
):
    """
    grid : np.array (ny, nx)
    bbox : (lat_min, lon_min, lat_max, lon_max)
    obstacles : Polygon/MultiPolygon (opcional)
    start_latlon, goal_latlon : (lat, lon)
    cell_path : lista de celdas [(ix, iy), ...] (opcional)
    ij_to_latlon : función (ix, iy) -> (lat, lon) (opcional)
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    ny, nx = grid.shape

    # centro del mapa
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2

    m = folium.Map(location=[center_lat, center_lon], zoom_start=15)

    # --- OBSTÁCULOS ORIGINALES (GeoJSON) ---
    if obstacles is not None:
        folium.GeoJson(
            mapping(obstacles),
            style_function=lambda x: {
                "fillColor": "red",
                "color": "darkred",
                "fillOpacity": 0.2,
                "weight": 2,
            },
            name="Obstáculos (GeoJSON)",
        ).add_to(m)

    # Función auxiliar para bounds de cada celda
    def cell_bounds(ix, iy):
        lon0 = lon_min + (ix / nx) * (lon_max - lon_min)
        lon1 = lon_min + ((ix + 1) / nx) * (lon_max - lon_min)
        lat0 = lat_min + (iy / ny) * (lat_max - lat_min)
        lat1 = lat_min + ((iy + 1) / ny) * (lat_max - lat_min)
        return [[lat0, lon0], [lat1, lon1]]

    # --- DIBUJAR EL GRID COMPLETO ---
    # Creamos grupos para poder activar/desactivar capas en el mapa
    layer_grid_free = folium.FeatureGroup(name="Grid: Espacio Libre", show=False) # Por defecto oculto para no saturar
    layer_grid_blocked = folium.FeatureGroup(name="Grid: Bloqueado", show=False)

    print(f"🎨 Dibujando grid de {nx}x{ny} ({nx*ny} celdas)...")

    for iy in range(ny):
        for ix in range(nx):
            bounds = cell_bounds(ix, iy)
            
            if grid[iy, ix] == 1:
                # Celda BLOQUEADA (Azul)
                folium.Rectangle(
                    bounds=bounds,
                    color="blue",
                    fill=True,
                    fill_opacity=0.5,
                    weight=1,
                    popup=f"Bloqueado ({ix}, {iy})"
                ).add_to(layer_grid_blocked)
            else:
                # Celda LIBRE (Solo borde gris, sin relleno)
                # Solo dibujamos si el grid no es masivo para evitar crash
                if nx * ny < 100000: 
                    folium.Rectangle(
                        bounds=bounds,
                        color="#444444",      # Gris oscuro
                        weight=0.5,           # Línea delgada
                        fill=False,           # Transparente
                        opacity=0.3           # Semitransparente
                    ).add_to(layer_grid_free)
    
    # Añadir las capas al mapa
    layer_grid_free.add_to(m)
    layer_grid_blocked.add_to(m)

    # --- START y GOAL ---
    folium.Marker(
        start_latlon,
        popup="Start",
        icon=folium.Icon(color="green", icon="play")
    ).add_to(m)

    folium.Marker(
        goal_latlon,
        popup="Goal",
        icon=folium.Icon(color="red", icon="flag")
    ).add_to(m)

    # --- RUTA A* ---
    if cell_path is not None and ij_to_latlon is not None:
        # Ruta original en (lat, lon)
        path_latlon = [ij_to_latlon(ix, iy) for (ix, iy) in cell_path]

        # Simplificar
        line = LineString([(lon, lat) for (lat, lon) in path_latlon])
        line_simpl = line.simplify(0.00005, preserve_topology=True) # Ajustado valor para coord geo
        path_simpl_latlon = [(lat, lon) for (lon, lat) in line_simpl.coords]

        # Suavizar
        smooth_path_latlon = chaikin_smoothing(path_simpl_latlon, n_iter=3)

        # Cálculos
        dist_original = calcular_distancia_ruta(path_latlon)
        dist_suave = calcular_distancia_ruta(smooth_path_latlon)

        print(f"📏 Distancia Original: {dist_original:.2f} km")
        print(f"📐 Distancia Suavizada: {dist_suave:.2f} km")
        if dist_suave > 100.0:
            print("⚠️ Excede los límites de vuelo del UAV (Límite permitido 100km).")

        # Dibujar Rutas
        folium.PolyLine(
            locations=path_latlon,
            weight=3,
            opacity=0.6,
            color="green",
            dash_array='5',
            popup="Ruta Cruda (Celdas)",
        ).add_to(m)

        folium.PolyLine(
            locations=smooth_path_latlon,
            weight=5,
            opacity=0.9,
            color="orange",
            popup=f"Ruta Óptima ({dist_suave:.2f} km)",
        ).add_to(m)

        # Herramientas de dibujo
        draw = Draw(
            export=True,
            filename='ruta_exportada.geojson',
            draw_options={
                'polyline': True,
                'rectangle': True,
                'polygon': True,
                'circle': False,
                'marker': True
            }
        )
        draw.add_to(m)

    # Control de Capas (Esencial para prender/apagar el grid)
    folium.LayerControl().add_to(m)

    m.save("hipertext/coordenadas_de_ruta_suave.html")
    print("Mapa guardado en hipertext/coordenadas_de_ruta_suave.html")
    return m


# ============================================================
# 1) LEER GEOJSON: PUNTOS + POLÍGONOS
# ============================================================

def load_scenario_geojson(path_geojson):
    """
    Lee un GeoJSON y separa:
      - obstacles: unión de todos los Polygon/MultiPolygon (shapely)
      - start_latlon: (lat, lon) del primer Point
      - goal_latlon : (lat, lon) del segundo Point
      - all_points  : lista de todos los puntos shapely (por si los necesitas)
    """
    with open(path_geojson, "r", encoding="utf-8") as f:
        data = json.load(f)

    polygons = []
    points = []

    for feat in data["features"]:
        geom = shape(feat["geometry"])
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            polygons.append(geom)
        elif geom.geom_type == "Point":
            points.append(geom)

    obstacles = unary_union(polygons) if polygons else None

    if len(points) < 2:
        raise ValueError("Se requieren al menos dos puntos Point en el GeoJSON (start y goal).")

    # shapely: geom.x = lon, geom.y = lat
    start_latlon = (points[0].y, points[0].x)
    goal_latlon  = (points[1].y, points[1].x)

    return obstacles, start_latlon, goal_latlon, points


# ============================================================
# 2) DE GEOJSON A GRID 2D
# ============================================================

def build_grid_from_obstacles(
    obstacles,
    start_latlon,
    goal_latlon,
    nx=60,
    ny=60,
    margin_deg=0.001,
):
    """
    Crea un grid 2D (ny x nx) sobre el área de interés.
    - obstacles: Polygon/MultiPolygon (en lon/lat) o None
    - start_latlon, goal_latlon: (lat, lon)
    - nx, ny: número de celdas en X (columnas) y Y (filas)
    - margin_deg: margen extra alrededor del bounding box

    Devuelve:
      - grid       : np.array (ny, nx) con 0 (libre) / 1 (obstáculo)
      - start_ij   : (ix, iy) celda de inicio
      - goal_ij    : (ix, iy) celda de final
      - ij_to_latlon: función (ix, iy) -> (lat, lon) centro de la celda
      - meta_bbox  : (lat_min, lon_min, lat_max, lon_max) por si lo necesitas
    """

    # 1) Determinar bounding box mínimo que cubra start, goal y obstáculos
    lats = [start_latlon[0], goal_latlon[0]]
    lons = [start_latlon[1], goal_latlon[1]]

    if obstacles is not None:
        # bounds = (minx, miny, maxx, maxy) = (lon_min, lat_min, lon_max, lat_max)
        minx, miny, maxx, maxy = obstacles.bounds
        lons.extend([minx, maxx])
        lats.extend([miny, maxy])

    lat_min, lat_max = min(lats) - margin_deg, max(lats) + margin_deg
    lon_min, lon_max = min(lons) - margin_deg, max(lons) + margin_deg


    #grid = np.zeros((ny, nx), dtype=int)
    # 2) CALCULAR NY PARA QUE SEAN CUADRADOS
    # Calculamos la proporción del área (Ancho / Alto)
    ancho_grados = lon_max - lon_min
    alto_grados = lat_max - lat_min
    
    # Ajustamos por la latitud (la Tierra se "encoge" hacia los polos)
    # Cos de latitud promedio para corregir la distorsión del mapa
    import math
    lat_avg = math.radians((lat_min + lat_max) / 2)
    aspect_ratio = (ancho_grados * math.cos(lat_avg)) / alto_grados
    
    # Calculamos ny basándonos en el ratio
    ny = int(nx / aspect_ratio)
    
    print(f"📐 Ajuste de Grid: {nx}x{ny} para celdas cuadradas.")
    
    # 3) Crear grid con las nuevas dimensiones
    grid = np.zeros((ny, nx), dtype=int)

    # función auxiliar: devolver polígono de la celda (ix, iy) en lon/lat
    def cell_polygon(ix, iy):
        # ix: columna [0..nx-1], iy: fila [0..ny-1]
        lon0 = lon_min + (ix / nx) * (lon_max - lon_min)
        lon1 = lon_min + ((ix + 1) / nx) * (lon_max - lon_min)
        lat0 = lat_min + (iy / ny) * (lat_max - lat_min)
        lat1 = lat_min + ((iy + 1) / ny) * (lat_max - lat_min)
        # shapely usa (x, y) = (lon, lat)
        return box(lon0, lat0, lon1, lat1)

    # 3) Marcar obstáculos en el grid
    if obstacles is not None:
        for iy in range(ny):
            for ix in range(nx):
                cell = cell_polygon(ix, iy)
                if cell.intersects(obstacles):
                    grid[iy, ix] = 1  # celda bloqueada

    # 4) Funciones de conversión entre lat/lon y (ix, iy)

    def latlon_to_ij(lat, lon):
        # Normalizar a [0, nx] y [0, ny]
        ix = int((lon - lon_min) / (lon_max - lon_min) * nx)
        iy = int((lat - lat_min) / (lat_max - lat_min) * ny)
        # Limitar por seguridad
        ix = max(0, min(nx - 1, ix))
        iy = max(0, min(ny - 1, iy))
        return (ix, iy)

    def ij_to_latlon(ix, iy):
        # Centro aproximado de la celda
        lon = lon_min + (ix + 0.5) / nx * (lon_max - lon_min)
        lat = lat_min + (iy + 0.5) / ny * (lat_max - lat_min)
        return (lat, lon)

    start_ij = latlon_to_ij(*start_latlon)
    goal_ij  = latlon_to_ij(*goal_latlon)

    meta_bbox = (lat_min, lon_min, lat_max, lon_max)

    return grid, start_ij, goal_ij, ij_to_latlon, meta_bbox


def chaikin_smoothing(path_latlon, n_iter):
    """
    Suaviza una polilínea aplicando el algoritmo de Chaikin.
    path_latlon: lista [(lat, lon), ...]
    n_iter: número de iteraciones (2–4 suele ser suficiente)
    """
    pts = list(path_latlon)
    if len(pts) < 3:
        return pts  # nada que suavizar

    for _ in range(n_iter):
        new_pts = [pts[0]]  # mantiene el primer punto
        for i in range(len(pts) - 1):
            lat0, lon0 = pts[i]
            lat1, lon1 = pts[i + 1]

            # Puntos intermedios Q y R (75% / 25%)
            Q = (0.85 * lat0 + 0.15 * lat1, 0.85 * lon0 + 0.15 * lon1)
            R = (0.15 * lat0 + 0.85 * lat1, 0.15 * lon0 + 0.85 * lon1)

            new_pts.extend([Q, R])

        new_pts.append(pts[-1])  # mantiene el último punto
        pts = new_pts

    return pts


# ============================================================
# 3) EJEMPLO DE USO BÁSICO CON A*
# ============================================================

def plan_route_cells(path_geojson, nx=250, ny=250):
    # 1) Leer escenario
    obstacles, start_latlon, goal_latlon, points = load_scenario_geojson(path_geojson)
    print("Start (lat, lon):", start_latlon)
    print("Goal  (lat, lon):", goal_latlon)

    # 2) Construir grid 2D
    grid, start_ij, goal_ij, ij_to_latlon, bbox = build_grid_from_obstacles(
        obstacles,
        start_latlon,
        goal_latlon,
        nx=nx,
        ny=ny,
        margin_deg= 0.0005,
    )

    print("Grid shape (ny, nx):", grid.shape)
    print("Start (ix, iy):", start_ij)
    print("Goal  (ix, iy):", goal_ij)
    print("Celdas bloqueadas:", int(grid.sum()))

    # 3) Ejecutar A* sobre el grid
    grid_list = grid.tolist()
    planner = AStar(grid_list)
    cell_path = planner.search(start_ij, goal_ij)

    if cell_path is None:
        print("No hay ruta en el grid.")
        # aún así dibujamos grid, start y goal
        m = show_grid_on_map(grid, bbox, obstacles, start_latlon, goal_latlon)
        return None, (start_ij, goal_ij), ij_to_latlon, bbox, m

    print("Ruta en celdas (ix, iy):")
    print(cell_path)

    # 4) Dibujar mapa con ruta
    m = show_grid_on_map(
        grid,
        bbox,
        obstacles,
        start_latlon,
        goal_latlon,
        cell_path=cell_path,
        ij_to_latlon=ij_to_latlon,
    )

    return cell_path, (start_ij, goal_ij), ij_to_latlon, bbox, m


def haversine_distance(coord1, coord2):
    """Calcula la distancia en metros entre dos puntos (lat, lon)."""
    R = 6371000  # Radio de la Tierra en metros
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

def calcular_distancia_ruta(path_latlon):
    """Suma las distancias de todos los segmentos de una lista de coordenadas."""
    if not path_latlon or len(path_latlon) < 2: return 0.0
    metros = sum(haversine_distance(path_latlon[i], path_latlon[i+1]) 
               for i in range(len(path_latlon) - 1))
    return metros/1000

if __name__ == "__main__":
    geojson_file = "./obstaculos_finales_A_estrella.geojson"
    cell_path, (start_ij, goal_ij), ij_to_latlon, bbox, m = plan_route_cells(geojson_file)


