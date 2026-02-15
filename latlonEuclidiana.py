import json # para leer GeoJSON
import numpy as np # para manejar arrays 2D
from shapely.geometry import shape, box, mapping, LineString # convierte geometrías GeoJSON a shapely, crea celdas en coordenadas lon/lat, convierte Geo Shapely a dict (Para folium)
from shapely.ops import unary_union # para unir polígonos en uno solo (obstáculos)
import folium # Para dibujar en mapas (OpenStreetMap)
import heapq # para la cola de prioridad en A*
import math
from folium.plugins import Draw
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import math
from datetime import datetime
from zoneinfo import ZoneInfo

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

    # Obstáculos originales (polígonos)
    if obstacles is not None:
        folium.GeoJson(
            mapping(obstacles),
            style_function=lambda x: {
                "fillColor": "red",
                "color": "red",
                "fillOpacity": 0.2,
                "weight": 1,
            },
            name="Obstáculos originales",
        ).add_to(m)

    # Función auxiliar para bounds de cada celda
    def cell_bounds(ix, iy):
        lon0 = lon_min + (ix / nx) * (lon_max - lon_min)
        lon1 = lon_min + ((ix + 1) / nx) * (lon_max - lon_min)
        lat0 = lat_min + (iy / ny) * (lat_max - lat_min)
        lat1 = lat_min + ((iy + 1) / ny) * (lat_max - lat_min)
        return [[lat0, lon0], [lat1, lon1]]

    # Celdas bloqueadas
    #for iy in range(ny):
        for ix in range(nx):
            if grid[iy, ix] == 1:
                bounds = cell_bounds(ix, iy)
                folium.Rectangle(
                    bounds=bounds,
                    color="blue",
                    fill=True,
                    fill_opacity=0.4,
                    weight=0.5,
                ).add_to(m)

    # Start y Goal
    folium.Marker(
        start_latlon,
        popup="Start",
        icon=folium.Icon(color="green")
    ).add_to(m)

    folium.Marker(
        goal_latlon,
        popup="Goal",
        icon=folium.Icon(color="red")
    ).add_to(m)

    # Ruta A* (si viene)
        # Ruta A* (si viene)
    if cell_path is not None and ij_to_latlon is not None:
        # Ruta original en (lat, lon)
        path_latlon = [ij_to_latlon(ix, iy) for (ix, iy) in cell_path]

        # OPCIONAL: simplificar un poco para quitar escalones muy pequeños
        line = LineString([(lon, lat) for (lat, lon) in path_latlon])
        line_simpl = line.simplify(0.03, preserve_topology=True)
        path_simpl_latlon = [(lat, lon) for (lon, lat) in line_simpl.coords]

        # Suavizar con Chaikin (2–4 iteraciones)
        smooth_path_latlon = chaikin_smoothing(path_simpl_latlon, n_iter=3)

        # --- CÁLCULO DE DISTANCIAS ---
        dist_original = calcular_distancia_ruta(path_latlon)
        dist_suave = calcular_distancia_ruta(smooth_path_latlon)

        print(f"📏 Distancia Original: {dist_original:.2f} m")
        print(f"📐 Distancia Suavizada: {dist_suave:.2f} m")
        if dist_suave > 99.0:
            print("⚠️ excede los limites de vuelo del UAV (Limite permitido 100km one way).")

        # Ruta original (para comparar, más delgada)
        folium.PolyLine(
            locations=path_latlon,
            weight=5,
            opacity=0.9,
            color="green",
            popup="Ruta A*",
        ).add_to(m)


        # Ruta suavizada (principal)
        folium.PolyLine(
            locations=smooth_path_latlon,
            weight=5,
            opacity=0.9,
            color="orange",
            popup="Ruta A* (suavizada)",
        ).add_to(m)

        draw = Draw(
        export=True,                # Habilita el botón azul para DESCARGAR lo que dibujes
        filename='CDMXprueba.geojson',
         draw_options={
                'polyline': True,
                'rectangle': True,
                'polygon': True,
                'circle': False,                # Los círculos no siempre se exportan bien a GeoJSON
                'marker': True # Nombre por defecto al descargar
         }
        )
        draw.add_to(m)




    folium.LayerControl().add_to(m)

    m.save("hipertext/coordenadas_de_ruta_suave.html")
    print("Mapa guardado en coordenadas_de_ruta_suave.html")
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

def plan_route_cells(path_geojson, nx=600, ny=600):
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
    
    # 3) Ejecutar A* sobre el grid
    grid_list = grid.tolist()
    planner = AStar(grid_list)
    cell_path = planner.search(start_ij, goal_ij)

    if cell_path is None:
        print("No hay ruta en el grid.")
        return None, None, None # Retornamos vacío si falla

    print(f"Ruta encontrada: {len(cell_path)} celdas.")

    # --- NUEVA LÓGICA DE CONVERSIÓN Y SUAVIZADO ---
    
    # A) Convertir índices de celda a Lat/Lon crudos
    raw_path_latlon = [ij_to_latlon(ix, iy) for (ix, iy) in cell_path]

    # B) Simplificación con Shapely (opcional, igual que en tu mapa)
    # Nota: Shapely usa (Lon, Lat), pero tu lista tiene (Lat, Lon)
    line = LineString([(lon, lat) for (lat, lon) in raw_path_latlon])
    line_simpl = line.simplify(0.03, preserve_topology=True)
    
    # Volvemos a (Lat, Lon)
    path_simpl_latlon = [(lat, lon) for (lon, lat) in line_simpl.coords]

    # C) Suavizado Chaikin
    final_route_latlon = chaikin_smoothing(path_simpl_latlon, n_iter=3)
    
    # -----------------------------------------------

    # 4) Dibujar mapa (Pasamos la ruta ya calculada para que coincida)
    # Nota: He quitado el cálculo interno en show_grid_on_map en mi mente, 
    # pero tu función show_grid_on_map actual recalculaba esto. 
    # Para no romper tu código visual, le pasamos cell_path igual que antes.
    m = show_grid_on_map(
        grid,
        bbox,
        obstacles,
        start_latlon,
        goal_latlon,
        cell_path=cell_path,
        ij_to_latlon=ij_to_latlon,
    )

    # Retornamos la ruta final en lat/lon además de lo demás
    return final_route_latlon, cell_path, (start_ij, goal_ij), m


def haversine_distance(coord1, coord2):
    """Calcula la distancia en metros entre dos puntos (lat, lon)."""
    R = 6371000  # Radio de la Tierra en metros
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

def _closest_time_index(times_iso, target_dt):
    # times_iso: lista ISO 'YYYY-MM-DDTHH:MM'
    # target_dt: datetime tz-aware
    best_i, best_dt = 0, None
    for i, t in enumerate(times_iso):
        dt = datetime.fromisoformat(t)
        # dt viene en tz local porque pedimos timezone=...
        if dt.tzinfo is None:
            # por si acaso, asignar tz del target
            dt = dt.replace(tzinfo=target_dt.tzinfo)
        diff = abs((dt - target_dt).total_seconds())
        if best_dt is None or diff < best_dt:
            best_dt = diff
            best_i = i
    return best_i

def sample_route_by_distance(route_latlon, sample_every_km=5.0):
    """
    Devuelve una lista de puntos muestreados a lo largo de la ruta:
    [(lat, lon, dist_km_acum), ...]
    """
    if not route_latlon or len(route_latlon) < 2:
        return [(route_latlon[0][0], route_latlon[0][1], 0.0)] if route_latlon else []

    sampled = []
    dist_acum_m = 0.0
    next_sample_m = 0.0

    sampled.append((route_latlon[0][0], route_latlon[0][1], 0.0))

    for i in range(len(route_latlon) - 1):
        p0 = route_latlon[i]
        p1 = route_latlon[i + 1]
        seg_m = haversine_distance(p0, p1)

        # caminamos sobre el segmento, colocando samples cada sample_every_km
        while dist_acum_m + seg_m >= next_sample_m + sample_every_km * 1000:
            next_sample_m += sample_every_km * 1000
            f = (next_sample_m - dist_acum_m) / seg_m  # 0..1 dentro del segmento

            lat = p0[0] + f * (p1[0] - p0[0])
            lon = p0[1] + f * (p1[1] - p0[1])
            sampled.append((lat, lon, next_sample_m / 1000.0))

        dist_acum_m += seg_m

    # asegurar el último punto (goal)
    total_km = dist_acum_m / 1000.0
    latg, long = route_latlon[-1]
    if sampled[-1][0] != latg or sampled[-1][1] != long:
        sampled.append((latg, long, total_km))

    return sampled

def get_route_weather_profile(
    route_latlon,
    start_time=None,            # datetime tz-aware; si None usa "ahora" en tz
    speed_kmh=100.0,            # Eiger datasheet: 100 km en 1 hora -> 100 km/h
    sample_every_km=5.0,        # cada cuantos km muestrear la ruta
    tz="America/Mexico_City",
    use_minutely_15=True,
):
    """
    Devuelve una lista:
    [{
      'lat','lon','dist_km','eta_iso','resolution',
      'temp','humidity','wind_speed','wind_dir','precip'
    }, ...]
    """
    if not route_latlon:
        return []

    tzinfo = ZoneInfo(tz)
    if start_time is None:
        start_time = datetime.now(tzinfo)
    elif start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=tzinfo)

    # 1) Muestrear ruta (para no pedir miles de puntos)
    samples = sample_route_by_distance(route_latlon, sample_every_km=sample_every_km)

    # 2) ETA por muestra
    #    time_hours = dist_km / speed_kmh
    etas = []
    for (lat, lon, dist_km) in samples:
        dt = start_time + timedelta(hours=(dist_km / speed_kmh))
        etas.append(dt)

    # 3) Batch request a Open-Meteo (varias coords en una llamada)
    lats = ",".join(f"{lat:.6f}" for lat, _, _ in samples)
    lons = ",".join(f"{lon:.6f}" for _, lon, _ in samples)

    vars_ = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
    series_param = "minutely_15" if use_minutely_15 else "hourly"
    series_key = "minutely_15" if use_minutely_15 else "hourly"

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        f"&{series_param}={vars_}"
        f"&timezone={tz}"
        "&forecast_days=2"
    )

    r = requests.get(url, timeout=20)
    r.raise_for_status()
    j = r.json()

    # Si pides múltiples coords, la respuesta es lista de “locations”
    # En Open-Meteo, cuando hay múltiples coords, la raíz puede ser una lista
    # o un objeto con listas. Aquí cubrimos ambos casos.
    locations = j if isinstance(j, list) else j.get("locations", None)
    if locations is None:
        # fallback: algunos formatos devuelven arrays por variable + location_id
        raise RuntimeError("Formato de respuesta no esperado para múltiples coordenadas.")

    out = []
    for i_loc, loc in enumerate(locations):
        series = loc[series_key]
        idx = _closest_time_index(series["time"], etas[i_loc])

        out.append({
            "lat": samples[i_loc][0],
            "lon": samples[i_loc][1],
            "dist_km": samples[i_loc][2],
            "eta_iso": etas[i_loc].isoformat(timespec="minutes"),
            "forecast_time": series["time"][idx],
            "resolution": series_key,
            "temp": series["temperature_2m"][idx],
            "humidity": series["relative_humidity_2m"][idx],
            "wind_speed": series["wind_speed_10m"][idx],
            "wind_dir": series["wind_direction_10m"][idx],
            "precip": series["precipitation"][idx],
        })

    return out

def calcular_distancia_ruta(path_latlon):
    """Suma las distancias de todos los segmentos de una lista de coordenadas."""
    if not path_latlon or len(path_latlon) < 2: return 0.0
    metros = sum(haversine_distance(path_latlon[i], path_latlon[i+1]) 
               for i in range(len(path_latlon) - 1))
    return metros/1000


if __name__ == "__main__":
    geojson_file = "./obstaculos_finales_A_estrella.geojson"
    
    # Desempaquetamos los nuevos valores de retorno
    route_latlon, cell_path, (start_ij, goal_ij), m = plan_route_cells(geojson_file)

    if route_latlon:
        print("\n" + "="*40)
        print("📍 COORDENADAS FINALES DE LA RUTA (Lat, Lon)")
        print("="*40)
        
        # Imprimir en consola formato lista python
        # print(route_latlon) 

        # O imprimir bonito punto por punto
        for i, (lat, lon) in enumerate(route_latlon):
            print(f"WP {i+1}: {lat:.6f}, {lon:.6f}")
            
        # OPCIONAL: Guardar en un archivo JSON simple para usar luego
        output_data = {
            "type": "UAV_Path",
            "coordinates": route_latlon
        }
        with open("ruta_uav_final.json", "w") as f:
            json.dump(output_data, f, indent=4)
        print("\n💾 Ruta guardada en 'ruta_uav_final.json'")
        
    else:
        print("❌ No se pudo generar la ruta.")
    
    perfil = get_route_weather_profile(
    route_latlon=route_latlon,
    start_time=datetime(2025, 12, 20, 15, 0, tzinfo=ZoneInfo("America/Mexico_City")),
    speed_kmh=100.0,
    sample_every_km=5.0,
    use_minutely_15=True
    )

    for p in perfil[:5]:
        print(p)