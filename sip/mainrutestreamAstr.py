"""
Malditasea - Generador de rutas óptimas (versión Streamlit + A*)
"""

import math
import random
import json
import heapq

import numpy as np
import requests
import streamlit as st
from streamlit_folium import st_folium

import folium
from folium.plugins import Draw
from shapely.geometry import shape, LineString, box, mapping
from shapely.ops import unary_union


# =========================================================
# MÓDULOS DE CLIMA Y GO/NO-GO (EIGER) - SIN CAMBIOS
# =========================================================

def get_weather(lat, lon):
    """Obtiene datos meteorológicos actuales y elevación desde Open-Meteo."""
    url_forecast = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,wind_speed_10m,wind_direction_10m,"
        "precipitation,is_day,relative_humidity_2m,snowfall"
    )
    r = requests.get(url_forecast, timeout=10)
    r.raise_for_status()
    current = r.json()["current"]

    url_elev = (
        "https://api.open-meteo.com/v1/elevation"
        f"?latitude={lat}&longitude={lon}"
    )
    r = requests.get(url_elev, timeout=10)
    r.raise_for_status()
    elev_data = r.json()

    altitude = elev_data["elevation"][0]

    weather = {
        "temp": current.get("temperature_2m"),
        "humidity": current.get("relative_humidity_2m"),
        "wind_speed": current.get("wind_speed_10m"),
        "wind_dir": current.get("wind_direction_10m"),
        "precip": current.get("precipitation"),
        "snowfall": current.get("snowfall"),
        "altitude": altitude,
    }
    return weather


def eiger_go_nogo(temp, altitude, wind, gust, rain, snowfall):
    reasons = []
    if temp is not None and (temp < 0 or temp > 40):
        reasons.append(f"Temperatura fuera de rango (0–40°C): {temp:.1f} °C")
    if altitude is not None and altitude > 3000:
        reasons.append(f"Altitud excede límite operativo (3000 m): {altitude:.0f} m")
    if wind is not None and wind > 12:
        reasons.append(f"Viento excede límite VTOL (12 m/s): {wind:.1f} m/s")
    if gust is not None and gust > 15:
        reasons.append(f"Ráfagas exceden límite ala fija (15 m/s): {gust:.1f} m/s")
    if rain is not None and rain > 1:
        reasons.append(f"Precipitación fuerte detectada: {rain:.2f} mm/h")
    if snowfall is not None and snowfall > 0:
        reasons.append(f"Nevada detectada: {snowfall:.2f} cm/h")

    if reasons:
        return "NO-GO", reasons
    else:
        return "GO", ["Todas las condiciones dentro de límites"]


# =========================================================
# PROCESADO DE DIBUJOS / GEOJSON
# =========================================================

def procesar_dibujos(all_drawings):
    """
    Convierte las geometrías dibujadas en el mapa
    en lista de puntos (lat, lon) y obstáculos (polígonos shapely).
    """
    points = []
    polygons = []

    for feat in all_drawings:
        geom = feat.get("geometry")
        if not geom:
            continue
        g = shape(geom)
        if g.geom_type == "Point":
            points.append((g.y, g.x))  # lat, lon
        elif g.geom_type in ("Polygon", "MultiPolygon"):
            polygons.append(g)

    obstacles = unary_union(polygons) if polygons else None
    return points, obstacles


def procesar_geojson_archivo(file_obj):
    js = json.load(file_obj)
    points = []
    polygons = []
    for feat in js.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        g = shape(geom)
        if g.geom_type == "Point":
            points.append((g.y, g.x))  # lat, lon
        elif g.geom_type in ("Polygon", "MultiPolygon"):
            polygons.append(g)
    obstacles = unary_union(polygons) if polygons else None
    return points, obstacles


# =========================================================
# CLASE A* (ASTAR)
# =========================================================

class AStar:
    def __init__(self, grid):
        """
        grid: lista de listas o array numpy con 0 (libre) y 1 (obstáculo)
        """
        self.grid = grid
        self.h = len(grid)
        self.w = len(grid[0])

    def _heuristic(self, a, b):
        # Distancia Manhattan (rápida para grids)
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
        # 8-conexo: ortogonales + diagonales
        moves = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]
        for dx, dy in moves:
            n = (x + dx, y + dy)
            if self._in_bounds(n) and self._is_free(n):
                yield n

    def _cost(self, a, b):
        # Costo de movimiento: 1 para ortogonal, sqrt(2) para diagonal
        if not self._is_free(a) or not self._is_free(b):
            return float('inf')
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        if dx == 1 and dy == 1:
            return 1.4142  # aprox raiz de 2
        return 1.0

    def search(self, start, goal):
        """
        A* clásico.
        start, goal: tuplas (x, y) indices del grid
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
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            if g > g_score.get(current, float('inf')):
                continue

            for nb in self._neighbors(current):
                tentative_g = g + self._cost(current, nb)
                if tentative_g < g_score.get(nb, float('inf')):
                    g_score[nb] = tentative_g
                    came_from[nb] = current
                    f_nb = tentative_g + self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f_nb, tentative_g, nb))

        return None


# =========================================================
# GENERACIÓN DE GRID DESDE OBSTÁCULOS
# =========================================================

def build_grid_from_obstacles(
    obstacles,
    start_latlon,
    goal_latlon,
    nx=60,
    ny=60,
    margin_deg=0.002,
):
    """
    Crea un grid 2D sobre el área de interés.
    Devuelve grid, start_ij, goal_ij y función de conversión.
    """
    # 1) Determinar bounding box
    lats = [start_latlon[0], goal_latlon[0]]
    lons = [start_latlon[1], goal_latlon[1]]

    if obstacles is not None:
        minx, miny, maxx, maxy = obstacles.bounds
        lons.extend([minx, maxx])
        lats.extend([miny, maxy])

    lat_min, lat_max = min(lats) - margin_deg, max(lats) + margin_deg
    lon_min, lon_max = min(lons) - margin_deg, max(lons) + margin_deg

    # 2) Crear grid vacío
    grid = np.zeros((ny, nx), dtype=int)

    def cell_polygon(ix, iy):
        lon0 = lon_min + (ix / nx) * (lon_max - lon_min)
        lon1 = lon_min + ((ix + 1) / nx) * (lon_max - lon_min)
        lat0 = lat_min + (iy / ny) * (lat_max - lat_min)
        lat1 = lat_min + ((iy + 1) / ny) * (lat_max - lat_min)
        return box(lon0, lat0, lon1, lat1)

    # 3) Marcar obstáculos
    if obstacles is not None:
        for iy in range(ny):
            for ix in range(nx):
                cell = cell_polygon(ix, iy)
                if cell.intersects(obstacles):
                    grid[iy, ix] = 1

    # 4) Conversión
    def latlon_to_ij(lat, lon):
        ix = int((lon - lon_min) / (lon_max - lon_min) * nx)
        iy = int((lat - lat_min) / (lat_max - lat_min) * ny)
        ix = max(0, min(nx - 1, ix))
        iy = max(0, min(ny - 1, iy))
        return (ix, iy)

    def ij_to_latlon(ix, iy):
        lon = lon_min + (ix + 0.5) / nx * (lon_max - lon_min)
        lat = lat_min + (iy + 0.5) / ny * (lat_max - lat_min)
        return (lat, lon)

    start_ij = latlon_to_ij(*start_latlon)
    goal_ij = latlon_to_ij(*goal_latlon)

    return grid, start_ij, goal_ij, ij_to_latlon


# =========================================================
# MAPAS FOLIUM
# =========================================================

def crear_mapa_dibujable(latitud, longitud):
    m = folium.Map(location=[latitud, longitud], zoom_start=14)
    Draw(
        export=False,
        draw_options={
            'polyline': False,
            'circle': False,
            'marker': True,
            'polygon': True,
            'rectangle': True,
            'circlemarker': False,
        }
    ).add_to(m)
    return m


def show_astar_route(points, obstacles, path_latlon):
    """
    Muestra el mapa con:
    - Marcadores de inicio y fin.
    - Obstáculos en rojo.
    - Ruta A* calculada en azul.
    """
    start_p = points[0]
    goal_p = points[-1]
    
    # Centrar en el promedio
    center_lat = (start_p[0] + goal_p[0]) / 2
    center_lon = (start_p[1] + goal_p[1]) / 2
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=15)

    # Marcadores
    folium.Marker(start_p, popup="Inicio", icon=folium.Icon(color="green", icon="play")).add_to(m)
    folium.Marker(goal_p, popup="Destino", icon=folium.Icon(color="black", icon="flag")).add_to(m)

    # Obstáculos
    if obstacles:
        if obstacles.geom_type == "Polygon":
            folium.GeoJson(
                mapping(obstacles),
                style_function=lambda x: {"fillColor": "red", "color": "red", "fillOpacity": 0.4},
            ).add_to(m)
        elif obstacles.geom_type == "MultiPolygon":
            for poly in obstacles.geoms:
                folium.GeoJson(
                    mapping(poly),
                    style_function=lambda x: {"fillColor": "red", "color": "red", "fillOpacity": 0.4},
                ).add_to(m)

    # Ruta A*
    if path_latlon:
        folium.PolyLine(
            path_latlon,
            weight=4,
            color="blue",
            opacity=0.8,
            tooltip="Ruta A*"
        ).add_to(m)

    return m


# =========================================================
# APP STREAMLIT
# =========================================================

def main():
    st.set_page_config(page_title="Rutas Óptimas A*", layout="wide")
    st.title("-- VANUME --")
    st.markdown("### Planificación de Rutas UAV (Algoritmo A*)")

    with st.sidebar:
        st.header("1. Configuración de Zona")
        latitud = st.number_input("Latitud Centro", value=19.353773, format="%.6f")
        longitud = st.number_input("Longitud Centro", value=-99.13589, format="%.6f")

        if st.button("Consultar clima y GO/NO-GO"):
            try:
                weather = get_weather(latitud, longitud)
                st.session_state["weather"] = weather
            except Exception as e:
                st.error(f"Error clima: {e}")

        st.markdown("---")
        st.header("2. Archivo GeoJSON (Opcional)")
        uploaded_geojson = st.file_uploader(
            "Sube GeoJSON con Puntos y Polígonos",
            type=["geojson", "json"],
        )

    # --- Mostrar Clima (Si existe) ---
    weather = st.session_state.get("weather")
    if weather:
        st.subheader("Condiciones meteorológicas en el punto de referencia")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Temperatura [°C]", f"{weather['temp']:.1f}")
            st.metric("Humedad relativa [%]", f"{weather['humidity']:.0f}")
        with col2:
            st.metric("Viento [m/s]", f"{weather['wind_speed']:.1f}")
            st.metric("Dirección viento [°]", f"{weather['wind_dir']:.0f}")
        with col3:
            st.metric("Precipitación [mm/h]", f"{weather['precip']:.2f}")
            st.metric("Altitud [m]", f"{weather['altitude']:.0f}")

        gust = (weather["wind_speed"] or 0) + 3.0  # suposición
        estado, razones = eiger_go_nogo(
            temp=weather["temp"],
            altitude=weather["altitude"],
            wind=weather["wind_speed"],
            gust=gust,
            rain=weather["precip"],
            snowfall=weather["snowfall"],
        )

        if estado == "GO":
            st.success("Estado: GO")
        else:
            st.error("Estado: NO-GO")

        st.write("Razones:")
        for r in razones:
            st.write(f"- {r}")

    st.markdown("---")
    st.subheader("3. Definir Misión")
    st.markdown(
        """
        1. Pon **al menos 2 Marcadores**: El primero será el **Inicio**, el último el **Destino**. 
        2.Usa las herramientas de dibujo (cuadrado a la izquierda del mapa) para dibujar **Polígonos (Zonas de No Vuelo)**.
        """
    )

    col_map, col_run = st.columns([2, 1])

    with col_map:
        mapa = crear_mapa_dibujable(latitud, longitud)
        # map_data contiene lo que el usuario dibuja
        map_data = st_folium(mapa, width="100%", height=500, key="mapa_input")

        drawings = []
        if map_data:
            drawings = map_data.get("all_drawings") or []
            # Fallback por si acaso
            if not drawings and map_data.get("last_active_drawing"):
                drawings = [map_data.get("last_active_drawing")]

    with col_run:
        st.markdown("### Parámetros A*")
        st.write("Resolución de la Rejilla (Grid):")
        nx = st.slider("Celdas en X (Longitud)", 20, 150, 60)
        ny = st.slider("Celdas en Y (Latitud)", 20, 150, 60)
        
        margin = st.number_input("Margen de seguridad (grados)", value=0.001, format="%.4f")

        use_uploaded = st.checkbox("Usar GeoJSON subido", value=False)

        calculate_btn = st.button("Calcular Ruta A*", type="primary")

        if calculate_btn:
            try:
                # 1. Obtener puntos y obstáculos
                if use_uploaded and uploaded_geojson:
                    points, obstacles = procesar_geojson_archivo(uploaded_geojson)
                else:
                    points, obstacles = procesar_dibujos(drawings)

                # 2. Validaciones
                if len(points) < 2:
                    st.warning("⚠️ Necesitas al menos 2 puntos (Inicio y Fin).")
                else:
                    start_latlon = points[0]
                    goal_latlon = points[-1]

                    with st.spinner("Generando Grid y buscando ruta..."):
                        # 3. Construir Grid
                        grid, start_ij, goal_ij, ij_to_latlon = build_grid_from_obstacles(
                            obstacles, start_latlon, goal_latlon, nx=nx, ny=ny, margin_deg=margin
                        )

                        # 4. Ejecutar A*
                        astar = AStar(grid)
                        cell_path = astar.search(start_ij, goal_ij)

                    if cell_path is None:
                        st.error("❌ No se encontró ruta. El destino es inalcanzable o está bloqueado.")
                        st.session_state["resultado_astar"] = None
                    else:
                        # Convertir ruta de celdas a lat/lon
                        path_latlon = [ij_to_latlon(ix, iy) for (ix, iy) in cell_path]
                        
                        st.session_state["resultado_astar"] = {
                            "points": points,
                            "obstacles": obstacles,
                            "path": path_latlon,
                            "grid_shape": grid.shape
                        }
                        st.success("✅ ¡Ruta calculada!")

            except Exception as e:
                st.error(f"Error en cálculo: {e}")

    # --- RESULTADO FINAL ---
    if "resultado_astar" in st.session_state and st.session_state["resultado_astar"]:
        res = st.session_state["resultado_astar"]
        st.divider()
        st.subheader("Resultados de Planificación")
        st.write(f"Grid utilizado: {res['grid_shape']} celdas.")
        st.write(f"Longitud de ruta (nodos): {len(res['path'])}")

        m_res = show_astar_route(res["points"], res["obstacles"], res["path"])
        st_folium(m_res, width="100%", height=600, key="mapa_resultado")

if __name__ == "__main__":
    main()