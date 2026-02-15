import streamlit as st
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium
from folium.plugins import Draw, MousePosition
from shapely.geometry import shape, Point, LineString, mapping
from shapely.ops import unary_union
import numpy as np
import math
import heapq
import requests
import json
import os
import rasterio
from rasterio.features import shapes
import elevation
from shapely.geometry import LineString # <--- Importante para el simplify
from rasterio import features
from rasterio.transform import from_bounds
from rasterio import features
from rasterio.transform import Affine # <--- IMPORTANTE
import numpy as np
import math
import joblib
from shapely.geometry import LineString
from shapely.geometry import LineString, Point

# ==========================================
# CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(layout="wide", page_title="Planificador UAV Completo")

st.title("VANUME")
st.title("Sistema de Planificación de Vuelo UAV (A*)")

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


def renderizar_panel_clima(titulo, weather):
    """Renderiza los datos del clima que YA fueron descargados."""
    st.markdown(f"### {titulo}")
    
    # Cálculos GO/NO-GO usando el diccionario weather pasado
    gust = (weather["wind_speed"] or 0) + 3.0
    estado, razones = eiger_go_nogo(
        temp=weather["temp"],
        altitude=weather["altitude"],
        wind=weather["wind_speed"],
        gust=gust,
        rain=weather["precip"],
        snowfall=weather["snowfall"],
    )

    # Mostrar Métricas
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Temperatura [°C]", f"{weather['temp']:.1f}")
        st.metric("Humedad relativa [%]", f"{weather['humidity']:.0f}")
        st.metric("Viento [m/s]", f"{weather['wind_speed']:.1f}")
    with c2:
        st.metric("Dirección viento [°]", f"{weather['wind_dir']:.0f}")
        st.metric("Precipitación [mm/h]", f"{weather['precip']:.2f}")
        st.metric("Altitud [m]", f"{weather['altitude']:.0f}")

    # Mostrar Veredicto
    if estado == "GO":
        st.success(f"✅ ESTADO: {estado}")
    else:
        st.error(f"⛔ ESTADO: {estado}")
        with st.expander("Ver razones NO-GO"):
            for r in razones:
                st.write(f"- {r}")
    st.divider()

# ==========================================
# MÓDULO DE IA (PREDICCIÓN DE ENERGÍA)
# ==========================================
class EnergyPredictorAI:
    def __init__(self, model_path="modelo_uav_bateria.joblib"):
        self.model_path = model_path
        self.model = None

    def cargar_modelo(self):
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            return True
        return False

    def predecir_consumo(self, distancia_km, payload_kg, viento_ms, temp_c, precip_mm):
        # Si el modelo no está cargado, intentamos cargarlo
        if self.model is None:
            if not self.cargar_modelo():
                st.error("❌ Error: No se encuentra el archivo 'modelo_uav_bateria.joblib'. Ejecuta entrenar_modelo.py primero.")
                return 0.0
        
        # 2. Haces la conversión (El Puente)
        # Definimos un umbral: si cae más de 0.1mm de agua, consideramos que "hay lluvia"
        if precip_mm > 0.1:
            lluvia_input = 1  # Se activa la penalización en la IA
        else:
            lluvia_input = 0  # Todo bien, no hay penalización    

        # Creamos el DataFrame con el MISMO orden que usamos al entrenar
        input_data = pd.DataFrame({
            'distancia_km': [distancia_km],
            'payload_kg': [payload_kg],
            'viento_ms': [viento_ms],
            'temp_c': [temp_c],
            "lluvia": [lluvia_input]
        })
        return self.model.predict(input_data)[0]


# ==========================================
# 1. CLASES Y FUNCIONES DEL ALGORITMO A*
# ==========================================

INF = float('inf')

class AStar:
    def __init__(self, grid):
        self.grid = grid
        self.h = len(grid)
        self.w = len(grid[0])

    def _heuristic(self, a, b):
        # Distancia Euclidiana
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
        # 8-conexo
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            n = (x + dx, y + dy)
            if self._in_bounds(n) and self._is_free(n):
                yield n

    def _cost(self, a, b):
        if not self._is_free(a) or not self._is_free(b): return INF
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return 2**0.5 if dx == 1 and dy == 1 else 1.0

    def search(self, start, goal):
        open_set = []
        heapq.heappush(open_set, (self._heuristic(start, goal), 0.0, start))
        came_from = {}
        g_score = {start: 0.0}

        while open_set:
            _, g, current = heapq.heappop(open_set)

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            if g > g_score.get(current, INF): continue

            for nb in self._neighbors(current):
                tentative_g = g + self._cost(current, nb)
                if tentative_g < g_score.get(nb, INF):
                    g_score[nb] = tentative_g
                    came_from[nb] = current
                    f_nb = tentative_g + self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f_nb, tentative_g, nb))
        return None

def chaikin_smoothing(path_latlon, n_iter=3):
    pts = list(path_latlon)
    if len(pts) < 3: return pts
    for _ in range(n_iter):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p0, p1 = np.array(pts[i]), np.array(pts[i+1])
            new_pts.extend([tuple(0.85*p0 + 0.15*p1), tuple(0.15*p0 + 0.85*p1)])
        new_pts.append(pts[-1])
        pts = new_pts
    return pts

def prune_path_collisions(path_latlon, obstacles_shapely):
    """
    Aplica la técnica de 'Rubber Banding'.
    Intenta conectar el punto actual con el punto más lejano posible
    sin chocar con obstáculos. Esto garantiza líneas 100% rectas en espacios libres.
    """
    if not path_latlon or len(path_latlon) < 3:
        return path_latlon

    # Lista final de puntos (empezamos con el primero)
    pruned_path = [path_latlon[0]]
    
    # Índice actual (donde estamos parados)
    current_idx = 0
    total_points = len(path_latlon)

    while current_idx < total_points - 1:
        # Buscamos el siguiente salto más largo posible
        # Empezamos mirando al FINAL de la ruta y vamos retrocediendo
        for next_idx in range(total_points - 1, current_idx, -1):
            
            # 1. Si es el punto vecino inmediato, no hay nada que comprobar, avanzamos.
            if next_idx == current_idx + 1:
                pruned_path.append(path_latlon[next_idx])
                current_idx = next_idx
                break
            
            # 2. Creamos una línea recta imaginaria entre DONDE ESTOY y DONDE QUIERO IR
            # Shapely usa (Lon, Lat) para geometría
            p1 = (path_latlon[current_idx][1], path_latlon[current_idx][0])
            p2 = (path_latlon[next_idx][1], path_latlon[next_idx][0])
            linea_vision = LineString([p1, p2])
            
            # 3. ¿Choca con algo?
            # Usamos 'intersects'. Si obstacles es None, el camino está libre.
            if obstacles_shapely is None or not linea_vision.intersects(obstacles_shapely):
                # ¡CAMINO LIBRE! Saltamos todos los puntos intermedios
                pruned_path.append(path_latlon[next_idx])
                current_idx = next_idx # Nos movemos a ese punto avanzado
                break # Salimos del for y repetimos desde el nuevo punto
                
    return pruned_path

def haversine_distance(coord1, coord2):
    R = 6371000
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

def calcular_distancia_ruta(path_latlon):
    if not path_latlon or len(path_latlon) < 2: return 0.0
    metros = sum(haversine_distance(path_latlon[i], path_latlon[i+1]) for i in range(len(path_latlon) - 1))
    return metros / 1000.0  # Devuelve km

# ==========================================
# 2. FUNCIONES DE PROCESAMIENTO GEO/GRID
# ==========================================

def load_scenario_geojson(path_geojson):
    with open(path_geojson, "r", encoding="utf-8") as f:
        data = json.load(f)
    polygons, points = [], []
    for feat in data["features"]:
        geom = shape(feat["geometry"])
        if geom.geom_type in ("Polygon", "MultiPolygon"): polygons.append(geom)
        elif geom.geom_type == "Point": points.append(geom)
    
    obstacles = unary_union(polygons) if polygons else None
    if len(points) < 2: return None, None, None, None # Error handling simplificado
    
    # Asumimos Point 0 = Start, Point 1 = Goal (segun orden de creación)
    start_latlon = (points[0].y, points[0].x)
    goal_latlon  = (points[-1].y, points[-1].x) # Tomamos el último punto como Goal
    return obstacles, start_latlon, goal_latlon, points

def build_grid_from_obstacles(obstacles, start_latlon, goal_latlon, nx=100, margin_deg=0.002):
    # 1. Inicializar listas de límites
    lats = [start_latlon[0], goal_latlon[0]]
    lons = [start_latlon[1], goal_latlon[1]]

    # 2. Si hay obstáculos, expandimos los límites
    if obstacles is not None:
        minx, miny, maxx, maxy = obstacles.bounds
        lons.extend([minx, maxx])
        lats.extend([miny, maxy])

    # 3. Calcular Bounding Box FINAL
    lat_min, lat_max = min(lats) - margin_deg, max(lats) + margin_deg
    lon_min, lon_max = min(lons) - margin_deg, max(lons) + margin_deg

    # 4. Calcular dimensiones
    lat_avg = math.radians((lat_min + lat_max) / 2)
    aspect_ratio = ((lon_max - lon_min) * math.cos(lat_avg)) / (lat_max - lat_min)
    ny = int(nx / aspect_ratio)
    
    # 5. Crear Grid Vacio (uint8 es más rápido y ligero)
    grid = np.zeros((ny, nx), dtype='uint8')

    # =========================================================
    # CORRECCIÓN CRÍTICA: TRANSFORMACIÓN MANUAL (Cartesiana)
    # =========================================================
    # Calculamos cuánto mide cada celda en grados
    res_x = (lon_max - lon_min) / nx
    res_y = (lat_max - lat_min) / ny

    # Creamos una Transformación que pone el (0,0) abajo a la izquierda.
    # Affine(scale_x, shear_x, offset_x, shear_y, scale_y, offset_y)
    # Nota el 'res_y' positivo. En imágenes suele ser negativo.
    transform = Affine(res_x, 0.0, lon_min, 0.0, res_y, lat_min)

    # 6. "Quemar" obstáculos en el grid
    if obstacles is not None:
        shapes_to_burn = []
        # Normalizamos a lista de tuplas (geom, valor)
        if obstacles.geom_type == 'Polygon':
            shapes_to_burn.append((obstacles, 1))
        elif obstacles.geom_type == 'MultiPolygon':
            for geom in obstacles.geoms:
                shapes_to_burn.append((geom, 1))
        
        if shapes_to_burn:
            features.rasterize(
                shapes=shapes_to_burn,
                out=grid,            # Escribir directo en la matriz
                transform=transform, # Usar nuestra transformación corregida
                all_touched=True,    # Si toca la celda, es obstáculo
                default_value=1,
                dtype='uint8'
            )

    # 7. Funciones de conversión (Ahora coinciden perfectamente con el transform)
    def latlon_to_ij(lat, lon):
        ix = int((lon - lon_min) / (lon_max - lon_min) * nx)
        iy = int((lat - lat_min) / (lat_max - lat_min) * ny)
        return (max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy)))

    def ij_to_latlon(ix, iy):
        # Centro de la celda
        lon = lon_min + (ix + 0.5) * res_x
        lat = lat_min + (iy + 0.5) * res_y
        return (lat, lon)

    return grid, latlon_to_ij(*start_latlon), latlon_to_ij(*goal_latlon), ij_to_latlon, (lat_min, lon_min, lat_max, lon_max)

# ==========================================
# 3. FUNCIONES DE MAPA (ELEVACIÓN Y DRAW)
# ==========================================

def bbox_km(lat, lon, half_km=100):
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)

@st.cache_data(show_spinner=True)
def obtener_datos_elevacion(lat, lon, umbral=3000, half_km=100):
    bounds = bbox_km(lat, lon, half_km)
    abs_out_tif = os.path.abspath("dem_srtm_clip.tif")
    
    try:
        if os.path.exists(abs_out_tif): os.remove(abs_out_tif)
        elevation.clip(bounds=bounds, output=abs_out_tif, product="SRTM1")
    except Exception:
        return bounds, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    if not os.path.exists(abs_out_tif): return bounds, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    with rasterio.open(abs_out_tif) as src:
        dem = src.read(1)
        valid = (dem > -500) & (dem < 9000)
        mask = (dem > umbral) & valid
        geoms = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=src.transform) if v == 1]

    if not geoms: return bounds, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=src.crs).to_crs(epsg=4326)
    gdf = gdf[gdf.to_crs(epsg=3857).area >= 200000] # Filtro de ruido
    gdf["geometry"] = gdf["geometry"].simplify(0.0003)
    return bounds, gdf

def combinar_y_guardar_geojson(gdf_auto, start_lat, start_lon, dibujos_manuales, filename):
    # 1. Start Point
    gdf_start = gpd.GeoDataFrame({"tipo": ["START"]}, geometry=[Point(start_lon, start_lat)], crs="EPSG:4326")
    
    # 2. Manual Goal y Obstaculos
    geoms, tipos = [], []
    if dibujos_manuales:
        for dibujo in dibujos_manuales:
            geom = shape(dibujo["geometry"])
            if geom.geom_type == "Point": tipos.append("GOAL")
            else: tipos.append("OBSTACULO_MANUAL")
            geoms.append(geom)
    
    gdf_manual = gpd.GeoDataFrame({"tipo": tipos, "geometry": geoms}, crs="EPSG:4326") if geoms else gpd.GeoDataFrame(columns=["geometry", "tipo"], crs="EPSG:4326")
    
    # 3. Auto Obstaculos
    if gdf_auto is not None and not gdf_auto.empty:
        gdf_auto = gdf_auto.copy()
        gdf_auto["tipo"] = "OBSTACULO_AUTO"
    else:
        gdf_auto = gpd.GeoDataFrame(columns=["geometry", "tipo"], crs="EPSG:4326")

    # 4. Combinar
    gdf_final = pd.concat([gdf_auto, gdf_start, gdf_manual], ignore_index=True)
    gdf_final.to_file(filename, driver="GeoJSON")
    return gdf_final

# ==========================================
# 4. UI: SIDEBAR E INPUTS
# ==========================================
umbral_alt = 3000       # Altura en metros
resolution_x = 500      # Resolución del Grid
radio_analisis = 100    # Radio en km (lo que mencionamos antes)

with st.sidebar:
    if st.button("Reiniciar", type="secondary", use_container_width=True):
        st.session_state.clear()  # Borra clima, ruta, dibujos, todo.
        st.rerun()                # Recarga la app como si fuera nueva

    st.header("Configuración de Misión")
    start_lat = st.number_input("Latitud Start", value=19.4326, format="%.7f")
    start_lon = st.number_input("Longitud Start", value=-99.1332, format="%.7f")
    st.header("Datos de la Misión")
    st.info(f"""
    Parámetros Fijos
    
    **Start:** {start_lat}, {start_lon}
    **Umbral Altura:** {umbral_alt} m
    **Radio Mapa:** {radio_analisis} km
    **Resolución:** {resolution_x} celdas
    """)

    payload_kg = st.number_input("Peso de la carga (kg)", min_value=0, max_value=3, value=0, step=1)
    
    if "clima_start" in st.session_state and "clima_goal" in st.session_state:
        st.title("🛡️ Análisis de Seguridad")
        renderizar_panel_clima("1. Despegue (START)", st.session_state["clima_start"])
        renderizar_panel_clima("2. Aterrizaje (GOAL)", st.session_state["clima_goal"])


# ==========================================
# 5. LÓGICA PRINCIPAL (MAPA 1)
# ==========================================

# Carga de datos
bounds, gdf_zonas = obtener_datos_elevacion(start_lat, start_lon, umbral_alt)
west, south, east, north = bounds

col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("1. Mapa de Definición")
    m = folium.Map(location=[start_lat, start_lon], zoom_start=9)
    folium.Marker([start_lat, start_lon], icon=folium.Icon(color="green", icon="home"), popup="START").add_to(m)
    folium.Circle([start_lat, start_lon], radius=100000, color="green", fill=True, fill_opacity=0.05).add_to(m)
    
    if not gdf_zonas.empty:
        folium.GeoJson(gdf_zonas, style_function=lambda x: {"color":"red", "weight":0, "fillOpacity":0.5}).add_to(m)

    draw = Draw(export=False, draw_options={'polyline':False, 'rectangle':True, 'circle':False, 'polygon':True, 'marker':True})
    draw.add_to(m)
    
    MousePosition(
    position="topright",
    separator=" , ",
    prefix="Lat, Lon:",
    num_digits=6,
    ).add_to(m)

    st_data = st_folium(m, width="100%", height=500, key="mapa_input")

with col2:
    st.subheader("Acciones")
    goal_coords = None
    hay_dibujos = False
    
    if st_data and "all_drawings" in st_data and st_data["all_drawings"]:
        hay_dibujos = True
        markers = [d for d in st_data["all_drawings"] if d['geometry']['type'] == 'Point']
        if markers:
            coords = markers[-1]['geometry']['coordinates']
            goal_coords = (coords[1], coords[0]) # Lat, Lon
            st.success(f"📍 Goal: {goal_coords[0]:.4f}, {goal_coords[1]:.4f}")
        else:
            st.info("Pon un Marcador (📍) para el Goal.")

    if st.button("Generar Ruta", type="primary", disabled=not (hay_dibujos and goal_coords)):
        try:
            # 1. Obtener los diccionarios de clima (get_weather)
            w_start = get_weather(start_lat, start_lon)
            w_goal = get_weather(goal_coords[0], goal_coords[1])
            
            # 2. Guardar en session_state (para que no se borren al recargar)
            st.session_state["clima_start"] = w_start
            st.session_state["clima_goal"] = w_goal
            
            # 3. Mostrar en el Sidebar usando los diccionarios (NO las coordenadas)
            with st.sidebar:
                st.title("🛡️ Análisis de Seguridad")
                st.info("Condiciones calculadas:")
                renderizar_panel_clima("1. Despegue (START)", w_start)
                renderizar_panel_clima("2. Aterrizaje (GOAL)", w_goal)
                
        except Exception as e:
            st.sidebar.error(f"Error obteniendo clima: {e}")
        with st.status("Procesando misión...", expanded=True) as status:
            
            # PASO 1: GeoJSON
            st.write("Fusionando obstáculos...")
            archivo_geojson = "obstaculos_finales_A_estrella.geojson"
            combinar_y_guardar_geojson(gdf_zonas, start_lat, start_lon, st_data["all_drawings"], archivo_geojson)
            
            # PASO 2: Cargar y Grid
            st.write("Construyendo Grid Binaria...")
            obstacles, start_pos, goal_pos, points = load_scenario_geojson(archivo_geojson)
            grid, start_ij, goal_ij, ij_to_latlon, meta_bbox = build_grid_from_obstacles(
                obstacles, start_pos, goal_pos, nx=resolution_x, margin_deg=0.005
            )
            
            # PASO 3: A*
            st.write("Ejecutando algoritmo A*...")
            planner = AStar(grid.tolist())
            path_cells = planner.search(start_ij, goal_ij)
            
            if path_cells:
                # --- AQUÍ ESTÁ LA LÓGICA DE SUAVIZADO CORREGIDA ---
                
                # A. Convertir celdas a Lat/Lon
                path_latlon = [ij_to_latlon(ix, iy) for (ix, iy) in path_cells]

                # B. PODADO DE RUTA (RUBBER BANDING) <--- AQUÍ EL CAMBIO CLAVE
                # Esto eliminará el zig-zag y tirará una línea recta perfecta a través del mapa
                # si no hay obstáculos en medio.
                straight_path = prune_path_collisions(path_latlon, obstacles)

                # C. SUAVIZADO CHAIKIN
                # Ahora que tenemos rectas largas, solo curvamos las intersecciones
                # n_iter=3 o 4 da curvas muy bonitas tipo avión
                smooth_path = chaikin_smoothing(straight_path, n_iter=3)

                # D. Guardar
                st.session_state["resultado_path"] = smooth_path
                
                # ----------------------------------------------------

                dist_km = calcular_distancia_ruta(smooth_path)
# ============================================================
                #  NUEVO: INVOCAR A LA INTELIGENCIA ARTIFICIAL
                # ============================================================
                st.write("🧠 Consultando modelo de IA (Random Forest)...")
                
                # 1. Instanciar y Entrenar (simulamos carga de modelo)
                ai_brain = EnergyPredictorAI()
                
                
                # 2. Obtener condiciones actuales
                # Usamos el clima del START como referencia
                if "clima_start" in st.session_state:
                    clima_ref = st.session_state["clima_start"]
                    wind_current = clima_ref["wind_speed"]
                    temp_current = clima_ref["temp"]
                    precip_current = clima_ref["precip"]
                else:
                    # Fallback por seguridad si no hay clima
                    wind_current = 0
                    temp_current = 20
                
                # 3. Predecir
                # Pasamos 'payload_kg' que viene del slider del Sidebar
                consumo_estimado = ai_brain.predecir_consumo(dist_km, payload_kg, wind_current, temp_current, precip_current)
                # ============================================================

                # Guardar resultados
                st.session_state["resultado_path"] = smooth_path
                st.session_state["resultado_dist"] = dist_km
                st.session_state["resultado_obstacles"] = obstacles
                st.session_state["resultado_bateria"] = consumo_estimado
                
                status.update(label="¡Ruta Calculada e Inteligencia Aplicada!", state="complete", expanded=False)
            else:
                st.error("❌ No se encontró un camino posible.")
                status.update(label="Fallo en cálculo", state="error")

# ==========================================
# 6. RESULTADOS (MAPA 2)
# ==========================================

if "resultado_path" in st.session_state:
    st.divider()
    st.subheader("2. Resultado de Planificación")
    
    res_path = st.session_state["resultado_path"]
    dist = st.session_state["resultado_dist"]
    obs = st.session_state["resultado_obstacles"]
    
    col_res1, col_res2 = st.columns([3, 1])
    
    with col_res1:
        # Centrar mapa en la ruta
        center_lat = sum(p[0] for p in res_path) / len(res_path)
        center_lon = sum(p[1] for p in res_path) / len(res_path)
        
        m2 = folium.Map(location=[center_lat, center_lon], zoom_start=11)
        
        # Start / Goal
        folium.Marker(res_path[0], popup="Start", icon=folium.Icon(color="green", icon="play")).add_to(m2)
        folium.Marker(res_path[-1], popup="Goal", icon=folium.Icon(color="red", icon="flag")).add_to(m2)
        MousePosition(
        position="topright",
        separator=" , ",
        prefix="Lat, Lon:",
        num_digits=6,
        ).add_to(m2)
        
        # Obstáculos
        if obs is not None:
            folium.GeoJson(mapping(obs), style_function=lambda x: {"color":"red", "fillOpacity":0.3, "weight":1}).add_to(m2)
        
        # Ruta
        folium.PolyLine(res_path, color="orange", weight=4, opacity=0.9, tooltip="Ruta Suavizada").add_to(m2)
        
        st_folium(m2, width="100%", height=500, key="mapa_resultado")
        
    with col_res2:
        st.markdown("### 📊 Análisis de Misión")
        st.metric("Distancia Total", f"{dist:.2f} km")
        
        # --- NUEVO: VISUALIZACIÓN IA ---
        if "resultado_bateria" in st.session_state:
            bat = st.session_state["resultado_bateria"]
            
            # Usamos delta_color="inverse" para que si sube el consumo se ponga rojo
            st.metric(
                label="Consumo Batería (IA)", 
                value=f"{bat:.1f} %",
                delta=f"{bat:.1f}% Est.",
                delta_color="off"
            )
            
            # Lógica de semáforo para la batería
            bar_color = "green"
            if bat > 90:
                st.error("⚠️ CRÍTICO: Se predice fallo de energía.")
                bar_color = "red"
            elif bat > 75:
                st.warning("⚠️ RIESGO: Consumo alto.")
                bar_color = "orange"
            else:
                st.success("✅ ENERGÍA: Vuelo viable.")
            
            # Una barrita visual de progreso (opcional, pero se ve pro)
            st.progress(min(int(bat), 100) / 100)
            
        st.metric("Distancia Total", f"{dist:.2f} km")
        if dist > 100:
            st.error("⚠️ La ruta excede el rango operativo (100km).")
        else:
            st.success("✅ Ruta dentro del rango operativo.")
            
        # Opción para descargar la ruta
        linea_ruta = LineString([(p[1], p[0]) for p in res_path]) # GeoJSON usa Lon, Lat
        gdf_ruta = gpd.GeoDataFrame({"id": [1]}, geometry=[linea_ruta], crs="EPSG:4326")
        geojson_ruta = gdf_ruta.to_json()
        
        st.download_button(
            label="Descargar Ruta (GeoJSON)",
            data=geojson_ruta,
            file_name="ruta_uav_optima.geojson",
            mime="application/json"
        )