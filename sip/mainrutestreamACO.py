"""
Malditasea - Generador de rutas óptimas (versión Streamlit)
"""

import math
import random
import json

import numpy as np
import requests
import streamlit as st
from streamlit_folium import st_folium

import folium
from folium.plugins import Draw
from shapely.geometry import shape, LineString
from shapely.ops import unary_union


# =========================================================
# MÓDULOS DE CLIMA Y GO/NO-GO (EIGER)
# =========================================================

def get_weather(lat, lon):
    """Obtiene datos meteorológicos actuales y elevación desde Open-Meteo."""
    # 1) Pronóstico actual
    url_forecast = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,wind_speed_10m,wind_direction_10m,"
        "precipitation,is_day,relative_humidity_2m,snowfall"
    )
    r = requests.get(url_forecast, timeout=10)
    r.raise_for_status()
    current = r.json()["current"]

    # 2) Elevación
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

    # Límites basados en la ficha técnica del Eiger (0–40°C, 3000 m, 12–15 m/s aprox.)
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
    Convierte las geometrías dibujadas en el mapa (salida de st_folium)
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
    """Versión alternativa: procesa un archivo GeoJSON subido por el usuario."""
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
# GEOMETRÍA Y COSTES
# =========================================================

def is_visible(p1, p2, obstacles):
    if obstacles is None:
        return True
    # shapely usa (x=lon, y=lat)
    line = LineString([(p1[1], p1[0]), (p2[1], p2[0])])
    return not line.intersects(obstacles)


def haversine_m(p1, p2):
    R = 6371000.0
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(a))


def build_cost_matrix(points, obstacles):
    n = len(points)
    cost = np.full((n, n), np.inf)
    path_exists = [[None] * n for _ in range(n)]

    for i in range(n):
        cost[i, i] = 0.0
        for j in range(i + 1, n):
            if is_visible(points[i], points[j], obstacles):
                d = haversine_m(points[i], points[j])
                cost[i, j] = cost[j, i] = d
                path_exists[i][j] = [points[i], points[j]]
                path_exists[j][i] = [points[j], points[i]]
            else:
                cost[i, j] = cost[j, i] = np.inf

    return cost, path_exists


# =========================================================
# ACO
# =========================================================

class ACO:
    def __init__(
        self,
        cost_matrix,
        n_ants=20,
        n_iter=200,
        alpha=1.0,
        beta=2.0,
        rho=0.5,
        q=1.0,
    ):
        self.cost = cost_matrix
        self.n = cost_matrix.shape[0]
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho  # evaporación
        self.q = q      # cantidad de feromona depositada

        self.tau = np.ones((self.n, self.n))
        self.eta = np.zeros_like(self.cost)
        finite = self.cost < np.inf
        self.eta[finite] = 1.0 / (self.cost[finite] + 1e-9)

        self.best_sol = None
        self.best_cost = float("inf")

    def _probabilities(self, current, allowed):
        tau = self.tau[current, allowed] ** self.alpha
        eta = self.eta[current, allowed] ** self.beta
        num = tau * eta
        denom = np.sum(num)
        if denom == 0:
            probs = np.ones_like(num) / len(num)
        else:
            probs = num / denom
        return probs

    def _ant_walk(self, start=None):
        if start is None:
            start = random.randrange(self.n)
        tour = [start]
        unvisited = set(range(self.n))
        unvisited.remove(start)
        current = start

        while unvisited:
            allowed = np.array(
                [v for v in unvisited if self.cost[current, v] < np.inf]
            )
            if allowed.size == 0:
                return None, np.inf
            probs = self._probabilities(current, allowed)
            choice = np.random.choice(len(allowed), p=probs)
            nextv = allowed[choice]
            tour.append(nextv)
            unvisited.remove(nextv)
            current = nextv

        total = 0.0
        for a, b in zip(tour[:-1], tour[1:]):
            total += self.cost[a, b]
        return tour, total

    def run(self):
        for _ in range(self.n_iter):
            ants = []
            for _ in range(self.n_ants):
                tour, total = self._ant_walk()
                if tour is not None:
                    ants.append((tour, total))
                    if total < self.best_cost:
                        self.best_cost = total
                        self.best_sol = tour

            # evaporación
            self.tau *= (1.0 - self.rho)

            # depósito de feromona
            for tour, total in ants:
                deposit = self.q / (total + 1e-9)
                for a, b in zip(tour[:-1], tour[1:]):
                    self.tau[a, b] += deposit
                    self.tau[b, a] += deposit

        return self.best_sol, self.best_cost


# =========================================================
# MAPAS FOLIUM
# =========================================================

def crear_mapa_dibujable(latitud, longitud):
    m = folium.Map(location=[latitud, longitud], zoom_start=13)
    Draw(export=False).add_to(m)
    return m


def show_route(points, obstacles, best_tour, path_exists):
    m = folium.Map(location=points[0], zoom_start=14)

    # puntos objetivo
    for i, p in enumerate(points):
        folium.Marker(p, popup=f"Punto {i}").add_to(m)

    # obstáculos
    if obstacles:
        from shapely.geometry import mapping
        if obstacles.geom_type == "Polygon":
            folium.GeoJson(
                mapping(obstacles),
                style_function=lambda x: {
                    "fillColor": "red",
                    "color": "red",
                    "fillOpacity": 0.4,
                },
            ).add_to(m)
        elif obstacles.geom_type == "MultiPolygon":
            for poly in obstacles.geoms:
                folium.GeoJson(
                    mapping(poly),
                    style_function=lambda x: {
                        "fillColor": "red",
                        "color": "red",
                        "fillOpacity": 0.4,
                    },
                ).add_to(m)

    # ruta óptima
    route_coords = []
    for a, b in zip(best_tour[:-1], best_tour[1:]):
        seg = path_exists[a][b]
        if seg:
            if not route_coords:
                route_coords.extend(seg)
            else:
                route_coords.extend(seg[1:])

    if route_coords:
        folium.PolyLine(route_coords, weight=3).add_to(m)

    return m


# =========================================================
# APP STREAMLIT
# =========================================================

def main():
    st.set_page_config(page_title="Generador de rutas óptimas", layout="wide")

    st.title("– Generación de rutas óptimas para UAV (Eiger)")

    with st.sidebar:
        st.header("Configuración inicial")
        latitud = st.number_input(
            "Latitud (punto de referencia)", value=19.051388888889, format="%.9f"
        )
        longitud = st.number_input(
            "Longitud (punto de referencia)", value=-98.217777777778, format="%.9f"
        )

        if st.button("Consultar clima y GO/NO-GO"):
            try:
                weather = get_weather(latitud, longitud)
                st.session_state["weather"] = weather
            except Exception as e:
                st.error(f"Error al consultar clima: {e}")

        st.markdown("---")
        st.header("Importar GeoJSON (opcional)")
        uploaded_geojson = st.file_uploader(
            "Sube un archivo GeoJSON con puntos y polígonos (si no quieres dibujar en el mapa)",
            type=["geojson", "json"],
        )

    # Mostrar resultados de clima / GO-NO-GO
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
    st.subheader("Dibujo de puntos y zonas de no vuelo")

    col_map, col_run = st.columns([2, 1])

    with col_map:
        mapa = crear_mapa_dibujable(latitud, longitud)
        map_data = st_folium(mapa, width=800, height=500, key="mapa_dibujable")

        drawings = []  # Inicializamos vacío por defecto
        
        # CORRECCIÓN: Verificamos si map_data existe
        if map_data:
            drawings = map_data.get("all_drawings") or []
            if not drawings:
                last = map_data.get("last_active_drawing")
                if last:
                    drawings = [last]

        if drawings:
            st.info(f"Geométricas dibujadas detectadas: {len(drawings)}")
        else:
            st.info("Dibuja puntos y polígonos...")
            
    with col_run:
        st.markdown("### Parámetros ACO")
        n_ants = st.slider("Número de hormigas", 5, 200, 50, step=5)
        n_iter = st.slider("Iteraciones", 50, 1000, 300, step=50)
        alpha = st.slider("α (feromona)", 0.1, 5.0, 1.0, step=0.1)
        beta = st.slider("β (heurística)", 0.1, 5.0, 2.0, step=0.1)
        rho = st.slider("ρ (evaporación)", 0.1, 0.9, 0.5, step=0.05)
        q = st.slider("Q (cantidad feromona)", 0.1, 5.0, 1.0, step=0.1)

        use_uploaded = st.checkbox(
            "Usar archivo GeoJSON subido en lugar de lo dibujado", value=False
        )

# --- PARTE CORREGIDA EN TU MENÚ LATERAL O COLUMNA DERECHA ---

        # 1. Botón solo para CALCULAR y GUARDAR
        if st.button("Calcular ruta óptima"):
            try:
                # Procesar entradas
                if use_uploaded and uploaded_geojson is not None:
                    points, obstacles = procesar_geojson_archivo(uploaded_geojson)
                else:
                    points, obstacles = procesar_dibujos(drawings)

                # Validaciones
                if not points or len(points) < 2:
                    st.warning("Se necesitan al menos 2 puntos (marcadores) para planificar.")
                else:
                    # Construir matriz
                    cost_mat, path_exists = build_cost_matrix(points, obstacles)
                    
                    # Chequeo de visibilidad (opcional, advertencia)
                    if np.isinf(cost_mat).all(axis=1).any():
                        st.warning("Algunos puntos están aislados por obstáculos.")

                    # Ejecutar ACO
                    aco = ACO(cost_mat, n_ants=n_ants, n_iter=n_iter, alpha=alpha, beta=beta, rho=rho, q=q)
                    best, best_cost = aco.run()

                    # --- AQUÍ ESTÁ EL TRUCO: GUARDAR EN SESSION STATE ---
                    if best is None:
                        st.error("No se encontró ruta válida (bloqueo total).")
                        st.session_state["resultado_ruta"] = None
                    else:
                        # Guardamos todo lo necesario para pintar el mapa después
                        st.session_state["resultado_ruta"] = {
                            "best": best,
                            "best_cost": best_cost,
                            "points": points,
                            "obstacles": obstacles,
                            "path_exists": path_exists
                        }
                        st.success("¡Cálculo exitoso! (Se guardó en memoria)")

            except Exception as e:
                st.error(f"Error al calcular: {e}")

    # --- FUERA DEL IF DEL BOTÓN Y FUERA DE LA COLUMNA (para que se vea en grande) ---
    
    # 2. Verificar si hay algo en memoria y MOSTRARLO
    if "resultado_ruta" in st.session_state and st.session_state["resultado_ruta"] is not None:
        res = st.session_state["resultado_ruta"]
        
        st.divider()  # Una línea divisoria visual
        st.subheader(f"✅ Ruta Generada (Costo: {res['best_cost']:.1f} m)")
        
        # Mostrar el mapa de resultado
        # Nota: Asegúrate de pasar los argumentos correctos a tu función show_route
        m_ruta = show_route(res["points"], res["obstacles"], res["best"], res["path_exists"])
        st_folium(m_ruta, width=800, height=500, key="mapa_resultado_final")
        
        st.write(f"Orden de visita: {res['best']}")

           

if __name__ == "__main__":
    main()
