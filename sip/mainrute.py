"""
Malditasea, Programa para la generacion de rutas óptimas
"""

import folium
from folium.plugins import Draw
import folium
from shapely.geometry import mapping
import matplotlib.pyplot as plt 
import json
from shapely.geometry import shape, Point, LineString
from shapely.ops import unary_union
import networkx as nx
import math
import random
import numpy as np
import requests

def MapaDibujable(latitud, longitud):
    m = folium.Map(location=[latitud, longitud], zoom_start=13)
    # Activar plugin de dibujo
    Draw(export=True).add_to(m)
    print("")
    m.save("mapa_dibujablePrueba.html")
    weather = get_weather(latitud, longitud)
    print("Datos meteorológicos:", weather)

    # Llamada correcta
    estado, razones = eiger_go_nogo(
        temp=weather["temp"],
        wind=weather["wind_speed"],
        gust=weather["wind_speed"] + 3,  # Suponiendo ráfaga
        rain=weather["precip"],
        snowfall=weather["snowfall"],
        altitude=weather["altitude"]
    )

    print("\nEstado:", estado)
    print("Razones:")
    for r in razones:
        print("-", r)
    """
    print("Las condiciones climaticas de esa locacion son: ")
    print(weather)
    print("")
    print("Mapa dibujable generado. Abre 'mapa_dibujable.html' para seleccionar puntos.")
    print("Después de seleccionar los puntos, exporta los datos y úsalos para generar la ruta óptima.")
    """

def get_weather(lat, lon):
    """Obtiene datos meteorológicos actuales y elevación desde Open-Meteo."""
    # 1) Forecast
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

def show_route(points, obstacles, best_tour, path_exists):
    # centro del mapa en el primer punto
    m = folium.Map(location=points[0], zoom_start=14)

    # puntos objetivo
    for i, p in enumerate(points):
        folium.Marker(p, popup=f"Punto {i}").add_to(m)

    # obstáculos
    if obstacles:
        if obstacles.geom_type == 'Polygon':
            folium.GeoJson(mapping(obstacles), style_function=lambda x: {
                'fillColor': 'red',
                'color': 'red',
                'fillOpacity': 0.4
            }).add_to(m)
        elif obstacles.geom_type == 'MultiPolygon':
            for poly in obstacles.geoms:
                folium.GeoJson(mapping(poly), style_function=lambda x: {
                    'fillColor': 'red',
                    'color': 'red',
                    'fillOpacity': 0.4
                }).add_to(m)

    # ruta óptima según ACO
    # ruta
    route_coords = []

    for a, b in zip(best_tour[:-1], best_tour[1:]):
        seg = path_exists[a][b]
        if seg:
            # convertir cada punto a [lat,lon]
            #seg_latlon = [(p[0], p[1]) for p in seg]

            if not route_coords:
                # primer segmento se agrega completo
                route_coords.extend(seg)
            else:
                # siguientes segmentos: NO repetir el primer punto
                route_coords.extend(seg[1:])

    folium.PolyLine(route_coords, color="blue", weight=3).add_to(m)

    return m

def eiger_go_nogo(temp, altitude, wind, gust, rain,snowfall):
    reasons = []
    #temp = 60
    
    # Reglas del EIGER (del PDF)
    if temp < 0 or temp > 40:
        reasons.append(f"Temperatura fuera de rango (0–40°C): {temp}°C")

    if altitude > 3000:
        reasons.append(f"Altitud excede límite operativo (3000 m): {altitude} m")

    if wind > 12:
        reasons.append(f"Viento excede límite VTOL (12 m/s): {wind} m/s")

    if gust > 15:
        reasons.append(f"Ráfagas exceden límite ala fija (15 m/s): {gust} m/s")

    if rain > 1:
        reasons.append(f"Precipitación fuerte detectada: {rain} mm/h")

    if snowfall > 0:
        reasons.append(f"Nevada detectada: {snowfall} cm/h")

    if reasons:
        return "NO-GO", reasons
    else:
        return "GO", ["Todas las condiciones dentro de límites"]

def procesar_geojson(path):
    with open(path,'r',encoding='utf-8') as f:
        js = json.load(f)
    points = []
    polygons = []
    for feat in js.get('features',[]):
        geom = feat.get('geometry')
        if not geom: continue
        g = shape(geom)
        if g.geom_type == 'Point':
            points.append((g.y, g.x))  # lat, lon
        elif g.geom_type in ('Polygon','MultiPolygon'):
            polygons.append(g)
    obstacles = unary_union(polygons) if polygons else None
    return points, obstacles

def build_cost_matrix(points, obstacles):
    n = len(points)
    cost = np.full((n,n), np.inf)
    path_exists = [[None]*n for _ in range(n)]  # opcional: guardar LineString o lista de waypoints
    for i in range(n):
        cost[i,i] = 0.0
        for j in range(i+1,n):
            if is_visible(points[i], points[j], obstacles):
                d = haversine_m(points[i], points[j])
                cost[i,j] = cost[j,i] = d
                path_exists[i][j] = [points[i], points[j]]
                path_exists[j][i] = [points[j], points[i]]
            else:
                # aquí podrías intentar buscar ruta alternativa usando un grafo de visibilidad
                cost[i,j] = cost[j,i] = np.inf
    return cost, path_exists

def is_visible(p1, p2, obstacles):
    if obstacles is None:
        return True
    line = LineString([(p1[1],p1[0]), (p2[1],p2[0])])  # shapely usa (x=lon,y=lat)
    return not line.intersects(obstacles)

def haversine_m(p1, p2):
    R=6371000.0
    lat1,lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2,lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat = lat2-lat1
    dlon = lon2-lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2*R*math.asin(math.sqrt(a))

class ACO:
    def __init__(self, cost_matrix, n_ants=20, n_iter=200, alpha=1.0, beta=2.0, rho=0.5, q=1.0):
        self.cost = cost_matrix
        self.n = cost_matrix.shape[0]
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho  # evaporación
        self.q = q      # cantidad de feromona depositada
        # inicializar feromonas evitando ceros
        self.tau = np.ones((self.n, self.n))
        # heurística = 1/d donde d = inf -> heurística 0
        self.eta = np.zeros_like(self.cost)
        finite = self.cost < np.inf
        self.eta[finite] = 1.0 / (self.cost[finite] + 1e-9)
        self.best_sol = None
        self.best_cost = float('inf')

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

    def _ant_walk(self, start=0):
        if start is None:
            start = random.randrange(self.n)
        tour = [start]
        unvisited = set(range(self.n))
        unvisited.remove(start)
        current = start
        while unvisited:
            allowed = np.array([v for v in unvisited if self.cost[current,v] < np.inf])
            if allowed.size == 0:
                return None, np.inf  # ruta inválida
            probs = self._probabilities(current, allowed)
            choice = np.random.choice(len(allowed), p=probs)
            nextv = allowed[choice]
            tour.append(nextv)
            unvisited.remove(nextv)
            current = nextv
        total = 0.0
        for a,b in zip(tour[:-1], tour[1:]):
            total += self.cost[a,b]
        return tour, total

    def run(self):
        for it in range(self.n_iter):
            ants = []
            for _ in range(self.n_ants):
                tour, total = self._ant_walk()
                if tour is not None:
                    ants.append((tour, total))
                    if total < self.best_cost:
                        self.best_cost = total
                        self.best_sol = tour
            # evaporar
            self.tau *= (1.0 - self.rho)
            # depositar feromona
            for tour, total in ants:
                deposit = self.q / (total + 1e-9)
                for a,b in zip(tour[:-1], tour[1:]):
                    self.tau[a,b] += deposit
                    self.tau[b,a] += deposit
        return self.best_sol, self.best_cost


# ===========================Menu de inicio==============================

print("Welcome to Malditasea - Optimal Route Generator")
print("UAV USADO: Eiger - Rigitech")
print("")
print("")
print("Instrucciones para generar rutas óptimas:")
print("Seleccionar las coordenadas actuales donde se hará la mision")
print("Seleccionar las coordenadas de destino")
print("Seleccionar las zonas de no vuelo (restricciones)")
print("")
print("")
start = (input("Presiona Y para iniciar: "))

if start.lower() == 'y':
    latitud = 19.4326 #float(input("Ingresa la latitud: "))
    longitud = -99.1332 #float(input("Ingresa la longitud: "))
    MapaDibujable(latitud, longitud)
    print("")
    print("")
    star= (input("Presiona Y una vez que hayas exportado los datos del mapa_dibujablePrueba.html: "))
    if star.lower() == 'y':
        #work so hard
        points, obstacles = procesar_geojson('dataMorelia.geojson')
        cost_mat, path_exists = build_cost_matrix(points, obstacles)

        # Verificar si todos los puntos son accesibles
        if np.isinf(cost_mat).all(axis=1).any():
            print("Advertencia: algunos puntos no son visibles desde ningún otro punto. Considera construir un grafo de visibilidad más rico.")
        aco = ACO(cost_mat, n_ants=50, n_iter=300)
        best, best_cost = aco.run()

        m = show_route(points, obstacles, best, path_exists)
        m.save("Rutafinaldef.html")
        print("Mejor orden:", best)
        print("Costo:", best_cost)




