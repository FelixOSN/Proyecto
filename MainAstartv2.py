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
    layer_grid_blocked = folium.FeatureGroup(name="Grid: Bloqueado", show=True)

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
                if nx * ny < 10000: 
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