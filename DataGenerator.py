import pandas as pd
import numpy as np

# ==========================================
# PARÁMETROS FÍSICOS DEL EIGER (RIGITECH)
# Fuente: EIGER Data Sheet
# ==========================================

# 1. BATERÍA [Fuente: Pag 2]
VOLTAJE_NOMINAL = 44.4      # 12S LiPo (3.7V * 12)
CAPACIDAD_AH = 22.0         # 22,000 mAh
ENERGIA_TOTAL_WH = VOLTAJE_NOMINAL * CAPACIDAD_AH # ~976.8 Wh

# 2. VELOCIDADES [Fuente: Pag 2]
VELOCIDAD_CRUCERO_MS = 29.0 # 29 m/s
VELOCIDAD_CRUCERO_KMH = VELOCIDAD_CRUCERO_MS * 3.6 # ~104.4 km/h

# 3. LÍMITES [Fuente: Pag 2]
VIENTO_MAX_OPERATIVO = 15.0 # m/s (Fixed wing limit)
TEMP_MIN_OP = 0.0           # °C
TEMP_MAX_OP = 40.0          # °C

def calcular_consumo_base_watts(payload_kg):
    base_watts_0kg = 1028.0
    factor_carga = 85.6 # Watts extra por cada kg de carga
    
    return base_watts_0kg + (factor_carga * payload_kg)

def simular_mision_eiger(n_muestras=5000):
    np.random.seed(42) # Semilla para reproducibilidad
    data = []

    print(f"🚁 Generando {n_muestras} vuelos simulados para EIGER RigiTech...")
    print(f"🔋 Batería Total: {ENERGIA_TOTAL_WH:.2f} Wh")

    for _ in range(n_muestras):
        # --- 1. VARIABLES DE ENTRADA (FEATURES) ---
        
        # Distancia: El Eiger vuela hasta 100km, pero pongamos misiones variadas (5km a 110km)
        dist_km = np.random.uniform(5, 110)
        
        # Payload: 0 a 3 kg [Fuente: Pag 1]
        payload = np.random.uniform(0, 3.0)
        
        # Viento: 0 a 18 m/s (Un poco más del límite para que la IA aprenda qué pasa si excede)
        viento = np.random.uniform(0, 18.0)
        
        # Temperatura: -5 a 45 °C (Incluyendo rangos fuera de operación para entrenamiento)
        temp = np.random.uniform(-5, 45.0)

        # 0 = No llueve, 1 = Sí llueve
        # Asumimos que llueve en el 20% de los casos simulados
        lluvia = np.random.choice([0, 1], p=[0.8, 0.2])

        # --- 2. CÁLCULO FÍSICO (TARGET) ---

        # A. Tiempo de vuelo estimado (Horas)
        # El viento afecta la velocidad efectiva (Ground Speed)
        # Si viento de cara: Velocidad efectiva baja. Si viento de cola: Sube.
        # Simplificación: Asumimos un promedio de viento cruzado/cara que reduce velocidad efectiva.
        penalizacion_viento_velocidad = viento * 0.4 
        velocidad_efectiva = VELOCIDAD_CRUCERO_KMH - penalizacion_viento_velocidad
        
        # Evitar división por cero o velocidades negativas irreales
        if velocidad_efectiva < 10: velocidad_efectiva = 10 
        
        tiempo_vuelo_h = dist_km / velocidad_efectiva

        # B. Potencia Requerida (Watts)
        watts_base = calcular_consumo_base_watts(payload)
        
        # Factor Aerodinámico (Drag): El consumo sube NO linealmente con el viento
        # El datasheet dice Max Wind Res 15 m/s. Cerca de ahí el consumo se dispara.
        factor_viento = 1.0 + (viento / 20.0)**2 
        
        # Factor Térmico (Eficiencia Batería):
        # Datasheet dice 0-40°C. 
        # Óptimo asumido: 20°C. Fuera de 0-40 la eficiencia cae drásticamente.
        factor_temp = 1.0
        if temp < 0:
            factor_temp += 0.02 * abs(temp) # Mucho consumo por frío (resistencia interna sube)
        elif temp > 40:
            factor_temp += 0.01 * (temp - 40) # Consumo por calor/refrigeración
        else:
            # Pequeña variación dentro del rango operativo
            factor_temp += 0.001 * abs(temp - 20)

        # [MODIFICADO] Factor Lluvia (Castigo fuerte)
        factor_lluvia = 1.0
        if lluvia == 1:
            # 20% extra de consumo.
            # Motivo: Peso del agua en superficie + mayor densidad aire húmedo + corrección estabilidad
            factor_lluvia = 1.20

        potencia_total_w = watts_base * factor_viento * factor_temp

        # C. Energía Consumida
        energia_gastada_wh = potencia_total_w * tiempo_vuelo_h
        
        # Porcentaje de batería (0-100%)
        bateria_consumida_pct = (energia_gastada_wh / ENERGIA_TOTAL_WH) * 100

        # --- 3. REGLAS DE QUIEBRE ---
        # Si hay LLUVIA y VIENTO fuerte a la vez, el riesgo se dispara exponencialmente
        if lluvia == 1 and viento > 12:
             bateria_consumida_pct += 15 # Penalización adicional por condiciones críticas combinadas

        # --- 3. REGLAS DE "QUIEBRE" (REALISMO) ---
        # Si la simulación física da >100%, es un choque/aterrizaje forzoso.
        # Pero también hay límites operativos estrictos del Datasheet.
        
        fallo_mision = False
        reasons = []

        # Regla del viento [Fuente: Pag 2 - Max Wind Resistance 15 m/s]
        if viento > 15.5: 
            # Si supera el límite de diseño, penalización masiva o fallo
            bateria_consumida_pct += 50 # Penalización por esfuerzo extremo de estabilización
        
        # Regla de Payload [Fuente: Pag 1 - Max 3kg]
        if payload > 3.0:
            bateria_consumida_pct *= 1.5

        # Añadir ruido aleatorio (sensores, ineficiencias reales)
        ruido = np.random.normal(0, 1.5)
        bateria_consumida_pct += ruido

        # Clipping final
        bateria_consumida_pct = np.clip(bateria_consumida_pct, 0, 110) # Dejamos que pase de 100 para que la IA aprenda "imposible"

        data.append({
            "distancia_km": round(dist_km, 2),
            "payload_kg": round(payload, 2), # <--- NUEVA VARIABLE IMPORTANTE
            "viento_ms": round(viento, 2),
            "temp_c": round(temp, 1),
            "lluvia": lluvia,
            "bateria_consumida": round(bateria_consumida_pct, 2)
        })

    df = pd.DataFrame(data)
    return df

# EJECUCIÓN
if __name__ == "__main__":
    df_eiger = simular_mision_eiger()
    
    # Guardar
    csv_name = "dataset_eiger_v1.csv"
    df_eiger.to_csv(csv_name, index=False)
    
    print(f"✅ Dataset generado: {csv_name}")
    print(df_eiger.head())
    print("\nEstadísticas:")
    print(df_eiger.describe())