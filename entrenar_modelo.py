import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib # Para guardar el modelo
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Cargar datos
df = pd.read_csv("dataset_eiger_v1.csv")

# 2. Separar X (Features) e y (Target)
X = df[["distancia_km", "payload_kg","viento_ms", "temp_c", "lluvia"]]
y = df["bateria_consumida"]

# 3. Split (80% entrenar, 20% validar)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar
print("Entrenando modelo...")
model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluar
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"✅ Entrenamiento completado.")
print(f"   Error promedio (MAE): {mae:.2f} % de batería")
print(f"   Precisión (R2): {r2:.4f} (1.0 es perfecto)")

test_case = [[50, 3.0, 6.0, 10.0, 0]] 
resultado = model.predict(test_case)[0]
print(f"   Input: 50km, 3kg, Viento 6, 10°C, Sin Lluvia")
print(f"   Predicción IA: {resultado:.2f}% Batería")

# 6. Guardar el cerebro en un archivo
joblib.dump(model, "modelo_uav_bateria.joblib")
print("💾 Modelo guardado como 'modelo_uav_bateria.joblib'")



# ==========================================
# 7. VISUALIZACIÓN: REALIDAD VS PREDICCIÓN
# ==========================================

plt.figure(figsize=(10, 6))

# a) Dibujar los puntos (Dispersión)
# Eje X = Realidad, Eje Y = Predicción
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='#2c3e50', edgecolor='w', s=70)

# b) Dibujar la línea de perfección (Diagonal)
# Si un punto cae en esta línea roja, la predicción fue EXACTA.
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], color='#e74c3c', linestyle='--', lw=2, label='Predicción Perfecta (Ideal)')

# c) Decoración académica
plt.title(f'Validación del Modelo Random Forest (R2 = {r2:.4f})', fontsize=14, fontweight='bold')
plt.xlabel('Consumo Real de Batería (%)', fontsize=12)
plt.ylabel('Predicción de la IA (%)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

# Guardar la imagen en alta calidad para la tesis
plt.savefig("grafica_realidad_vs_prediccion.png", dpi=300, bbox_inches='tight')
print("📊 Gráfica guardada como 'grafica_realidad_vs_prediccion.png'")

plt.show()