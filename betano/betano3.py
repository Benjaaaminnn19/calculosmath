import pandas as pd
import numpy as np
import os
from scipy.stats import poisson
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# UTILIDADES
# ==========================================
def normalizar(nombre):
    return (
        nombre.lower()
        .replace(" ", "")
        .replace("á","a").replace("é","e")
        .replace("í","i").replace("ó","o").replace("ú","u")
    )

# ==========================================
# CARGA CHAMPIONS DESDE CSV
# ==========================================
def cargar_champions_csv():
    archivo = "champions-league-2025-UTC.csv"

    if not os.path.exists(archivo):
        print("❌ No se encontró el CSV de Champions.")
        return None

    df = pd.read_csv(archivo)

    # Eliminar partidos sin resultado
    df = df.dropna(subset=['Result'])

    df['Result'] = df['Result'].astype(str).str.replace(" ", "")
    goles = df['Result'].str.split("-", expand=True)

    df['FTHG'] = pd.to_numeric(goles[0], errors='coerce')
    df['FTAG'] = pd.to_numeric(goles[1], errors='coerce')
    df = df.dropna(subset=['FTHG', 'FTAG'])

    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)

    df['HomeTeam'] = df['Home Team']
    df['AwayTeam'] = df['Away Team']

    df['HomeTeam_Clean'] = df['HomeTeam'].apply(normalizar)
    df['AwayTeam_Clean'] = df['AwayTeam'].apply(normalizar)

    df['Total_Goles'] = df['FTHG'] + df['FTAG']

    return df

# ==========================================
# HISTORIAL INDIVIDUAL DE EQUIPO
# ==========================================
def get_team_stats(df, team):
    team_clean = normalizar(team)

    partidos = df[
        (df['HomeTeam_Clean'] == team_clean) |
        (df['AwayTeam_Clean'] == team_clean)
    ]

    if partidos.empty:
        return None

    goles_favor = []
    goles_contra = []

    for _, r in partidos.iterrows():
        if r['HomeTeam_Clean'] == team_clean:
            goles_favor.append(r['FTHG'])
            goles_contra.append(r['FTAG'])
        else:
            goles_favor.append(r['FTAG'])
            goles_contra.append(r['FTHG'])

    return {
        "gf": np.mean(goles_favor),
        "gc": np.mean(goles_contra)
    }

# ==========================================
# MAIN
# ==========================================
print("\n" + "="*50)
print("🤖 AI BETTING PARTNER V8.2".center(50))
print("="*50)
print("1. 🇪🇸 La Liga")
print("2. 🏴 Premier League")
print("3. 🇮🇹 Serie A")
print("4. 🏆 Champions League (CSV)")
print("="*50)

opcion = input("Selecciona una opción (1-4): ")

if opcion != "4":
    print("⚠️ Esta versión solo incluye Champions League.")
    exit()

df = cargar_champions_csv()
if df is None:
    exit()

print("⚙️ Entrenando modelo Champions (goles)...")

X = df[['FTHG', 'FTAG']]
y = df['Total_Goles']

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

local = input("\nEquipo Local: ")
visitante = input("Equipo Visitante: ")

stats_l = get_team_stats(df, local)
stats_v = get_team_stats(df, visitante)

if not stats_l or not stats_v:
    print("❌ No hay suficientes datos históricos para uno de los equipos.")
    exit()

# Simulación
goles_esperados = stats_l['gf'] + stats_v['gc']
prob_mas_15 = (1 - poisson.cdf(1, goles_esperados)) * 100
prob_mas_25 = (1 - poisson.cdf(2, goles_esperados)) * 100

print("\n" + "="*50)
print(f"📊 PROYECCIÓN CHAMPIONS".center(50))
print("="*50)
print(f"🏟️ Partido: {local.upper()} vs {visitante.upper()}")
print(f"⚽ Goles esperados: {round(goles_esperados, 2)}")
print(f"🔥 Probabilidad +1.5 goles: {round(prob_mas_15, 1)}%")
print(f"🔥 Probabilidad +2.5 goles: {round(prob_mas_25, 1)}%")
print("⚠️ Análisis basado en historial, NO en partido en vivo")
print("="*50)
