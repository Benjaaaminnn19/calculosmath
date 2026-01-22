import pandas as pd
import numpy as np
import os
import json
from scipy.stats import poisson
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from datetime import datetime

# ==========================================
# CONFIG
# ==========================================
TRACKING_FILE = "apuestas_roi.json"
BANKROLL_INICIAL = 10000

# ==========================================
# 1. ACTUALIZACIÓN AUTOMÁTICA DE DATOS LIGA
# ==========================================
def descargar_datos():
    urls = {
        '1': 'https://www.football-data.co.uk/mmz4281/2425/SP1.csv',
        '2': 'https://www.football-data.co.uk/mmz4281/2425/E0.csv',
        '3': 'https://www.football-data.co.uk/mmz4281/2425/I1.csv'
    }
    nombres = {
        '1': 'datos_reales.csv',
        '2': 'premier.csv',
        '3': 'serie_a.csv'
    }

    print("🔄 Sincronizando bases de datos de ligas...")
    for k, url in urls.items():
        try:
            df = pd.read_csv(url)
            df.to_csv(nombres[k], index=False)
            print(f"✅ {nombres[k]} actualizado.")
        except:
            if os.path.exists(nombres[k]):
                print(f"⚠️ Usando copia local de {nombres[k]}.")

# ==========================================
# 2. SISTEMA DE TRACKING Y ROI
# ==========================================
def cargar_tracking():
    if os.path.exists(TRACKING_FILE):
        with open(TRACKING_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "bankroll_inicial": BANKROLL_INICIAL,
        "bankroll_actual": BANKROLL_INICIAL,
        "apuestas": []
    }

def guardar_tracking(data):
    with open(TRACKING_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def registrar_apuesta(partido, mercado, prob_modelo, cuota, stake_pct):
    data = cargar_tracking()
    
    stake_dinero = data["bankroll_actual"] * (stake_pct / 100)
    ev = (prob_modelo / 100 * cuota - 1) * 100
    
    apuesta = {
        "id": len(data["apuestas"]) + 1,
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "partido": partido,
        "mercado": mercado,
        "cuota": cuota,
        "prob_modelo": prob_modelo,
        "stake_pct": stake_pct,
        "stake_dinero": round(stake_dinero, 2),
        "ev": round(ev, 2),
        "resultado": "PENDIENTE",
        "ganancia": 0
    }
    
    data["apuestas"].append(apuesta)
    guardar_tracking(data)
    
    print(f"\n✅ Apuesta registrada (ID: {apuesta['id']})")
    print(f"💰 Stake: ${stake_dinero:.2f} ({stake_pct}%)")
    print(f"📊 EV: {ev:+.2f}%")
    print(f"🎯 Si gana: +${stake_dinero * (cuota - 1):.2f}")

def cerrar_apuesta(apuesta_id, ganada):
    data = cargar_tracking()
    
    for apuesta in data["apuestas"]:
        if apuesta["id"] == apuesta_id and apuesta["resultado"] == "PENDIENTE":
            if ganada:
                ganancia = apuesta["stake_dinero"] * (apuesta["cuota"] - 1)
                apuesta["resultado"] = "GANADA"
                apuesta["ganancia"] = round(ganancia, 2)
                data["bankroll_actual"] += ganancia
            else:
                apuesta["resultado"] = "PERDIDA"
                apuesta["ganancia"] = -apuesta["stake_dinero"]
                data["bankroll_actual"] -= apuesta["stake_dinero"]
            
            guardar_tracking(data)
            
            print(f"\n{'🎉' if ganada else '😞'} Apuesta #{apuesta_id}: {apuesta['resultado']}")
            print(f"💵 Resultado: ${apuesta['ganancia']:+.2f}")
            print(f"💰 Bankroll: ${data['bankroll_actual']:.2f}")
            return
    
    print(f"❌ Apuesta #{apuesta_id} no encontrada")

def calcular_roi():
    data = cargar_tracking()
    cerradas = [a for a in data["apuestas"] if a["resultado"] != "PENDIENTE"]
    
    if not cerradas:
        print("\n❌ No hay apuestas cerradas para calcular ROI")
        return
    
    total_apostado = sum(a["stake_dinero"] for a in cerradas)
    ganancia_total = sum(a["ganancia"] for a in cerradas)
    
    roi = (ganancia_total / total_apostado * 100) if total_apostado > 0 else 0
    yield_value = roi  # En apuestas, ROI y Yield son equivalentes
    
    ganadas = [a for a in cerradas if a["resultado"] == "GANADA"]
    perdidas = [a for a in cerradas if a["resultado"] == "PERDIDA"]
    
    print("\n" + "="*70)
    print("📊 ANÁLISIS DE ROI / YIELD")
    print("="*70)
    
    print(f"\n💰 BANKROLL")
    print(f"   Inicial: ${data['bankroll_inicial']:,.2f}")
    print(f"   Actual: ${data['bankroll_actual']:,.2f}")
    print(f"   Cambio: ${data['bankroll_actual'] - data['bankroll_inicial']:+,.2f}")
    print(f"   Rendimiento: {(data['bankroll_actual']/data['bankroll_inicial'] - 1)*100:+.2f}%")
    
    print(f"\n📈 MÉTRICAS DE RENDIMIENTO")
    print(f"   Total apostado: ${total_apostado:,.2f}")
    print(f"   Ganancia neta: ${ganancia_total:+,.2f}")
    print(f"   ROI: {roi:+.2f}%")
    print(f"   Yield: {yield_value:+.2f}%")
    
    print(f"\n🎯 ESTADÍSTICAS")
    print(f"   Apuestas totales: {len(cerradas)}")
    print(f"   Ganadas: {len(ganadas)} ({len(ganadas)/len(cerradas)*100:.1f}%)")
    print(f"   Perdidas: {len(perdidas)} ({len(perdidas)/len(cerradas)*100:.1f}%)")
    
    if ganadas:
        print(f"\n✅ APUESTAS GANADORAS")
        print(f"   Cuota promedio: {sum(a['cuota'] for a in ganadas) / len(ganadas):.2f}")
        print(f"   Ganancia promedio: ${sum(a['ganancia'] for a in ganadas) / len(ganadas):.2f}")
        print(f"   Ganancia total: ${sum(a['ganancia'] for a in ganadas):,.2f}")
    
    if perdidas:
        print(f"\n❌ APUESTAS PERDEDORAS")
        print(f"   Pérdida promedio: ${abs(sum(a['ganancia'] for a in perdidas) / len(perdidas)):.2f}")
        print(f"   Pérdida total: ${sum(a['ganancia'] for a in perdidas):,.2f}")
    
    # Por mercado
    mercados = {}
    for a in cerradas:
        merc = a['mercado']
        if merc not in mercados:
            mercados[merc] = {'ganadas': 0, 'total': 0, 'ganancia': 0}
        mercados[merc]['total'] += 1
        mercados[merc]['ganancia'] += a['ganancia']
        if a['resultado'] == 'GANADA':
            mercados[merc]['ganadas'] += 1
    
    print(f"\n📊 RENDIMIENTO POR MERCADO")
    for merc, stats in mercados.items():
        wr = stats['ganadas'] / stats['total'] * 100
        roi_merc = (stats['ganancia'] / sum(a['stake_dinero'] for a in cerradas if a['mercado'] == merc)) * 100
        print(f"   {merc}:")
        print(f"      Win Rate: {wr:.1f}% ({stats['ganadas']}/{stats['total']})")
        print(f"      ROI: {roi_merc:+.2f}%")
        print(f"      Ganancia: ${stats['ganancia']:+.2f}")
    
    print("\n" + "="*70)

def listar_pendientes():
    data = cargar_tracking()
    pendientes = [a for a in data["apuestas"] if a["resultado"] == "PENDIENTE"]
    
    if not pendientes:
        print("\n✅ No hay apuestas pendientes")
        return
    
    print("\n" + "="*70)
    print("⏳ APUESTAS PENDIENTES")
    print("="*70)
    
    for a in pendientes:
        print(f"\nID: {a['id']} | {a['fecha']}")
        print(f"   {a['partido']} - {a['mercado']}")
        print(f"   Cuota: {a['cuota']} | Stake: ${a['stake_dinero']:.2f} ({a['stake_pct']}%)")
        print(f"   Probabilidad: {a['prob_modelo']:.1f}% | EV: {a['ev']:+.2f}%")
        print(f"   Ganancia potencial: ${a['stake_dinero'] * (a['cuota'] - 1):.2f}")

# ==========================================
# 3. CARGA CHAMPIONS LEAGUE DESDE CSV
# ==========================================
def cargar_champions_csv():
    archivo = "champions-league-2025-UTC.csv"

    if not os.path.exists(archivo):
        print("❌ No se encontró champions-league-2025-UTC.csv")
        return None

    df = pd.read_csv(archivo)
    
    # Filtrar solo partidos jugados
    df = df[df['Result'].notna()].copy()

    goles = df['Result'].str.split('-', expand=True)
    df['FTHG'] = pd.to_numeric(goles[0], errors='coerce').astype(int)
    df['FTAG'] = pd.to_numeric(goles[1], errors='coerce').astype(int)

    df['HomeTeam'] = df['Home Team'].str.strip()
    df['AwayTeam'] = df['Away Team'].str.strip()

    df['FTR'] = np.where(
        df['FTHG'] > df['FTAG'], 'H',
        np.where(df['FTHG'] < df['FTAG'], 'A', 'D')
    )

    df['Total_Goles'] = df['FTHG'] + df['FTAG']

    return df

# ==========================================
# 4. MENÚ DE TRACKING
# ==========================================
def menu_tracking():
    while True:
        print("\n" + "="*70)
        print("💰 GESTIÓN DE APUESTAS Y ROI")
        print("="*70)
        print("1. Ver apuestas pendientes")
        print("2. Cerrar apuesta (registrar resultado)")
        print("3. Ver ROI / Yield completo")
        print("4. Volver al menú principal")
        
        op = input("\nOpción: ").strip()
        
        if op == '1':
            listar_pendientes()
        elif op == '2':
            listar_pendientes()
            try:
                aid = int(input("\nID de apuesta: "))
                res = input("¿Ganó? (s/n): ").lower()
                cerrar_apuesta(aid, res == 's')
            except:
                print("❌ Entrada inválida")
        elif op == '3':
            calcular_roi()
        elif op == '4':
            break

# ==========================================
# 5. PREDICCIÓN CHAMPIONS
# ==========================================
def predecir_champions():
    df = cargar_champions_csv()
    if df is None:
        return

    print(f"\n✅ Partidos de Champions cargados: {len(df)}")
    
    equipos = sorted(set(df['HomeTeam'].tolist() + df['AwayTeam'].tolist()))
    print(f"\n📋 EQUIPOS DISPONIBLES ({len(equipos)}):")
    print("="*60)
    for i, eq in enumerate(equipos, 1):
        print(f"  {i:2}. {eq}")
    
    print("\n" + "="*60)
    local = input("Equipo Local: ").strip()
    vis = input("Equipo Visitante: ").strip()

    hist = df[
        ((df['HomeTeam'].str.lower() == local.lower()) & (df['AwayTeam'].str.lower() == vis.lower())) |
        ((df['HomeTeam'].str.lower() == vis.lower()) & (df['AwayTeam'].str.lower() == local.lower()))
    ]

    if hist.empty:
        print("❌ No hay historial entre esos equipos en Champions.")
        return

    avg_home = hist['FTHG'].mean()
    avg_away = hist['FTAG'].mean()
    total_avg = avg_home + avg_away

    p_g15 = (1 - poisson.cdf(1, total_avg)) * 100
    p_g25 = (1 - poisson.cdf(2, total_avg)) * 100

    print("\n" + "="*60)
    print("🏆 CHAMPIONS LEAGUE — PREDICCIÓN")
    print("="*60)
    print(f"\n⚔️  {local.upper()} vs {vis.upper()}")
    print(f"\n⚽ Goles esperados: {total_avg:.2f}")
    print(f"🔥 Probabilidad Over 1.5 goles: {p_g15:.1f}%")
    print(f"🔥 Probabilidad Over 2.5 goles: {p_g25:.1f}%")
    
    # Opción de registrar apuesta
    reg = input("\n¿Registrar apuesta? (s/n): ").lower()
    if reg == 's':
        print("\n📝 REGISTRAR APUESTA")
        mercado = input("Mercado (ej: Over 2.5): ")
        prob = float(input("Probabilidad del modelo (%): "))
        cuota = float(input("Cuota: "))
        stake = float(input("Stake (% bankroll): "))
        
        registrar_apuesta(f"{local} vs {vis}", mercado, prob, cuota, stake)

# ==========================================
# 6. PREDICCIÓN LIGAS
# ==========================================
def predecir_liga(opcion):
    archivo = (
        'datos_reales.csv' if opcion == '1'
        else 'premier.csv' if opcion == '2'
        else 'serie_a.csv'
    )
    
    liga = (
        "La Liga (España)" if opcion == '1'
        else "Premier League (Inglaterra)" if opcion == '2'
        else "Serie A (Italia)"
    )

    if not os.path.exists(archivo):
        print(f"❌ Archivo {archivo} no encontrado.")
        return

    df = pd.read_csv(archivo)
    df.columns = df.columns.str.strip()

    df['HomeTeam_Clean'] = df['HomeTeam'].str.lower().str.strip()
    df['AwayTeam_Clean'] = df['AwayTeam'].str.lower().str.strip()

    df['Total_Goles'] = df['FTHG'] + df['FTAG']
    df['Total_Corners'] = df['HC'] + df['AC']
    df['Total_Tarjetas'] = df['HY'] + df['AY']
    df['Res_Num'] = df['FTR'].map({'H': 1, 'D': 0, 'A': 2})

    X = df[['HS', 'AS', 'HST', 'AST']].fillna(0)

    print("⚙️ Entrenando modelos IA...")

    model_goles = RandomForestRegressor(n_estimators=120, random_state=42).fit(X, df['Total_Goles'])
    model_corners = RandomForestRegressor(n_estimators=120, random_state=42).fit(X, df['Total_Corners'])
    model_tarjetas = RandomForestRegressor(n_estimators=120, random_state=42).fit(X, df['Total_Tarjetas'])
    
    equipos = sorted(set(df['HomeTeam_Clean'].tolist()))
    print(f"\n📋 EQUIPOS DISPONIBLES EN {liga.upper()} ({len(equipos)}):")
    print("="*60)
    for i, eq in enumerate(equipos, 1):
        print(f"  {i:2}. {eq.title()}")

    print("\n" + "="*60)
    local = input("Equipo Local: ").lower().strip()
    vis = input("Equipo Visitante: ").lower().strip()

    def get_stats(team):
        s = df[(df['HomeTeam_Clean'] == team) | (df['AwayTeam_Clean'] == team)]
        if s.empty:
            return None
        return {
            'HS': s['HS'].mean(),
            'AS': s['AS'].mean(),
            'HST': s['HST'].mean(),
            'AST': s['AST'].mean()
        }

    s_l, s_v = get_stats(local), get_stats(vis)

    if not s_l or not s_v:
        print("❌ Equipo no encontrado.")
        return

    inp = pd.DataFrame([[s_l['HS'], s_v['AS'], s_l['HST'], s_v['AST']]],
                       columns=['HS', 'AS', 'HST', 'AST'])

    p_g = model_goles.predict(inp)[0]
    p_c = model_corners.predict(inp)[0]
    p_t = model_tarjetas.predict(inp)[0]

    p_g15 = (1 - poisson.cdf(1, p_g)) * 100
    p_g25 = (1 - poisson.cdf(2, p_g)) * 100
    p_c85 = (1 - poisson.cdf(8, p_c)) * 100
    p_c95 = (1 - poisson.cdf(9, p_c)) * 100

    print("\n" + "="*60)
    print(f"📊 PROYECCIÓN: {local.upper()} vs {vis.upper()}")
    print("="*60)
    print(f"\n⚽ Goles esperados: {p_g:.2f}")
    print(f"   • Over 1.5 goles: {p_g15:.1f}%")
    print(f"   • Over 2.5 goles: {p_g25:.1f}%")
    print(f"\n⛳ Córners esperados: {p_c:.2f}")
    print(f"   • Over 8.5 córners: {p_c85:.1f}%")
    print(f"   • Over 9.5 córners: {p_c95:.1f}%")
    print(f"\n🟨 Tarjetas esperadas: {p_t:.2f}")
    
    # Opción de registrar apuesta
    reg = input("\n¿Registrar apuesta? (s/n): ").lower()
    if reg == 's':
        print("\n📝 REGISTRAR APUESTA")
        mercado = input("Mercado (ej: Over 2.5, Corners 9.5): ")
        prob = float(input("Probabilidad del modelo (%): "))
        cuota = float(input("Cuota: "))
        stake = float(input("Stake (% bankroll): "))
        
        registrar_apuesta(f"{local.title()} vs {vis.title()}", mercado, prob, cuota, stake)

# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================
def main():
    descargar_datos()
    
    while True:
        print("\n" + "="*50)
        print("🤖 AI BETTING PARTNER V9.0 + ROI".center(50))
        print("="*50)
        print("1. 🇪🇸 La Liga")
        print("2. 🏴 Premier League")
        print("3. 🇮🇹 Serie A")
        print("4. 🏆 Champions League")
        print("5. 💰 Gestión de Apuestas y ROI")
        print("6. 🚪 Salir")
        print("="*50)
        
        opcion = input("\nSelecciona (1-6): ").strip()
        
        if opcion in ['1', '2', '3']:
            predecir_liga(opcion)
        elif opcion == '4':
            predecir_champions()
        elif opcion == '5':
            menu_tracking()
        elif opcion == '6':
            print("\n👋 ¡Hasta luego! Apuesta responsablemente.")
            break
        else:
            print("❌ Opción no válida")

if __name__ == "__main__":
    main()