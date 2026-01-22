import pandas as pd
import numpy as np
import re
from scipy.stats import poisson
from datetime import datetime

# ===============================
# CONFIG
# ===============================
CSV_FILE = "champions-league-2025-UTC.csv"
MIN_MATCHES = 3
MAX_GOALS = 7
CONF_MIN = 60
PROB_FUERTE = 60
PROB_MUY_FUERTE = 68

# Parámetros del modelo mejorado
VENTAJA_LOCAL = 0.28
PESO_RECIENTE = 0.65
PARTIDOS_RECIENTES = 5
K_FACTOR = 30
RATING_INICIAL = 1500

# ===============================
# UTILIDADES
# ===============================
def norm(t):
    return (
        str(t).strip().lower()
        .replace("á","a").replace("é","e")
        .replace("í","i").replace("ó","o")
        .replace("ú","u").replace("ñ","n")
    )

def parse_result(r):
    if pd.isna(r) or str(r).strip() == "":
        return None, None
    m = re.search(r"(\d+)\s*[-–:]\s*(\d+)", str(r))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)

# ===============================
# CARGA CSV
# ===============================
def cargar_datos():
    df = pd.read_csv(CSV_FILE)
    
    # Renombrar columnas
    df = df.rename(columns={
        "Home Team": "HomeTeam",
        "Away Team": "AwayTeam",
        "Result": "Result"
    })
    
    # Parsear resultados
    goles = df["Result"].apply(parse_result)
    df["FTHG"] = goles.apply(lambda x: x[0])
    df["FTAG"] = goles.apply(lambda x: x[1])
    
    # Normalizar nombres
    df["HomeTeam"] = df["HomeTeam"].apply(norm)
    df["AwayTeam"] = df["AwayTeam"].apply(norm)
    
    # Separar partidos jugados de futuros
    df_jugados = df.dropna(subset=["FTHG", "FTAG"]).copy()
    df_jugados["FTHG"] = df_jugados["FTHG"].astype(int)
    df_jugados["FTAG"] = df_jugados["FTAG"].astype(int)
    
    return df_jugados, df

# ===============================
# SISTEMA ELO
# ===============================
def calcular_elo_equipos(df):
    ratings = {}
    
    for idx, row in df.iterrows():
        home = row['HomeTeam']
        away = row['AwayTeam']
        
        if home not in ratings:
            ratings[home] = RATING_INICIAL
        if away not in ratings:
            ratings[away] = RATING_INICIAL
        
        diff = ratings[home] - ratings[away]
        exp_home = 1 / (1 + 10 ** (-diff / 400))
        
        if row['FTHG'] > row['FTAG']:
            result = 1
        elif row['FTHG'] < row['FTAG']:
            result = 0
        else:
            result = 0.5
        
        ratings[home] += K_FACTOR * (result - exp_home)
        ratings[away] += K_FACTOR * ((1 - result) - (1 - exp_home))
    
    return ratings

def get_rating(ratings, team):
    return ratings.get(team, RATING_INICIAL)

# ===============================
# STATS MEJORADAS
# ===============================
def stats_avanzadas(df, team, home=True, recientes_only=False):
    if home:
        d = df[df.HomeTeam == team]
        if recientes_only and len(d) > PARTIDOS_RECIENTES:
            d = d.tail(PARTIDOS_RECIENTES)
        
        if len(d) == 0:
            return 0, 0, 0, 0
        
        gf_mean = d.FTHG.mean()
        gc_mean = d.FTAG.mean()
        gf_std = d.FTHG.std() if len(d) > 1 else 1.0
        
        return gf_mean, gc_mean, gf_std, len(d)
    else:
        d = df[df.AwayTeam == team]
        if recientes_only and len(d) > PARTIDOS_RECIENTES:
            d = d.tail(PARTIDOS_RECIENTES)
        
        if len(d) == 0:
            return 0, 0, 0, 0
        
        gf_mean = d.FTAG.mean()
        gc_mean = d.FTHG.mean()
        gf_std = d.FTAG.std() if len(d) > 1 else 1.0
        
        return gf_mean, gc_mean, gf_std, len(d)

# ===============================
# MODELO DIXON-COLES SIMPLIFICADO
# ===============================
def modelo_mejorado(df, home, away):
    ratings = calcular_elo_equipos(df)
    rating_h = get_rating(ratings, home)
    rating_a = get_rating(ratings, away)
    
    hf_hist, ha_hist, hf_std, hn_hist = stats_avanzadas(df, home, True, False)
    af_hist, aa_hist, af_std, an_hist = stats_avanzadas(df, away, False, False)
    
    hf_rec, ha_rec, _, hn_rec = stats_avanzadas(df, home, True, True)
    af_rec, aa_rec, _, an_rec = stats_avanzadas(df, away, False, True)
    
    if hn_hist < MIN_MATCHES or an_hist < MIN_MATCHES:
        return None, f"Historial insuficiente ({home}: {hn_hist}, {away}: {an_hist} partidos)"
    
    hf = hf_rec * PESO_RECIENTE + hf_hist * (1 - PESO_RECIENTE) if hn_rec > 0 else hf_hist
    ha = ha_rec * PESO_RECIENTE + ha_hist * (1 - PESO_RECIENTE) if hn_rec > 0 else ha_hist
    af = af_rec * PESO_RECIENTE + af_hist * (1 - PESO_RECIENTE) if an_rec > 0 else af_hist
    aa = aa_rec * PESO_RECIENTE + aa_hist * (1 - PESO_RECIENTE) if an_rec > 0 else aa_hist
    
    factor_fuerza_h = (rating_h / rating_a) ** 0.15
    factor_fuerza_a = (rating_a / rating_h) ** 0.15
    
    lh = ((hf * factor_fuerza_h + aa) / 2) * (1 + VENTAJA_LOCAL)
    la = ((af * factor_fuerza_a + ha) / 2)
    
    consistencia_h = 1 - min(hf_std / 3, 0.25)
    consistencia_a = 1 - min(af_std / 3, 0.25)
    
    mat = np.zeros((MAX_GOALS+1, MAX_GOALS+1))
    for i in range(MAX_GOALS+1):
        for j in range(MAX_GOALS+1):
            mat[i,j] = poisson.pmf(i, lh) * poisson.pmf(j, la)
    
    mat = mat / mat.sum()
    
    p1 = np.tril(mat, -1).sum()
    px = np.trace(mat)
    p2 = np.triu(mat, 1).sum()
    
    over05 = sum(mat[i,j] for i in range(MAX_GOALS+1) for j in range(MAX_GOALS+1) if i+j > 0)
    over15 = sum(mat[i,j] for i in range(MAX_GOALS+1) for j in range(MAX_GOALS+1) if i+j > 1)
    over25 = sum(mat[i,j] for i in range(MAX_GOALS+1) for j in range(MAX_GOALS+1) if i+j > 2)
    over35 = sum(mat[i,j] for i in range(MAX_GOALS+1) for j in range(MAX_GOALS+1) if i+j > 3)
    
    btts = sum(mat[i,j] for i in range(1,MAX_GOALS+1) for j in range(1,MAX_GOALS+1))
    
    confianza_base = min(100, ((hn_hist + an_hist) / 2) * 8)
    confianza_reciente = min(100, ((hn_rec + an_rec) / 2) * 15) if hn_rec > 0 and an_rec > 0 else confianza_base
    confianza_consistencia = (consistencia_h + consistencia_a) / 2 * 100
    
    conf = (confianza_base * 0.4 + confianza_reciente * 0.4 + confianza_consistencia * 0.2)
    
    return {
        "λH": lh, 
        "λA": la,
        "1": p1*100,
        "X": px*100,
        "2": p2*100,
        "Over0.5": over05*100,
        "Over1.5": over15*100,
        "Over2.5": over25*100,
        "Over3.5": over35*100,
        "BTTS": btts*100,
        "conf": conf,
        "rating_h": rating_h,
        "rating_a": rating_a,
        "partidos_h": hn_hist,
        "partidos_a": an_hist,
        "consistencia_h": consistencia_h * 100,
        "consistencia_a": consistencia_a * 100
    }, None

# ===============================
# KELLY CRITERION
# ===============================
def kelly_stake(prob_modelo, cuota):
    if cuota <= 1:
        return 0
    
    prob_implicita = 1 / cuota
    edge = prob_modelo - prob_implicita
    
    if edge <= 0:
        return 0
    
    kelly = edge / (cuota - 1)
    return min(kelly, 0.25)

# ===============================
# RECOMENDACIÓN IA MEJORADA
# ===============================
def recomendar_avanzado(r, cuotas=None):
    if r["conf"] < CONF_MIN:
        return None, f"Confianza insuficiente ({r['conf']:.1f}% < {CONF_MIN}%)"
    
    picks = []
    
    mercados = [
        ("Over 0.5 goles", r["Over0.5"], 1.08),
        ("Over 1.5 goles", r["Over1.5"], 1.50),
        ("Over 2.5 goles", r["Over2.5"], 2.00),
        ("Over 3.5 goles", r["Over3.5"], 3.50),
        ("BTTS Sí", r["BTTS"], 1.75),
        ("Victoria Local", r["1"], 2.20),
        ("Empate", r["X"], 3.50),
        ("Victoria Visitante", r["2"], 3.00),
    ]
    
    for mercado, prob, cuota_default in mercados:
        cuota = cuota_default
        if cuotas and mercado in cuotas:
            cuota = cuotas[mercado]
        
        prob_decimal = prob / 100
        ev = (prob_decimal * cuota) - 1
        
        if ev > 0.05:
            kelly = kelly_stake(prob_decimal, cuota)
            
            if prob >= PROB_FUERTE and kelly > 0:
                picks.append({
                    "mercado": mercado,
                    "prob": prob,
                    "cuota": cuota,
                    "ev": ev * 100,
                    "kelly": kelly * 100
                })
    
    if not picks:
        return None, "No se encontraron apuestas con valor positivo"
    
    picks = sorted(picks, key=lambda x: x['ev'], reverse=True)[:3]
    
    resultados = []
    for pick in picks:
        if pick['kelly'] >= 15:
            stake = "🔴 ALTO"
        elif pick['kelly'] >= 8:
            stake = "🟠 MEDIO"
        else:
            stake = "🟢 BAJO"
        
        resultados.append({
            "mercado": pick['mercado'],
            "prob": round(pick['prob'], 1),
            "cuota": round(pick['cuota'], 2),
            "ev": round(pick['ev'], 1),
            "kelly": round(pick['kelly'], 1),
            "stake": stake
        })
    
    return resultados, None

# ===============================
# BACKTESTING
# ===============================
def backtest_rolling(df, ventana_min=30):
    predicciones = []
    total_partidos = len(df)
    
    print(f"   Partidos jugados en dataset: {total_partidos}")
    print(f"   Ventana mínima de entrenamiento: {ventana_min} partidos\n")
    
    for i in range(ventana_min, total_partidos):
        df_train = df.iloc[:i]
        row = df.iloc[i]
        
        home = row['HomeTeam']
        away = row['AwayTeam']
        
        res, err = modelo_mejorado(df_train, home, away)
        
        if err:
            continue
        
        if row['FTHG'] > row['FTAG']:
            resultado = '1'
        elif row['FTHG'] < row['FTAG']:
            resultado = '2'
        else:
            resultado = 'X'
        
        total_goles = row['FTHG'] + row['FTAG']
        btts_real = row['FTHG'] > 0 and row['FTAG'] > 0
        
        pred_resultado_correcta = (
            (resultado == '1' and res['1'] > max(res['X'], res['2'])) or
            (resultado == 'X' and res['X'] > max(res['1'], res['2'])) or
            (resultado == '2' and res['2'] > max(res['1'], res['X']))
        )
        
        predicciones.append({
            'partido': f"{home} vs {away}",
            'pred_1': res['1'],
            'pred_x': res['X'],
            'pred_2': res['2'],
            'pred_over15': res['Over1.5'],
            'pred_over25': res['Over2.5'],
            'pred_over35': res['Over3.5'],
            'pred_btts': res['BTTS'],
            'resultado': resultado,
            'total_goles': total_goles,
            'btts_real': btts_real,
            'confianza': res['conf'],
            'goles_reales': f"{int(row['FTHG'])}-{int(row['FTAG'])}",
            'pred_resultado_ok': pred_resultado_correcta,
            'lambda_h': res['λH'],
            'lambda_a': res['λA']
        })
    
    return predicciones

def analizar_backtest(predicciones, umbral_prob=60):
    if not predicciones:
        return None
    
    print(f"\n{'='*70}")
    print("📊 ANÁLISIS COMPLETO DEL BACKTEST")
    print(f"{'='*70}")
    
    print(f"\n📈 DATOS GENERALES")
    print(f"   Total predicciones analizadas: {len(predicciones)}")
    print(f"   Confianza promedio: {sum(p['confianza'] for p in predicciones) / len(predicciones):.1f}%")
    
    pred_1x2_correctas = sum(1 for p in predicciones if p['pred_resultado_ok'])
    print(f"\n⚽ PREDICCIÓN DE RESULTADOS (1X2)")
    print(f"   Precisión general: {pred_1x2_correctas}/{len(predicciones)} ({pred_1x2_correctas/len(predicciones)*100:.1f}%)")
    
    picks_over25 = [p for p in predicciones if p['pred_over25'] >= umbral_prob]
    if picks_over25:
        aciertos_over25 = sum(1 for p in picks_over25 if p['total_goles'] > 2)
        print(f"\n📊 OVER 2.5 (solo picks con ≥{umbral_prob}% confianza)")
        print(f"   Predicciones realizadas: {len(picks_over25)}")
        print(f"   Aciertos: {aciertos_over25}/{len(picks_over25)} ({aciertos_over25/len(picks_over25)*100:.1f}%)")
        print(f"   Probabilidad promedio del modelo: {sum(p['pred_over25'] for p in picks_over25) / len(picks_over25):.1f}%")
    else:
        aciertos_over25 = 0
    
    picks_over15 = [p for p in predicciones if p['pred_over15'] >= umbral_prob]
    if picks_over15:
        aciertos_over15 = sum(1 for p in picks_over15 if p['total_goles'] > 1)
        print(f"\n📊 OVER 1.5 (solo picks con ≥{umbral_prob}% confianza)")
        print(f"   Predicciones realizadas: {len(picks_over15)}")
        print(f"   Aciertos: {aciertos_over15}/{len(picks_over15)} ({aciertos_over15/len(picks_over15)*100:.1f}%)")
    else:
        aciertos_over15 = 0
    
    picks_btts = [p for p in predicciones if p['pred_btts'] >= umbral_prob]
    if picks_btts:
        aciertos_btts = sum(1 for p in picks_btts if p['btts_real'])
        print(f"\n🔀 BTTS (solo picks con ≥{umbral_prob}% confianza)")
        print(f"   Predicciones realizadas: {len(picks_btts)}")
        print(f"   Aciertos: {aciertos_btts}/{len(picks_btts)} ({aciertos_btts/len(picks_btts)*100:.1f}%)")
    else:
        aciertos_btts = 0
    
    goles_esperados = [p['lambda_h'] + p['lambda_a'] for p in predicciones]
    goles_reales = [p['total_goles'] for p in predicciones]
    
    print(f"\n🎯 CALIBRACIÓN DEL MODELO")
    print(f"   Goles esperados promedio: {sum(goles_esperados) / len(goles_esperados):.2f}")
    print(f"   Goles reales promedio: {sum(goles_reales) / len(goles_reales):.2f}")
    print(f"   Error absoluto medio: {abs(sum(goles_esperados) - sum(goles_reales)) / len(predicciones):.2f} goles/partido")
    
    print(f"\n{'='*70}")
    print("🎯 MEJORES PREDICCIONES")
    print(f"{'='*70}")
    
    aciertos = [p for p in predicciones if p['pred_resultado_ok']]
    if aciertos:
        mejores = sorted(aciertos, key=lambda x: x['confianza'], reverse=True)[:3]
        for i, p in enumerate(mejores, 1):
            print(f"\n{i}. {p['partido']} → {p['goles_reales']}")
            print(f"   Predicción: 1={p['pred_1']:.0f}% X={p['pred_x']:.0f}% 2={p['pred_2']:.0f}%")
            print(f"   Confianza: {p['confianza']:.1f}%")
    
    print(f"\n{'='*70}")
    print("❌ ERRORES DE ALTA CONFIANZA")
    print(f"{'='*70}")
    
    errores = [p for p in predicciones if not p['pred_resultado_ok'] and p['confianza'] > 70]
    if errores:
        peores = sorted(errores, key=lambda x: x['confianza'], reverse=True)[:3]
        for i, p in enumerate(peores, 1):
            print(f"\n{i}. {p['partido']} → {p['goles_reales']}")
            print(f"   Predicción: 1={p['pred_1']:.0f}% X={p['pred_x']:.0f}% 2={p['pred_2']:.0f}%")
            print(f"   Resultado real: {p['resultado']}")
            print(f"   Confianza: {p['confianza']:.1f}%")
    else:
        print("   ✅ No hay errores graves")
    
    print(f"\n{'='*70}")
    
    return {
        'precision_1x2': pred_1x2_correctas/len(predicciones)*100,
        'precision_over25': aciertos_over25/len(picks_over25)*100 if picks_over25 else 0,
        'precision_over15': aciertos_over15/len(picks_over15)*100 if picks_over15 else 0,
        'precision_btts': aciertos_btts/len(picks_btts)*100 if picks_btts else 0,
    }

# ===============================
# MAIN
# ===============================
def main():
    print("\n🤖 AI BETTING PARTNER V12.0 - MODELO MEJORADO")
    print("="*70)
    print("🏆 Champions League - Modelo Dixon-Coles con ELO y Kelly Criterion")
    print("="*70)
    
    df_jugados, df_completo = cargar_datos()
    
    print(f"\n📁 Datos del CSV:")
    print(f"   Total partidos: {len(df_completo)}")
    print(f"   Partidos jugados: {len(df_jugados)}")
    print(f"   Partidos pendientes: {len(df_completo) - len(df_jugados)}")
    
    if len(df_jugados) < 30:
        print(f"\n⚠️  ADVERTENCIA: Solo {len(df_jugados)} partidos jugados.")
        print("   Se recomienda mínimo 40-50 partidos para backtest confiable.")
    
    print("\n1️⃣  Predecir partido específico")
    print("2️⃣  Ejecutar backtest")
    print("3️⃣  Ver próximos partidos")
    opcion = input("\nElige opción (1/2/3): ").strip()
    
    if opcion == "2":
        print("\n🔄 Ejecutando backtest con rolling window...")
        print("⏳ Esto puede tomar 10-30 segundos...\n")
        
        predicciones = backtest_rolling(df_jugados)
        
        if len(predicciones) == 0:
            print("❌ No hay suficientes predicciones válidas en el backtest")
            print("   Motivo probable: Equipos sin historial suficiente en ventanas tempranas")
            return
        
        print(f"✅ Backtest completado: {len(predicciones)} predicciones válidas")
        
        metricas = analizar_backtest(predicciones)
        
        if metricas:
            print(f"\n{'='*70}")
            print("🎯 CONCLUSIÓN DEL BACKTEST")
            print(f"{'='*70}")
            
            if metricas['precision_1x2'] > 50:
                print("✅ Precisión 1X2: ACEPTABLE (mejor que azar)")
            else:
                print("⚠️  Precisión 1X2: Mejorable")
            
            if metricas['precision_over25'] > 65:
                print("✅ Precisión Over 2.5: BUENA - Mercado prometedor")
            elif metricas['precision_over25'] > 55:
                print("⚠️  Precisión Over 2.5: ACEPTABLE - Usar con cautela")
            elif metricas['precision_over25'] > 0:
                print("❌ Precisión Over 2.5: BAJA - Evitar")
            
            print(f"\n💡 RECOMENDACIÓN:")
            if metricas['precision_over25'] > 60 or metricas['precision_over15'] > 65:
                print("   ✅ El modelo muestra potencial en mercados Over/Under")
                print("   📝 Siguiente paso: Validar con apuestas en papel 3-4 semanas")
            else:
                print("   ⚠️  El modelo necesita más datos históricos")
                print("   📈 Continúa acumulando resultados de más partidos")
        
        return
    
    elif opcion == "3":
        proximos = df_completo[df_completo['Result'].isna()].head(10)
        print(f"\n📅 PRÓXIMOS {len(proximos)} PARTIDOS")
        print("="*70)
        for idx, row in proximos.iterrows():
            print(f"\n{row['Date']}")
            print(f"   {row['HomeTeam']} vs {row['AwayTeam']}")
            print(f"   Ubicación: {row['Location']}")
        return
    
    home = norm(input("\nEquipo Local: "))
    away = norm(input("Equipo Visitante: "))
    
    print("\n⚙️  Procesando con modelo mejorado...")
    res, err = modelo_mejorado(df_jugados, home, away)
    
    if err:
        print(f"\n❌ {err}")
        return
    
    print("\n" + "="*70)
    print("📊 ANÁLISIS TÉCNICO COMPLETO")
    print("="*70)
    
    print(f"\n🎯 FUERZA DE EQUIPOS (ELO)")
    print(f"   {home.upper()}: {res['rating_h']:.0f}")
    print(f"   {away.upper()}: {res['rating_a']:.0f}")
    print(f"   Diferencia: {abs(res['rating_h'] - res['rating_a']):.0f} pts")
    
    print(f"\n⚽ GOLES ESPERADOS (λ)")
    print(f"   Local: {res['λH']:.2f}")
    print(f"   Visitante: {res['λA']:.2f}")
    print(f"   Total esperado: {res['λH'] + res['λA']:.2f}")
    
    print(f"\n📈 PROBABILIDADES 1X2")
    print(f"   Victoria Local (1): {res['1']:.1f}%")
    print(f"   Empate (X): {res['X']:.1f}%")
    print(f"   Victoria Visitante (2): {res['2']:.1f}%")
    
    print(f"\n🎲 MERCADOS OVER/UNDER")
    print(f"   Over 0.5: {res['Over0.5']:.1f}%")
    print(f"   Over 1.5: {res['Over1.5']:.1f}%")
    print(f"   Over 2.5: {res['Over2.5']:.1f}%")
    print(f"   Over 3.5: {res['Over3.5']:.1f}%")
    
    print(f"\n🔀 OTROS MERCADOS")
    print(f"   BTTS (Ambos anotan): {res['BTTS']:.1f}%")
    
    print(f"\n📊 MÉTRICAS DE CONFIANZA")
    print(f"   Confianza global: {res['conf']:.1f}/100")
    print(f"   Partidos analizados: {res['partidos_h']} (local) | {res['partidos_a']} (visit.)")
    print(f"   Consistencia: {res['consistencia_h']:.1f}% (local) | {res['consistencia_a']:.1f}% (visit.)")
    
    recs, msg = recomendar_avanzado(res)
    
    print("\n" + "="*70)
    print("🎯 RECOMENDACIÓN IA CON KELLY CRITERION")
    print("="*70)
    
    if msg:
        print(f"\n❌ NO BET")
        print(f"Motivo: {msg}")
        return
    
    for i, r in enumerate(recs, 1):
        print(f"\n✅ PICK #{i}: {r['mercado']}")
        print(f"   📊 Probabilidad modelo: {r['prob']:.1f}%")
        print(f"   💰 Cuota estimada: {r['cuota']:.2f}")
        print(f"   📈 Valor esperado (EV): +{r['ev']:.1f}%")
        print(f"   💵 Kelly stake: {r['kelly']:.1f}% del bankroll")
        print(f"   🎚️  Riesgo: {r['stake']}")
    
    print("\n" + "="*70)
    print("⚠️  DISCLAIMER: Modelo estadístico. Apuesta responsablemente.")
    print("="*70)

if __name__ == "__main__":
    main()