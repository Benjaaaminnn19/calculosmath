import pandas as pd
import matplotlib.pyplot as plt

def mostrar_rendimiento():
    if not os.path.exists('historial_predicciones.csv'):
        print("Aún no hay historial para mostrar.")
        return

    df = pd.read_csv('historial_predicciones.csv')
    
    # Graficar la ventaja encontrada a lo largo del tiempo
    plt.figure(figsize=(10, 5))
    plt.plot(df['Fecha'], df['Ventaja'], marker='o', color='green', label='Ventaja sobre la casa %')
    plt.title('Evolución de Oportunidades de Valor Encontradas')
    plt.xticks(rotation=45)
    plt.ylabel('Ventaja (%)')
    plt.legend()
    plt.tight_layout()
    plt.show()

# Puedes añadir esto a tu archivo principal o usarlo aparte