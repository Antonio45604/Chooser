"""
Evaluador de precios futuros de acciones mediante simulacion de Monte Carlo
usando el modelo de Movimiento Browniano Geometrico (GBM).

El modelo asume que el precio de la accion sigue:
    S(t) = S0 * exp( (mu - 0.5*sigma^2) * t + sigma * sqrt(t) * Z )
donde Z ~ N(0, 1).

Requiere: numpy, matplotlib
Opcional: yfinance (para descargar precios historicos reales).
    pip install yfinance
"""

import numpy as np
import matplotlib.pyplot as plt


def obtener_precios_historicos(ticker, periodo="1y"):
    """Descarga precios de cierre historicos usando yfinance.
    Devuelve None si yfinance no esta disponible o falla la descarga."""
    try:
        import yfinance as yf
    except ImportError:
        print("yfinance no esta instalado; usa datos manuales (ver ejemplo abajo).")
        return None

    try:
        datos = yf.download(ticker, period=periodo, progress=False)
        if datos.empty:
            return None
        return datos["Close"].dropna().values
    except Exception as e:
        print(f"No se pudieron descargar datos para {ticker}: {e}")
        return None


def estimar_parametros(precios, dias_por_anio=252):
    """Estima el drift (mu) y la volatilidad (sigma) anualizados
    a partir de una serie historica de precios de cierre."""
    precios = np.asarray(precios, dtype=float)
    retornos_log = np.diff(np.log(precios))
    mu = retornos_log.mean() * dias_por_anio
    sigma = retornos_log.std(ddof=1) * np.sqrt(dias_por_anio)
    return mu, sigma


def simular_precios_futuros(S0, mu, sigma, dias, n_simulaciones=10000, dias_por_anio=252):
    """Simula trayectorias futuras del precio con Monte Carlo (GBM).

    Devuelve una matriz de forma (dias+1, n_simulaciones), donde la fila 0
    es el precio inicial S0 en todas las simulaciones.
    """
    dt = 1 / dias_por_anio
    z = np.random.standard_normal((dias, n_simulaciones))
    incrementos = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z

    log_precios = np.vstack([
        np.full(n_simulaciones, np.log(S0)),
        np.log(S0) + np.cumsum(incrementos, axis=0),
    ])
    return np.exp(log_precios)


def resumen_resultados(trayectorias, niveles=(5, 25, 50, 75, 95)):
    """Calcula estadisticas del precio final simulado."""
    precios_finales = trayectorias[-1]
    percentiles = np.percentile(precios_finales, niveles)
    return {
        "precio_promedio": precios_finales.mean(),
        "desviacion_estandar": precios_finales.std(ddof=1),
        "percentiles": dict(zip(niveles, percentiles)),
    }


def graficar(trayectorias, ticker="Accion", n_trayectorias_mostradas=100):
    dias = trayectorias.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Trayectorias simuladas
    ax1.plot(trayectorias[:, :n_trayectorias_mostradas], linewidth=0.7, alpha=0.6)
    ax1.set_title(f"Simulacion Monte Carlo de precios futuros: {ticker}")
    ax1.set_xlabel("Dias habiles hacia el futuro")
    ax1.set_ylabel("Precio")
    ax1.grid(True)

    # Distribucion del precio final
    precios_finales = trayectorias[-1]
    ax2.hist(precios_finales, bins=50, color="steelblue", edgecolor="black")
    ax2.axvline(precios_finales.mean(), color="red", linestyle="--", label="Precio promedio")
    ax2.set_title(f"Distribucion del precio a {dias} dias")
    ax2.set_xlabel("Precio")
    ax2.set_ylabel("Frecuencia")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    TICKER = "AAPL"
    DIAS_A_FUTURO = 60      # horizonte de la proyeccion (dias habiles)
    N_SIMULACIONES = 10000

    precios_historicos = obtener_precios_historicos(TICKER, periodo="1y")

    if precios_historicos is not None:
        S0 = precios_historicos[-1]
        mu, sigma = estimar_parametros(precios_historicos)
        print(f"Datos historicos de {TICKER} descargados correctamente.")
    else:
        # Valores de ejemplo si no hay conexion o yfinance no esta instalado
        S0 = 150.0     # precio actual de la accion
        mu = 0.08      # rendimiento esperado anualizado (8%)
        sigma = 0.25   # volatilidad anualizada (25%)
        print("Usando parametros de ejemplo (S0, mu, sigma).")

    print(f"S0 = {S0:.2f} | mu (anual) = {mu:.4f} | sigma (anual) = {sigma:.4f}")

    trayectorias = simular_precios_futuros(S0, mu, sigma, DIAS_A_FUTURO, N_SIMULACIONES)
    resultados = resumen_resultados(trayectorias)

    print(f"\nProyeccion a {DIAS_A_FUTURO} dias habiles ({N_SIMULACIONES} simulaciones):")
    print(f"  Precio promedio esperado: {resultados['precio_promedio']:.2f}")
    print(f"  Desviacion estandar:      {resultados['desviacion_estandar']:.2f}")
    print("  Percentiles:")
    for nivel, valor in resultados["percentiles"].items():
        print(f"    {nivel}%: {valor:.2f}")

    graficar(trayectorias, ticker=TICKER)
