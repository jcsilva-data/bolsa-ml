# Bolsa ML — Agente de Trading con Reinforcement Learning

Proyecto de análisis y simulación de bolsa de valores usando **Machine Learning** y **Reinforcement Learning** con datos reales del mercado financiero.

## ¿Qué hace?
- Descarga datos históricos de activos financieros con yfinance
- Entrena un agente de RL (stable-baselines3) para tomar decisiones de compra/venta
- Genera gráficas de rendimiento y análisis estadístico
- Simulación de estrategias de inversión automáticas

## Tecnologías
- Python / pandas / numpy
- yfinance (datos del mercado en tiempo real)
- gymnasium (entornos de Reinforcement Learning)
- stable-baselines3 (algoritmos PPO, A2C, DQN)
- matplotlib (visualizaciones y gráficas)

## Cómo ejecutar
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python taller.py
```
