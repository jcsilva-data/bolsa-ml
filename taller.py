
import numpy as np
import pandas as pd
import yfinance as yf
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, A2C, DDPG, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import os


# ========================= CONFIGURACIÓN INICIAL =========================
# Lista de acciones del Dow Jones 30 (removiendo DOW y UTX como en el artículo)
tickers = [
    'MMM', 'AXP', 'AAPL', 'BA', 'CAT', 'CVX', 'CSCO', 'KO', 'DIS',
    'GS', 'HD', 'IBM', 'INTC', 'JNJ', 'JPM', 'MCD', 'MRK', 'MSFT', 'NKE',
    'PFE', 'PG', 'TRV', 'UNH', 'VZ', 'V', 'WBA', 'WMT', 'XOM'
]

# Rangos de tiempo para entrenamiento, validación y prueba
training_data_time_range = ('2009-01-01', '2015-12-31')4
validation_data_time_range = ('2016-01-01', '2016-12-31')
test_data_time_range = ('2017-01-01', '2020-05-08')


# ========================= FUNCIONES DE DATOS =========================
def fetch_stock_data(tickers, start_date, end_date):
    """Descarga datos históricos de Yahoo Finance"""
    stock_data = {}
    for ticker in tickers:
        print(f"Descargando datos para {ticker}...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
            # Aplanar el MultiIndex si existe
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            stock_data[ticker] = df
        except Exception as e:
            print(f"Error descargando {ticker}: {e}")
    return stock_data


def add_technical_indicators(df):
    """Agrega indicadores técnicos: MACD, RSI, CCI, ADX"""
    df = df.copy()

    # Asegurar que no hay MultiIndex en las columnas
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Asegurar que las columnas base existen y son numéricas
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Columna '{col}' no encontrada en DataFrame")
        # Convertir a numérico y luego a float64
        df[col] = pd.to_numeric(df[col].squeeze(), errors='coerce').astype('float64')

    # MACD (Moving Average Convergence Divergence)
    df.loc[:, 'EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df.loc[:, 'EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df.loc[:, 'MACD'] = df['EMA12'] - df['EMA26']
    df.loc[:, 'Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df.loc[:, 'RSI'] = 100 - (100 / (1 + rs))

    # CCI (Commodity Channel Index)
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    sma_tp = tp.rolling(window=20).mean()
    mean_dev = tp.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())))
    df.loc[:, 'CCI'] = (tp - sma_tp) / (0.015 * mean_dev)

    # ADX (Average Directional Index)
    high_diff = df['High'].diff()
    low_diff = df['Low'].diff()
    df.loc[:, '+DM'] = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
    df.loc[:, '-DM'] = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)

    tr = pd.concat([
        df['High'] - df['Low'],
        np.abs(df['High'] - df['Close'].shift(1)),
        np.abs(df['Low'] - df['Close'].shift(1))
    ], axis=1).max(axis=1)

    atr = tr.ewm(span=14, adjust=False).mean()
    df.loc[:, '+DI'] = 100 * (df['+DM'].ewm(span=14, adjust=False).mean() / atr)
    df.loc[:, '-DI'] = 100 * (df['-DM'].ewm(span=14, adjust=False).mean() / atr)
    dx = 100 * np.abs(df['+DI'] - df['-DI']) / (df['+DI'] + df['-DI'])
    df.loc[:, 'ADX'] = dx.ewm(span=14, adjust=False).mean()

    # Eliminar NaN y mantener solo columnas necesarias
    df.dropna(inplace=True)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume', 'MACD', 'Signal', 'RSI', 'CCI', 'ADX']]

    # Convertir a float64 una vez más para asegurar
    for col in df.columns:
        df[col] = df[col].astype('float64')

    return df


# ========================= AMBIENTE DE TRADING =========================
class StockTradingEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, stock_data, transaction_cost_percent=0.005):
        super().__init__()
        # Remover DataFrames vacíos
        self.stock_data = {t: df for t, df in stock_data.items() if not df.empty}
        self.tickers = list(self.stock_data.keys())
        if not self.tickers:
            raise ValueError("Todos los datos proporcionados están vacíos")

        sample_df = next(iter(self.stock_data.values()))
        self.n_features = len(sample_df.columns)

        self.action_space = spaces.Box(low=-1, high=1, shape=(len(self.tickers),), dtype=np.float32)

        # obs: features por ticker + balance + posiciones + net_worth + max_net_worth + step
        self.obs_shape = self.n_features * len(self.tickers) + 2 + len(self.tickers) + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_shape,), dtype=np.float32)

        self.initial_balance = 1000.0
        self.balance = self.initial_balance
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.shares_held = {ticker: 0 for ticker in self.tickers}
        self.total_shares_sold = {ticker: 0 for ticker in self.tickers}
        self.total_sales_value = {ticker: 0 for ticker in self.tickers}

        self.current_step = 0
        self.max_steps = max(0, min(len(df) for df in self.stock_data.values()) - 1)
        self.transaction_cost_percent = transaction_cost_percent
        self.short = False


    def reset(self, seed=None, options=None):
        """Reinicia el ambiente"""
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.shares_held = {ticker: 0 for ticker in self.tickers}
        self.total_shares_sold = {ticker: 0 for ticker in self.tickers}
        self.total_sales_value = {ticker: 0 for ticker in self.tickers}
        self.current_step = 0
        return self._next_observation(), {}

    def _next_observation(self):
        """Retorna la observación actual"""
        frame = np.zeros(self.obs_shape, dtype=np.float32)
        idx = 0

        for ticker in self.tickers:
            df = self.stock_data[ticker]
            if self.current_step < len(df):
                frame[idx:idx + self.n_features] = df.iloc[self.current_step].values.astype(np.float32)
            elif len(df) > 0:
                frame[idx:idx + self.n_features] = df.iloc[-1].values.astype(np.float32)
            idx += self.n_features

        frame[-4 - len(self.tickers)] = float(self.balance)
        frame[-3 - len(self.tickers):-3] = [float(self.shares_held[ticker]) for ticker in self.tickers]
        frame[-3] = float(self.net_worth)
        frame[-2] = float(self.max_net_worth)
        frame[-1] = float(self.current_step)

        return frame

    def step(self, actions):
        """Ejecuta una acción y retorna nueva observación, recompensa, done, etc."""
        self.current_step += 1

        if self.current_step > self.max_steps:
            return self._next_observation(), 0.0, True, False, {}

        close_prices = {}

        for i, ticker in enumerate(self.tickers):
            # Obtener datos del día actual
            current_day = self.stock_data[ticker].iloc[self.current_step]

            # Extraer valores como escalares de Python usando .iloc para acceso por posición
            open_price = float(current_day.iloc[0])  # Open es la primera columna
            close_price = float(current_day.iloc[3])  # Close es la cuarta columna
            close_prices[ticker] = close_price

            # Convertir action a escalar de Python
            action = float(actions[i])
            action_price = open_price if self.short else close_price

            # Evitar división por cero
            if action_price <= 0:
                continue

            if action > 0:  # Comprar
                shares_to_buy = int(self.balance * action / action_price)
                if shares_to_buy > 0:
                    cost = shares_to_buy * action_price
                    transaction_cost = cost * self.transaction_cost_percent
                    total_cost = cost + transaction_cost

                    if total_cost <= self.balance:
                        self.balance -= total_cost
                        self.shares_held[ticker] += shares_to_buy

            elif action < 0:  # Vender
                shares_to_sell = int(self.shares_held[ticker] * abs(action))
                if shares_to_sell > 0:
                    sale = shares_to_sell * action_price
                    transaction_cost = sale * self.transaction_cost_percent
                    self.balance += (sale - transaction_cost)
                    self.shares_held[ticker] -= shares_to_sell
                    self.total_shares_sold[ticker] += shares_to_sell
                    self.total_sales_value[ticker] += sale

        # Calcular patrimonio neto
        self.net_worth = self.balance + sum(
            self.shares_held[ticker] * close_prices[ticker] for ticker in self.tickers
        )
        self.max_net_worth = max(self.net_worth, self.max_net_worth)

        # Recompensa y condición de finalización
        reward = float(self.net_worth - self.initial_balance)
        done = self.net_worth <= 0 or self.current_step >= self.max_steps

        return self._next_observation(), reward, done, False, {}

    def render(self, mode='human'):
        """Muestra el estado actual"""
        profit = self.net_worth - self.initial_balance
        print(f'Step: {self.current_step}')
        print(f'Balance: {self.balance:.2f}')
        for ticker in self.tickers:
            print(f'{ticker} Acciones: {self.shares_held[ticker]}')
        print(f'Patrimonio neto: {self.net_worth:.2f}')
        print(f'Ganancia: {profit:.2f}\n')

    def close(self):
        pass


# ========================= CALLBACK PARA LOGGING =========================
class PolicyGradientLossCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.losses = []

    def _on_step(self) -> bool:
        if hasattr(self.model, "logger"):
            logs = self.model.logger.name_to_value
            if "train/policy_gradient_loss" in logs:
                self.losses.append(logs["train/policy_gradient_loss"])
        return True

    def _on_training_end(self):
        if self.losses:
            name = self.model.__class__.__name__
            plt.figure(figsize=(12, 4))
            plt.plot(self.losses, label="Policy Gradient Loss")
            plt.title(f"{name} - Pérdida durante Entrenamiento")
            plt.xlabel("Pasos de Entrenamiento")
            plt.ylabel("Pérdida")
            plt.legend()
            
            plt.show()


# ========================= AGENTES DE RL =========================
class PPOAgent:
    def __init__(self, env, total_timesteps, threshold):
        self.threshold = threshold
        self.model = PPO("MlpPolicy", env, verbose=1)
        self.callback = PolicyGradientLossCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=self.callback)

    def predict(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action

    def action_to_recommendation(self, action):
        recommendations = []
        for a in action:
            if a > self.threshold:
                recommendations.append('comprar')
            elif a < -self.threshold:
                recommendations.append('vender')
            else:
                recommendations.append('mantener')
        return recommendations

    def validate(self, env):
        obs = env.reset()
        total_rewards = 0
        for _ in range(1000):
            action, _ = self.model.predict(obs)
            obs, reward, done, _ = env.step(action)
            total_rewards += reward[0] if isinstance(reward, np.ndarray) else reward
            if done[0] if isinstance(done, np.ndarray) else done:
                obs = env.reset()
        print(f'Recompensa de Validación: {total_rewards}')


class A2CAgent(PPOAgent):
    """Agente A2C (Advantage Actor-Critic)"""

    def _init_(self, env, total_timesteps, threshold):
        self.threshold = threshold
        self.model = A2C("MlpPolicy", env, verbose=1)
        self.callback = PolicyGradientLossCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=self.callback)


class DDPGAgent(PPOAgent):
    """Agente DDPG (Deep Deterministic Policy Gradient)"""

    def _init_(self, env, total_timesteps, threshold):
        self.threshold = threshold
        self.model = DDPG("MlpPolicy", env, verbose=1)
        self.callback = PolicyGradientLossCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=self.callback)


class SACAgent(PPOAgent):
    """Agente SAC (Soft Actor-Critic)"""

    def _init_(self, env, total_timesteps, threshold):
        self.threshold = threshold
        self.model = SAC("MlpPolicy", env, verbose=1)
        self.callback = PolicyGradientLossCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=self.callback)


class TD3Agent(PPOAgent):
    """Agente TD3 (Twin Delayed Deep Deterministic Policy Gradient)"""

    def _init_(self, env, total_timesteps, threshold):
        self.threshold = threshold
        self.model = TD3("MlpPolicy", env, verbose=1)
        self.callback = PolicyGradientLossCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=self.callback)


class EnsembleAgent:
    def __init__(self, ppo_model, a2c_model, ddpg_model, sac_model, td3_model, threshold):
        self.ppo_model = ppo_model
        self.a2c_model = a2c_model
        self.ddpg_model = ddpg_model
        self.sac_model = sac_model
        self.td3_model = td3_model
        self.threshold = threshold

    def predict(self, obs):
        ppo_action, _ = self.ppo_model.predict(obs, deterministic=True)
        a2c_action, _ = self.a2c_model.predict(obs, deterministic=True)
        ddpg_action, _ = self.ddpg_model.predict(obs, deterministic=True)
        sac_action, _ = self.sac_model.predict(obs, deterministic=True)
        td3_action, _ = self.td3_model.predict(obs, deterministic=True)
        ensemble_action = np.mean([ppo_action, a2c_action, ddpg_action, sac_action, td3_action], axis=0)
        return ensemble_action

    def action_to_recommendation(self, action):
        recommendations = []
        for a in action:
            if a > self.threshold:
                recommendations.append('comprar')
            elif a < -self.threshold:
                recommendations.append('vender')
            else:
                recommendations.append('mantener')
        return recommendations

    def validate(self, env):
        obs = env.reset()
        total_rewards = 0
        for _ in range(1000):
            action = self.predict(obs)
            obs, reward, done, _ = env.step(action)
            total_rewards += reward[0] if isinstance(reward, np.ndarray) else reward
            if done[0] if isinstance(done, np.ndarray) else done:
                obs = env.reset()
        print(f'Recompensa de Validación del Ensemble: {total_rewards}')


# ========================= FUNCIONES DE ENTRENAMIENTO =========================
def create_env_and_train_agents(train_data, val_data, total_timesteps, threshold):
    """Crea ambientes y entrena todos los agentes"""
    print("\n" + "=" * 60)
    print("CREANDO AMBIENTES Y ENTRENANDO AGENTES")
    print("=" * 60)

    train_env = DummyVecEnv([lambda: StockTradingEnv(train_data)])
    val_env = DummyVecEnv([lambda: StockTradingEnv(val_data)])

    print("\n--- Entrenando PPO Agent ---")
    ppo_agent = PPOAgent(train_env, total_timesteps, threshold)
    ppo_agent.validate(val_env)

    print("\n--- Entrenando A2C Agent ---")
    a2c_agent = A2CAgent(train_env, total_timesteps, threshold)
    a2c_agent.validate(val_env)

    print("\n--- Entrenando DDPG Agent ---")
    ddpg_agent = DDPGAgent(train_env, total_timesteps, threshold)
    ddpg_agent.validate(val_env)

    print("\n--- Entrenando SAC Agent ---")
    sac_agent = SACAgent(train_env, total_timesteps, threshold)
    sac_agent.validate(val_env)

    print("\n--- Entrenando TD3 Agent ---")
    td3_agent = TD3Agent(train_env, total_timesteps, threshold)
    td3_agent.validate(val_env)

    print("\n--- Creando Ensemble Agent ---")
    ensemble_agent = EnsembleAgent(
        ppo_agent.model, a2c_agent.model, ddpg_agent.model,
        sac_agent.model, td3_agent.model, threshold
    )
    ensemble_agent.validate(val_env)

    return train_env, val_env, ppo_agent, a2c_agent, ddpg_agent, sac_agent, td3_agent, ensemble_agent


# ========================= FUNCIONES DE VISUALIZACIÓN =========================
def visualize_multiple_portfolio_net_worth(steps, net_worths_list, labels):
    """Visualiza el patrimonio neto de múltiples agentes"""
    plt.figure(figsize=(12, 6))
    for i, net_worths in enumerate(net_worths_list):
        plt.plot(steps, net_worths, label=labels[i])
    plt.title('Patrimonio Neto a lo Largo del Tiempo')
    plt.xlabel('Pasos')
    plt.ylabel('Patrimonio Neto')
    plt.legend()
    plt.grid(True, alpha=0.3)

            
    plt.show()


def test_agent(env, agent, stock_data, n_tests=1000, visualize=False):
    """Prueba un agente y recopila métricas"""
    metrics = {
        'steps': [],
        'balances': [],
        'net_worths': [],
        'shares_held': {ticker: [] for ticker in stock_data.keys()}
    }

    obs = env.reset()
    for i in range(n_tests):
        metrics['steps'].append(i)
        action = agent.predict(obs)
        obs, rewards, dones, _ = env.step(action)

        if visualize and i % 100 == 0:
            env.envs[0].render()

        metrics['balances'].append(env.get_attr('balance')[0])
        metrics['net_worths'].append(env.get_attr('net_worth')[0])
        env_shares_held = env.get_attr('shares_held')[0]

        for ticker in stock_data.keys():
            metrics['shares_held'][ticker].append(env_shares_held.get(ticker, 0))

        done = dones[0] if isinstance(dones, np.ndarray) else dones
        if done:
            obs = env.reset()

    return metrics


def test_and_visualize_agents(env, agents, data, n_tests=1000):
    """Prueba y visualiza múltiples agentes"""
    print("\n" + "=" * 60)
    print("PROBANDO AGENTES")
    print("=" * 60)

    metrics = {}
    for agent_name, agent in agents.items():
        print(f"\nProbando {agent_name}...")
        metrics[agent_name] = test_agent(env, agent, data, n_tests=n_tests, visualize=False)

    net_worths = [metrics[agent_name]['net_worths'] for agent_name in agents.keys()]
    steps = next(iter(metrics.values()))['steps']

    visualize_multiple_portfolio_net_worth(steps, net_worths, list(agents.keys()))

    return metrics


def compare_and_plot_agents(agents_metrics, labels, risk_free_rate=0.0):
    """Compara agentes usando Sharpe Ratio"""
    print("\n" + "=" * 60)
    print("COMPARACIÓN DE AGENTES (SHARPE RATIO)")
    print("=" * 60)

    returns = []
    stds = []
    sharpe_ratios = []

    for metrics in agents_metrics:
        net_worths = metrics['net_worths']
        daily_returns = np.diff(net_worths) / np.array(net_worths[:-1])
        avg_return = np.mean(daily_returns)
        std_return = np.std(daily_returns)
        sharpe_ratio = ((avg_return - risk_free_rate) / std_return) if std_return != 0 else float('inf')

        returns.append(avg_return)
        stds.append(std_return)
        sharpe_ratios.append(sharpe_ratio)

    df = pd.DataFrame({
        'Agente': labels,
        'Retorno': returns,
        'Desviación Estándar': stds,
        'Sharpe Ratio': sharpe_ratios
    })

    df_sorted = df.sort_values(by='Sharpe Ratio', ascending=False)
    print("\n", df_sorted.to_string(index=False))

    plt.figure(figsize=(12, 6))
    plt.bar(df_sorted['Agente'], df_sorted['Sharpe Ratio'])
    plt.title('Comparación de Sharpe Ratio')
    plt.xlabel('Agente')
    plt.ylabel('Sharpe Ratio')
    plt.xticks(rotation=45)
    plt.tight_layout()

            
    plt.show()


def generate_next_day_recommendations(agents, next_day_observation, tickers):
    """Genera recomendaciones para el próximo día"""
    print("\n" + "=" * 60)
    print("RECOMENDACIONES PARA EL PRÓXIMO DÍA DE TRADING")
    print("=" * 60)

    recommendations = {}
    for agent_name, agent in agents.items():
        action = agent.predict(next_day_observation)
        recs = agent.action_to_recommendation(action)
        recommendations[agent_name] = list(zip(recs, action))

    # Mostrar solo recomendaciones del Ensemble
    print("\nRecomendaciones del Ensemble Agent:")
    for ticker, (rec, action_val) in zip(tickers, recommendations['Ensemble Agent']):
        print(f"{ticker:6s}: {rec:8s} (valor de acción: {action_val:+.3f})")

    return recommendations


# ========================= FUNCIÓN PRINCIPAL =========================
def main():
    """Función principal que ejecuta todo el pipeline"""
    print("=" * 60)
    print("DEEP REINFORCEMENT LEARNING PARA TRADING DE ACCIONES")
    print("=" * 60)

    # 1. Descargar datos
    print("\n1. Descargando datos históricos...")
    stock_data = fetch_stock_data(tickers, '2009-01-01', '2020-05-08')

    # 2. Dividir datos
    print("\n2. Dividiendo datos en entrenamiento, validación y prueba...")
    training_data = {}
    validation_data = {}
    test_data = {}

    for ticker, df in stock_data.items():
        training_data[ticker] = df.loc[training_data_time_range[0]:training_data_time_range[1]]
        validation_data[ticker] = df.loc[validation_data_time_range[0]:validation_data_time_range[1]]
        test_data[ticker] = df.loc[test_data_time_range[0]:test_data_time_range[1]]

    # Verificar tamaños
    sample_ticker = 'AAPL'
    print(f"- Entrenamiento ({sample_ticker}): {training_data[sample_ticker].shape}")
    print(f"- Validación ({sample_ticker}): {validation_data[sample_ticker].shape}")
    print(f"- Prueba ({sample_ticker}): {test_data[sample_ticker].shape}")

    # 3. Agregar indicadores técnicos
    print("\n3. Agregando indicadores técnicos...")
    for ticker in tickers:
        training_data[ticker] = add_technical_indicators(training_data[ticker])
        validation_data[ticker] = add_technical_indicators(validation_data[ticker])
        test_data[ticker] = add_technical_indicators(test_data[ticker])

    print(f"- Datos con indicadores ({sample_ticker}): {test_data[sample_ticker].shape}")
    print(f"- Columnas: {list(test_data[sample_ticker].columns)}")

    # 4. Entrenar agentes (usa menos timesteps para pruebas rápidas)
    print("\n4. Entrenando agentes...")
    threshold = 0.1
    total_timesteps = 1000  # Aumenta a 50000-100000 para mejores resultados

    train_env, val_env, ppo_agent, a2c_agent, ddpg_agent, sac_agent, td3_agent, ensemble_agent = \
        create_env_and_train_agents(training_data, validation_data, total_timesteps, threshold)

    # 5. Crear diccionario de agentes
    agents = {
        'PPO Agent': ppo_agent,
        'A2C Agent': a2c_agent,
        'DDPG Agent': ddpg_agent,
        'SAC Agent': sac_agent,
        'TD3 Agent': td3_agent,
        'Ensemble Agent': ensemble_agent
    }

    # 6. Probar en datos de prueba
    print("\n5. Evaluando en datos de prueba...")
    test_env = DummyVecEnv([lambda: StockTradingEnv(test_data)])
    n_tests = 1000
    test_metrics = test_and_visualize_agents(test_env, agents, test_data, n_tests=n_tests)

    # 7. Comparar agentes
    print("\n6. Comparando rendimiento de agentes...")
    test_agents_metrics = [test_metrics[agent_name] for agent_name in agents.keys()]
    compare_and_plot_agents(test_agents_metrics, list(agents.keys()))

    # 8. Generar recomendaciones
    print("\n7. Generando recomendaciones para el próximo día...")
    next_day_env = StockTradingEnv(test_data)
    next_day_observation, _ = next_day_env.reset()
    recommendations = generate_next_day_recommendations(agents, next_day_observation, tickers)

    print("\n" + "=" * 60)
    print("¡EJECUCIÓN COMPLETADA!")
    print("=" * 60)



if __name__ == "__main__":
    main()