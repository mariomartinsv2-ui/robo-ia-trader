from fastapi import FastAPI
import pandas as pd
import numpy as np
import pandas_ta as ta
from joblib import load

# --- CONFIGURAÇÕES GLOBAIS ---
app = FastAPI()
MODELO_PATH = 'random_forest_model_otimizado.joblib'
FEATURES_LIST = ['RSI_14', 'BBU_20_2.0_2.0', 'BBL_20_2.0_2.0', 'Tendencia_RSI', 'MACDh_12_26_9']
THRESHOLD_CONFIANCA = 0.65 # Filtro de 65% que deu 68% de assertividade

# --- CARREGAR MODELO ---
try:
    MODELO_IA = load(MODELO_PATH)
    print("✅ Modelo IA carregado e pronto para a API.")
except Exception as e:
    print(f"❌ ERRO ao carregar o modelo IA: {e}. Verifique o arquivo .joblib.")
    
# --- FUNÇÕES DE FEATURE ENGINEERING ---
def feature_engineering(df):
    """Calcula os indicadores técnicos (features X) para a IA."""
    df.columns = [col.capitalize() for col in df.columns] 
    df.ta.rsi(append=True, length=14)
    df.ta.bbands(length=20, append=True)
    df.ta.macd(append=True)
    df['Tendencia_RSI'] = df['RSI_14'].diff()
    df.dropna(inplace=True)
    return df

# --- ENDPOINT DA API ---
@app.post("/prever_sinal")
def prever_sinal(data: dict):
    """Recebe dados de candle e retorna o sinal de trading."""
    
    # 1. Converter o JSON recebido para DataFrame
    df = pd.DataFrame([data])
    df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
    
    # IMPORTANTE: A IA precisa de histórico para calcular RSI/BBands/MACD.
    # Esta é uma simulação simples. Em produção, você enviaria mais de 100 candles.
    
    df_features = feature_engineering(df.copy())
    
    try:
        X_pred = df_features[FEATURES_LIST].tail(1)
    except KeyError as e:
        # Erro se o input não for suficiente
        return {"sinal": "ERRO: Dados insuficientes.", "confianca": 0.0, "status": "FAIL"}

    # 2. Prever a probabilidade
    probabilidades = MODELO_IA.predict_proba(X_pred)[0] 
    previsao_final = MODELO_IA.predict(X_pred)[0]      
    confianca = np.max(probabilidades)
    
    # 3. Aplicar a lógica do filtro de 65%
    if confianca >= THRESHOLD_CONFIANCA:
        sinal = "CALL" if previsao_final == 1 else "PUT"
        status = "TRADE_CONFIRMADO"
    else:
        sinal = "NEUTRO"
        status = "AGUARDANDO_CONVICCAO"

    return {
        "sinal": sinal,
        "confianca": round(float(confianca), 4),
        "status": status,
        "previsao_ia": "Alta" if previsao_final == 1 else "Baixa"
    }