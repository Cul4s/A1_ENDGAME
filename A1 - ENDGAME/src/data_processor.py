import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from io import StringIO
import numpy as np

def load_and_preprocess_data(csv_data: str, target_column: str):
    """Lê o CSV, limpa e aplica pré-processamento (One-Hot Encoding, Scaling)."""
    
    # Converte o conteúdo do arquivo CSV (string) em um DataFrame Pandas
    df = pd.read_csv(StringIO(csv_data))
    
    # --- Colunas definidas para o modelo de ML ---
    numeric_features = ['Preco_Unitario', 'Num_Funcionarios', 'Avaliacao_Media']
    categorical_features = ['Tema_Principal', 'Regiao_Filial', 'Idioma']
    
    # Tratamento de Nulos
    # Remove linhas com valores nulos na variável alvo ou nas features numéricas
    features_to_check = [target_column] + [f for f in numeric_features if f in df.columns]
    df.dropna(subset=features_to_check, inplace=True) 

    # 1. Cria o Pipeline de Pré-processamento (ColumnTransformer)
    preprocessor = ColumnTransformer(
        transformers=[
            # Normaliza dados numéricos (StandardScaler)
            ('num', StandardScaler(), numeric_features), 
            # Transforma categóricos em binários (OneHotEncoder)
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # 2. Divisão X (features) e y (target)
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Ajusta e transforma os dados
    X_processed = preprocessor.fit_transform(X)
    
    return X_processed, y, preprocessor