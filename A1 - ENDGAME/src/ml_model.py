from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
import joblib 
import pandas as pd

# Mapeamento dos modelos disponíveis para o usuário (Critério: Escolha de Classificadores)
CLASSIFIERS_MAP = {
    'Decision Tree (Classificação)': DecisionTreeClassifier,
    'KNN (Classificação)': KNeighborsClassifier,
}

REGRESSORS_MAP = {
    'Linear Regression (Regressão)': LinearRegression,
    'Decision Tree (Regressão)': DecisionTreeRegressor,
}

def get_available_models(is_classification=True):
    """Retorna os nomes dos modelos baseados no tipo de problema."""
    return list(CLASSIFIERS_MAP.keys()) if is_classification else list(REGRESSORS_MAP.keys())

def train_and_save_model(model_name: str, params: dict, X, y, target_type: str):
    """
    Treina o modelo com os dados processados e o salva no disco (Treinamento Dinâmico).
    """
    if target_type == 'classification':
        ModelClass = CLASSIFIERS_MAP.get(model_name)
    else:
        ModelClass = REGRESSORS_MAP.get(model_name)
        
    if ModelClass is None:
        raise ValueError(f"Modelo {model_name} não encontrado.")

    # 1. Instanciação e Configuração de Modelos (Ajuste de Parâmetros)
    model = ModelClass(**params)
    
    # 2. Treinamento
    model.fit(X, y)

    # 3. Salvamento do Modelo (Critério: Treinamento Dinâmico)
    joblib.dump(model, 'data/trained_model.joblib')
    
    # 4. Retorno de Métrica de Avaliação
    score = model.score(X, y)
    return score

def make_prediction(new_data: dict, preprocessor, feature_columns: list):
    """Carrega o modelo salvo e realiza uma nova predição com novos inputs."""
    try:
        model = joblib.load('data/trained_model.joblib')
    except FileNotFoundError:
        return None, "Erro: Modelo não treinado. Por favor, treine o modelo primeiro."

    # Cria um DataFrame a partir dos novos dados, garantindo a ordem das colunas
    new_df = pd.DataFrame([new_data])
    new_df = new_df[feature_columns] # Reordena as colunas
    
    # Processa os novos dados com o mesmo pré-processador
    new_data_processed = preprocessor.transform(new_df)
    
    # Realiza a predição
    prediction = model.predict(new_data_processed)
    return prediction[0], None