import pandas as pd
import numpy as np

# Definindo o número de registros (linhas)
N_REGISTROS = 500

# Definindo as variáveis categóricas
temas = ['Ficção', 'Negócios', 'T.I.', 'Infantil', 'Outro', 'História']
regioes = ['Centro', 'Zona Sul', 'Zona Norte', 'Online']
idiomas = ['Português', 'Inglês', 'Espanhol']

# --- Geração de Dados Fictícios ---

np.random.seed(42) # Para garantir a reprodutibilidade

# 1. Variáveis Categóricas
data = {
    'Tema_Principal': np.random.choice(temas, N_REGISTROS),
    'Regiao_Filial': np.random.choice(regioes, N_REGISTROS),
    'Idioma': np.random.choice(idiomas, N_REGISTROS),
}

# 2. Variáveis Numéricas (Features)
df = pd.DataFrame(data)

df['Preco_Unitario'] = np.random.randint(20, 150, N_REGISTROS) + np.random.rand(N_REGISTROS)
df['Num_Funcionarios'] = np.random.randint(3, 20, N_REGISTROS)
df['Avaliacao_Media'] = np.round(np.random.uniform(3.0, 5.0, N_REGISTROS), 1)

# 3. Variável Alvo (Vendas_Mensais - Simulação de Regressão)
# Simulação onde vendas dependem de bônus por Região e Avaliação
vendas_base = 500
vendas_regiao_bonus = df['Regiao_Filial'].map({'Centro': 500, 'Zona Sul': 300, 'Zona Norte': 100, 'Online': 800})
vendas_avaliacao_bonus = df['Avaliacao_Media'] * 150
vendas_preco_penalidade = df['Preco_Unitario'] * -2

df['Vendas_Mensais'] = (vendas_base + vendas_regiao_bonus + vendas_avaliacao_bonus + vendas_preco_penalidade + np.random.randn(N_REGISTROS) * 200).astype(int)
df['Vendas_Mensais'] = df['Vendas_Mensais'].apply(lambda x: max(100, x))

# 4. Variável Alvo (Classificacao_Sucesso - Simulação de Classificação)
# Classifica como 'Alto' se as vendas forem acima de 1500
df['Classificacao_Sucesso'] = np.where(df['Vendas_Mensais'] > 1500, 'Alto', 
                                     np.where(df['Vendas_Mensais'] > 800, 'Médio', 'Baixo'))

# 5. Variáveis Geográficas (para o mapa)
lat_center = -23.5505 # Exemplo SP
lon_center = -46.6333 # Exemplo SP
df['Latitude'] = lat_center + np.random.uniform(-0.1, 0.1, N_REGISTROS)
df['Longitude'] = lon_center + np.random.uniform(-0.1, 0.1, N_REGISTROS)

# --- Salvamento do CSV ---
OUTPUT_PATH = 'data/dataset_livraria.csv'

try:
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Sucesso! Dataset de Livrarias criado em: {OUTPUT_PATH}")
    print(f"Total de registros: {len(df)}")
    
except FileNotFoundError:
    print("\nERRO: Certifique-se de que a pasta 'data/' existe no diretório raiz do projeto.")