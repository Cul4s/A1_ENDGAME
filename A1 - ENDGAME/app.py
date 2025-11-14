import streamlit as st
import pandas as pd
import io
import plotly.express as px
import folium
from streamlit_folium import folium_static
import numpy as np

# Importa os módulos (certifique-se de que estão na pasta 'src/')
from src.data_processor import load_and_preprocess_data
from src.ml_model import train_and_save_model, make_prediction, get_available_models

# --- Configurações Iniciais ---
st.set_page_config(
    page_title="Livraria ML Insights",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Variáveis de Sessão (mantém o estado do app após o upload)
if 'df' not in st.session_state: st.session_state.df = None
if 'preprocessor' not in st.session_state: st.session_state.preprocessor = None
# A ordem das colunas é crucial para o pré-processamento!
if 'feature_columns' not in st.session_state: st.session_state.feature_columns = ['Preco_Unitario', 'Num_Funcionarios', 'Avaliacao_Media', 'Tema_Principal', 'Regiao_Filial', 'Idioma'] 
if 'target_col' not in st.session_state: st.session_state.target_col = 'Vendas_Mensais'


st.sidebar.title("📚 Configurações")

# ----------------------------------------------------
#               SEÇÃO 1: UPLOAD DE DADOS (Critério: Flexibilidade)
# ----------------------------------------------------
st.sidebar.subheader("1. Upload de CSV")
uploaded_file = st.sidebar.file_uploader("Carregar novo .csv de Livrarias:", type=["csv"])

# Variável para armazenar o conteúdo do CSV para o Treinamento Dinâmico
csv_data = None 

if uploaded_file is not None:
    try:
        csv_data = uploaded_file.getvalue().decode("utf-8")
        st.session_state.df = pd.read_csv(io.StringIO(csv_data))
        st.sidebar.success("Arquivo carregado com sucesso! ✅")
        
        st.header("Upload e Visão Geral dos Dados")
        st.dataframe(st.session_state.df.head())

    except Exception as e:
        st.sidebar.error(f"Erro ao carregar o arquivo: {e}")

# ----------------------------------------------------
#               SEÇÃO 2: ANÁLISE DE DADOS E VISUALIZAÇÃO
# ----------------------------------------------------
st.header("📊 Análise Exploratória de Dados")

if st.session_state.df is not None:
    df = st.session_state.df
    
    # --- Colunas Interativas ---
    all_cols = df.columns.tolist()
    
    # Tentativa de definir 'Tema_Principal' como padrão, se existir
    default_x_index = all_cols.index('Tema_Principal') if 'Tema_Principal' in all_cols else 0
    
    col_x = st.selectbox("Selecione a Variável X:", all_cols, index=default_x_index)
    col_y = st.selectbox("Selecione a Variável Y (ou Contagem):", ['Contagem'] + all_cols, index=0)
    
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gráfico Interativo (Plotly)")
        # Gráfico Básico: Histograma/Barras para Contagem ou Dispersão para Numéricos
        if col_y == 'Contagem':
             fig = px.histogram(df, x=col_x, title=f"Distribuição de {col_x}", color=col_x)
        else:
             fig = px.scatter(df, x=col_x, y=col_y, title=f"Relação entre {col_x} e {col_y}")
        
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Visualização Geográfica (Mapa - Critério Avançado)")
        # Requer Latitude e Longitude no CSV!
        if 'Latitude' in df.columns and 'Longitude' in df.columns:
            
            # Limpa NAs para evitar erro no Folium
            map_df = df.dropna(subset=['Latitude', 'Longitude']).copy()
            
            if not map_df.empty:
                # Centro do mapa baseado na média dos pontos
                m = folium.Map(location=[map_df['Latitude'].mean(), map_df['Longitude'].mean()], zoom_start=10)
                
                for _, row in map_df.iterrows():
                    folium.Marker(
                        [row['Latitude'], row['Longitude']], 
                        popup=f"Região: {row.get('Regiao_Filial', 'N/A')}<br>Vendas: R$ {row.get('Vendas_Mensais', 'N/A')}"
                    ).add_to(m)
                
                folium_static(m, width=500, height=400)
            else:
                st.warning("Dados de Latitude/Longitude não encontrados ou nulos.")
        else:
            st.warning("CSV deve conter colunas 'Latitude' e 'Longitude' para o mapa.")

# ----------------------------------------------------
#               SEÇÃO 3: MACHINE LEARNING (Critério: Predição e Configuração)
# ----------------------------------------------------
st.header("🧠 Machine Learning e Predição Personalizada")

if st.session_state.df is not None:
    df = st.session_state.df
    
    # --- Sidebar de Configuração ML ---
    st.sidebar.subheader("2. Configuração de ML")
    target_type = st.sidebar.radio("Tipo de Tarefa:", ('Regressão', 'Classificação'))
    
    # Variável Alvo
    target_column = st.sidebar.selectbox("Variável Alvo:", df.columns.tolist(), index=df.columns.get_loc(st.session_state.target_col) if st.session_state.target_col in df.columns else 0)
    st.session_state.target_col = target_column

    # Escolha do Modelo (Critério: Escolha de Classificadores)
    model_map = get_available_models(is_classification=(target_type == 'Classificação'))
    selected_model = st.sidebar.selectbox("Modelo ML:", model_map)
    
    st.sidebar.subheader("3. Ajuste de Parâmetros")
    params = {}
    # Critério: Ajuste de Parâmetros (Configurável pelo usuário)
    if selected_model.startswith('Decision Tree'):
        params['max_depth'] = st.sidebar.slider("Profundidade Máxima (max_depth)", 1, 15, 5, key='dt_depth')
    
    if selected_model.startswith('KNN'):
        params['n_neighbors'] = st.sidebar.slider("Número de Vizinhos (n_neighbors)", 1, 20, 5, key='knn_neighbors')

    # ------------------------------------------------
    # 3.1. Treinamento Dinâmico (Critério: Treinamento Dinâmico)
    # ------------------------------------------------
    if st.button("🔄 Treinar/Re-Treinar Modelo"):
        # Garante que o csv_data esteja disponível para o treinamento
        if uploaded_file is not None:
             csv_data = uploaded_file.getvalue().decode("utf-8")
        elif 'csv_data' in locals():
             # Se o arquivo foi carregado, a variável csv_data está disponível localmente
             pass
        else:
             st.error("Por favor, carregue um arquivo CSV antes de treinar o modelo.")
             st.stop()
             
        with st.spinner(f"Processando e Treinando {selected_model}..."):
            try:
                # Carrega e pré-processa (garante flexibilidade para novos CSVs)
                X_processed, y, preprocessor = load_and_preprocess_data(csv_data, target_column)
                st.session_state.preprocessor = preprocessor
                
                # Treina e salva o modelo
                score = train_and_save_model(
                    selected_model, 
                    params, 
                    X_processed, 
                    y, 
                    'classification' if target_type == 'Classificação' else 'regression'
                )
                st.success(f"Modelo {selected_model} treinado e salvo (data/trained_model.joblib)!")
                st.info(f"Métrica de Avaliação ({'Acurácia' if target_type == 'Classificação' else 'R-quadrado'}): {score:.4f}")
            
            except Exception as e:
                st.error(f"Erro durante o treinamento: Verifique se suas colunas de features estão corretas e se o CSV possui dados suficientes. Detalhe: {e}")

    st.markdown("---")
    
    # ------------------------------------------------
    # 3.2. Realizar Nova Predição
    # ------------------------------------------------
    st.subheader("Realizar Nova Predição Manual")
    
    if st.session_state.preprocessor is not None:
        
        # --- Interface de Entrada de Dados para Predição ---
        # ATENÇÃO: Estes campos devem refletir TODAS as colunas de 'feature_columns'!
        col_pred_1, col_pred_2, col_pred_3 = st.columns(3)
        
        with col_pred_1:
            input_preco = st.number_input("Preço Unitário do Livro:", value=75.0, key="input_preco")
            input_num_func = st.number_input("Número de Funcionários:", value=10, step=1, key="input_func")
        
        with col_pred_2:
            input_avaliacao = st.number_input("Avaliação Média do Livro (1.0-5.0):", value=4.5, key="input_avaliacao")
            input_tema = st.selectbox("Tema Principal:", ['Ficção', 'Negócios', 'T.I.', 'Infantil', 'Outro', 'História'], key="input_tema")
            
        with col_pred_3:
            input_regiao = st.selectbox("Região da Filial:", ['Centro', 'Zona Sul', 'Zona Norte', 'Online'], key="input_regiao")
            input_idioma = st.selectbox("Idioma:", ['Português', 'Inglês', 'Espanhol'], key="input_idioma")
            
        # Dicionário de inputs: DEVE conter todas as colunas de 'feature_columns' na ordem correta
        new_data_input = {
            'Preco_Unitario': input_preco, 
            'Num_Funcionarios': input_num_func, 
            'Avaliacao_Media': input_avaliacao, 
            'Tema_Principal': input_tema,
            'Regiao_Filial': input_regiao, 
            'Idioma': input_idioma
        }
        
        if st.button("Calcular Predição"):
            prediction_result, error = make_prediction(new_data_input, st.session_state.preprocessor, st.session_state.feature_columns)
            
            if error:
                 st.error(error)
            else:
                 result_label = "Valor Previsto (Vendas)" if target_type == 'Regressão' else "Classe Prevista"
                 result_value = f"R$ {prediction_result:.2f}" if target_type == 'Regressão' else str(prediction_result)
                 
                 st.success(f"O modelo prevê o seguinte valor para **{st.session_state.target_col}**:")
                 st.metric(label=result_label, value=result_value)
                 st.balloons()
                 
    else:
        st.warning("⚠️ O modelo não foi treinado. Por favor, carregue os dados e clique em 'Treinar/Re-Treinar Modelo'.")