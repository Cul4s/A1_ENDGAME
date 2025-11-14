📚 Livraria ML Insights: Aplicação Web de Análise de Dados e Predição
Este projeto é uma Aplicação Web em Python construída com Streamlit, desenhada para demonstrar os conceitos de Análise de Dados e Machine Learning (ML). Ela permite ao usuário carregar um dataset (.csv), realizar análises visuais interativas e treinar modelos de ML configuráveis para fazer predições personalizadas.

O tema escolhido é a análise do desempenho de filiais de Livrarias, utilizando variáveis como preço, avaliação, região e tema para prever as Vendas Mensais.

📋 Funcionalidades Implementadas
A aplicação atende a todos os critérios do trabalho final:

Upload e Flexibilidade de Dados : Permite o upload de arquivos .csv e se adapta a diferentes bases, desde que mantenham a estrutura de colunas definida (Ex: Vendas_Mensais, Tema_Principal, etc.).

Análise de Dados e Visualização : Gera gráficos interativos (Plotly) e visualizações avançadas, incluindo mapas geográficos (Folium) para as localizações das filiais.

Machine Learning com Personalização:

Escolha de Modelos: Permite selecionar entre modelos de Regressão (Ex: Linear Regression) ou Classificação (Ex: Decision Tree, KNN).

Ajuste de Parâmetros: O usuário pode configurar parâmetros do modelo (Ex: Profundidade Máxima da Árvore de Decisão).

Predição Personalizada: Permite inserir novos atributos manualmente para obter uma predição imediata (Ex: Prever Vendas_Mensais).

Treinamento Dinâmico do Modelo : Possui um botão dedicado para re-treinar o modelo com os dados atualmente carregados.

🚀 Como Rodar o Projeto
Siga os passos abaixo para configurar e executar a aplicação em seu ambiente local (VS Code é recomendado).
1. Pré-requisitos
Certifique-se de ter o Python (3.7+) e o gerenciador de pacotes pip instalados.
2. Configuração do Ambiente e Dependências
Instale todas as bibliotecas necessárias listadas no requirements.txt:
Bash
# Na pasta raiz do projeto (Livraria-ML-App)
pip install -r requirements.txt
3. Geração do Dataset Fictício
O projeto requer o arquivo data/dataset_livraria.csv. Execute o script de geração de dados robusto (fornecido na resposta anterior) uma única vez:
Bash
# Na pasta raiz do projeto
python create_robust_dataset.py
4. Execução da Aplicação Web
Inicie o aplicativo Streamlit:
Bash
# Na pasta raiz do projeto
streamlit run app.py
O aplicativo será aberto automaticamente no seu navegador padrão (http://localhost:8501/).
