PMS MODEL SERVICE (API) - pms-services

Este módulo é um "Módulo de Serviço" com acesso via API que encapsula o binário
do modelo treinado (.pkl) e executa a tarefa/problema escolhida (PMS).

PMS (Predição de Mudança de Software):
- Entrada: métricas/atributos de um arquivo em um período (features numéricas)
- Saída: previsão binária (0/1) indicando se o arquivo será alterado no futuro próximo
  (ex.: próxima release), além de um score contínuo para decisão.

RODAR: 
$env:MODEL_PATH="C:\Users\Particular\Desktop\projeto\pull_request_risk\pms-model\src\model_LRC_SMOTE.pkl"

$env:FEATURE_COLUMNS='[
  "changes_count",
  "lines_added",
  "lines_removed",
  "churn",
  "complexity_sum",
  "n_authors",
  "churn_per_change",
  "added_removed_ratio",
  "path_depth",
  "is_test_file",
  "is_config_file",
  "churn_per_author",
  "high_churn_single_author",
  "changes_count_log",
  "churn_log",
  "complexity_sum_log",
  "n_authors_log"
]'

python -m uvicorn pipeline:app --host 0.0.0.0 --port 8000

teste:
https://localhost:8000/model_info
https://localhost:8000/health


