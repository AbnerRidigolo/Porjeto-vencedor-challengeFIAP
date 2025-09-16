# 🚍 Projeto Clickbus – Modelagem de Clientes

## 📌 Visão Geral
Este projeto analisa e modela o comportamento de clientes da Clickbus usando dados de compras.  
São três desafios principais:
1. **Clusterização** – segmentar clientes com base em métricas RFM.  
2. **Previsão de Recompra** – prever se o cliente comprará novamente em 7 ou 30 dias.  
3. **Previsão de Próximo Trecho** – recomendar o próximo trecho de viagem.  

## 📂 Estrutura de Pastas

Projeto_Clickbus/
├─ data/ # Dados
│ ├─ raw/ # Dados brutos
│ ├─ processed/ # Dados limpos
│ └─ feature_marts/ # Conjuntos derivados
├─ docs/ # Documentação do projeto
├─ models/ # Modelos treinados
├─ notebooks/ # Jupyter Notebooks
├─ outputs/ # Resultados (gráficos, métricas, predições)
├─ requirements.txt # Dependências principais
├─ requirements-dev.txt # Dependências de desenvolvimento
└─ README.md


## 🚀 Como rodar
### 1. Criar ambiente Conda
```bash
source .venv_ml/bin/activate
pip install -r requirements.txt


2. Instalar dependências

pip install -r requirements.txt
