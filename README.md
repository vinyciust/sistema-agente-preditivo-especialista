# ReservaAI

Projeto desenvolvido para a disciplina de Inteligência Artificial, com o objetivo de criar um agente preditivo especialista para previsão de cancelamento de reservas hoteleiras.

## Objetivo

A aplicação utiliza Machine Learning para prever a tendência de cancelamento de uma reserva de hotel com base na base Hotel Reservations, do Kaggle. Além disso, integra um agente inteligente via API do Gemini para explicar o resultado da predição em linguagem natural.

## Tecnologias utilizadas

- Python
- Streamlit
- Pandas
- Scikit-learn
- Seaborn
- Matplotlib
- Joblib/Pickle
- Gemini API
- Python-dotenv

## Estrutura do projeto

```text
SISTEMA-AGENTE-PREDITIVO-ESPECIALISTA/
├── data/
│   └── Hotel_Reservations.csv
├── models/
│   └── best_model.pkl
├── .env.example
├── .gitignore
├── app.py
├── gemini_agent.py
├── requirements.txt
└── train_model.py