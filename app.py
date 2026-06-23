import time
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib

from gemini_agent import explicar_predicao, responder_duvida


st.set_page_config(
    page_title="ReservaAI",
    page_icon="🏨",
    layout="centered"
)


st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #172554 0, #0f172a 35%, #020617 100%);
        color: #f8fafc;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.04em;
    }

    .hero {
        padding: 38px 42px;
        border-radius: 30px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.38), rgba(14, 165, 233, 0.12));
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
        margin-bottom: 34px;
    }

    .hero-badge {
        display: inline-flex;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7dd3fc;
        font-size: 0.85rem;
        font-weight: 800;
        margin-bottom: 20px;
    }

    .hero-title {
        font-size: 3.25rem;
        font-weight: 950;
        line-height: 1.03;
        margin-bottom: 18px;
        color: #ffffff;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        line-height: 1.7;
        color: #cbd5e1;
        max-width: 780px;
    }

    .section-card {
        padding: 26px 28px;
        border-radius: 24px;
        background: rgba(15, 23, 42, 0.74);
        border: 1px solid rgba(148, 163, 184, 0.20);
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
        margin-top: 28px;
        margin-bottom: 24px;
    }

    .section-title {
        font-size: 1.6rem;
        font-weight: 900;
        color: #f8fafc;
        margin-bottom: 8px;
    }

    .section-subtitle {
        color: #94a3b8;
        font-size: 0.96rem;
        line-height: 1.6;
    }

    .result-card {
        padding: 30px;
        border-radius: 26px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.76));
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 22px 70px rgba(0, 0, 0, 0.34);
        margin-top: 34px;
        margin-bottom: 24px;
    }

    .result-badge-success {
        display: inline-flex;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #86efac;
        font-weight: 850;
        font-size: 0.86rem;
        margin-bottom: 18px;
    }

    .result-badge-danger {
        display: inline-flex;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(248, 113, 113, 0.14);
        border: 1px solid rgba(248, 113, 113, 0.35);
        color: #fca5a5;
        font-weight: 850;
        font-size: 0.86rem;
        margin-bottom: 18px;
    }

    .update-pill {
        display: inline-flex;
        padding: 7px 12px;
        border-radius: 999px;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #bfdbfe;
        font-size: 0.78rem;
        font-weight: 800;
        margin-left: 10px;
        margin-bottom: 18px;
    }

    .result-title {
        font-size: 2rem;
        font-weight: 950;
        margin-bottom: 10px;
        color: #ffffff;
    }

    .result-desc {
        color: #cbd5e1;
        font-size: 1rem;
        line-height: 1.65;
        margin-bottom: 4px;
    }

    .explanation-box {
        padding: 26px;
        border-radius: 24px;
        background: rgba(2, 6, 23, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-top: 18px;
        line-height: 1.8;
        color: #e2e8f0;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
    }

    .stButton > button {
        width: 100%;
        height: 3.35rem;
        border-radius: 18px;
        border: none;
        font-weight: 900;
        background: linear-gradient(135deg, #2563eb, #06b6d4);
        color: white;
        box-shadow: 0 12px 35px rgba(37, 99, 235, 0.35);
        transition: all 0.2s ease-in-out;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 18px 42px rgba(37, 99, 235, 0.48);
    }

    div[data-testid="stMetric"] {
        padding: 22px;
        border-radius: 22px;
        background: rgba(15, 23, 42, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.18);
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.20);
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
        font-weight: 950;
    }

    .stChatMessage {
        border-radius: 18px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
    }

    @keyframes resultPulse {
        0% {
            box-shadow: 0 0 0 rgba(56, 189, 248, 0);
            transform: scale(1);
        }
        35% {
            box-shadow: 0 0 35px rgba(56, 189, 248, 0.35);
            transform: scale(1.01);
        }
        100% {
            box-shadow: 0 22px 70px rgba(0, 0, 0, 0.34);
            transform: scale(1);
        }
    }

    .result-card-updated {
        animation: resultPulse 1.1s ease-in-out;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def carregar_modelo():
    return joblib.load("models/best_model.pkl")


modelo = carregar_modelo()


st.markdown("""
<div class="hero">
    <div class="hero-badge">🏨 Machine Learning + IA Generativa</div>
    <div class="hero-title">ReservaAI</div>
    <div class="hero-subtitle">
        Predição inteligente de cancelamentos hoteleiros. Informe os dados da reserva,
        consulte a probabilidade estimada pelo modelo e receba uma explicação em linguagem natural.
    </div>
</div>
""", unsafe_allow_html=True)


st.markdown("""
<div class="section-card">
    <div class="section-title">Dados da reserva</div>
    <div class="section-subtitle">
        Preencha as características da reserva para que o modelo estime a tendência de cancelamento.
    </div>
</div>
""", unsafe_allow_html=True)


col1, col2 = st.columns(2)

with col1:
    no_of_adults = st.number_input("Número de adultos", min_value=0, max_value=10, value=2)
    no_of_children = st.number_input("Número de crianças", min_value=0, max_value=10, value=0)
    no_of_weekend_nights = st.number_input("Noites de fim de semana", min_value=0, max_value=10, value=1)
    no_of_week_nights = st.number_input("Noites durante a semana", min_value=0, max_value=30, value=2)

    required_car_parking_space = st.selectbox(
        "Precisa de vaga de estacionamento?",
        [0, 1],
        format_func=lambda x: "Sim" if x == 1 else "Não"
    )

    lead_time = st.number_input(
        "Lead time / antecedência da reserva",
        min_value=0,
        max_value=500,
        value=60
    )

    arrival_year = st.selectbox("Ano de chegada", [2017, 2018], index=1)

with col2:
    arrival_month = st.number_input("Mês de chegada", min_value=1, max_value=12, value=7)
    arrival_date = st.number_input("Dia de chegada", min_value=1, max_value=31, value=15)

    repeated_guest = st.selectbox(
        "Cliente repetido?",
        [0, 1],
        format_func=lambda x: "Sim" if x == 1 else "Não"
    )

    no_of_previous_cancellations = st.number_input(
        "Cancelamentos anteriores",
        min_value=0,
        max_value=20,
        value=0
    )

    no_of_previous_bookings_not_canceled = st.number_input(
        "Reservas anteriores não canceladas",
        min_value=0,
        max_value=100,
        value=0
    )

    avg_price_per_room = st.number_input(
        "Preço médio por quarto",
        min_value=0.0,
        max_value=1000.0,
        value=100.0
    )

    no_of_special_requests = st.number_input(
        "Número de pedidos especiais",
        min_value=0,
        max_value=10,
        value=0
    )


type_of_meal_plan = st.selectbox(
    "Tipo de plano de refeição",
    ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"]
)

room_type_reserved = st.selectbox(
    "Tipo de quarto reservado",
    [
        "Room_Type 1",
        "Room_Type 2",
        "Room_Type 3",
        "Room_Type 4",
        "Room_Type 5",
        "Room_Type 6",
        "Room_Type 7"
    ]
)

market_segment_type = st.selectbox(
    "Segmento de mercado",
    ["Online", "Offline", "Corporate", "Complementary", "Aviation"]
)


dados = {
    "no_of_adults": no_of_adults,
    "no_of_children": no_of_children,
    "no_of_weekend_nights": no_of_weekend_nights,
    "no_of_week_nights": no_of_week_nights,
    "type_of_meal_plan": type_of_meal_plan,
    "required_car_parking_space": required_car_parking_space,
    "room_type_reserved": room_type_reserved,
    "lead_time": lead_time,
    "arrival_year": arrival_year,
    "arrival_month": arrival_month,
    "arrival_date": arrival_date,
    "market_segment_type": market_segment_type,
    "repeated_guest": repeated_guest,
    "no_of_previous_cancellations": no_of_previous_cancellations,
    "no_of_previous_bookings_not_canceled": no_of_previous_bookings_not_canceled,
    "avg_price_per_room": avg_price_per_room,
    "no_of_special_requests": no_of_special_requests
}

entrada = pd.DataFrame([dados])

st.markdown("<br>", unsafe_allow_html=True)


botao_label = "Atualizar análise" if "resultado_predicao" in st.session_state else "Analisar reserva"

if st.button(botao_label, type="primary"):
    with st.spinner("Atualizando análise da reserva..."):
        time.sleep(0.6)

        predicao = modelo.predict(entrada)[0]
        probabilidades = modelo.predict_proba(entrada)[0]

        prob_nao_cancelamento = probabilidades[0] * 100
        prob_cancelamento = probabilidades[1] * 100

        resultado_texto = "Cancelada" if predicao == 1 else "Não cancelada"

        explicacao = explicar_predicao(
            dados_reserva=dados,
            resultado=predicao,
            prob_nao_cancelamento=prob_nao_cancelamento,
            prob_cancelamento=prob_cancelamento
        )

        horario_atualizacao = datetime.now().strftime("%H:%M:%S")

        st.session_state["resultado_predicao"] = {
            "dados": dados,
            "entrada": entrada,
            "predicao": int(predicao),
            "resultado_texto": resultado_texto,
            "prob_nao_cancelamento": prob_nao_cancelamento,
            "prob_cancelamento": prob_cancelamento,
            "explicacao": explicacao,
            "horario_atualizacao": horario_atualizacao
        }

        st.session_state["contexto_analise"] = {
            "dados_reserva": dados,
            "resultado": resultado_texto,
            "probabilidade_nao_cancelamento": f"{prob_nao_cancelamento:.2f}%",
            "probabilidade_cancelamento": f"{prob_cancelamento:.2f}%",
            "explicacao_inicial": explicacao
        }

        st.session_state["chat_analise"] = []
        st.session_state["scroll_to_result"] = True
        st.session_state["highlight_result"] = True

    st.toast("Análise atualizada com sucesso.", icon="✅")


if "resultado_predicao" in st.session_state:
    resultado = st.session_state["resultado_predicao"]

    st.markdown(
        """
        <div id="resultado-predicao" style="height: 1px; pointer-events: none;"></div>
        """,
        unsafe_allow_html=True
    )

    if resultado["predicao"] == 1:
        badge_class = "result-badge-danger"
        badge_text = "Tendência de cancelamento"
        result_desc = (
            "O modelo identificou um padrão associado a maior risco de cancelamento "
            "com base nos dados informados."
        )
    else:
        badge_class = "result-badge-success"
        badge_text = "Tendência de não cancelamento"
        result_desc = (
            "O modelo identificou um padrão associado a maior probabilidade de manutenção "
            "da reserva com base nos dados informados."
        )

    card_extra_class = "result-card-updated" if st.session_state.get("highlight_result") else ""

    st.markdown(f"""
    <div class="result-card {card_extra_class}">
        <div class="{badge_class}">{badge_text}</div>
        <span class="update-pill">Atualizado às {resultado.get("horario_atualizacao", "--:--:--")}</span>
        <div class="result-title">Resultado da predição</div>
        <div class="result-desc">{result_desc}</div>
    </div>
    """, unsafe_allow_html=True)

    col_prob1, col_prob2 = st.columns(2)

    with col_prob1:
        st.metric(
            "Probabilidade de não cancelamento",
            f"{resultado['prob_nao_cancelamento']:.2f}%"
        )

    with col_prob2:
        st.metric(
            "Probabilidade de cancelamento",
            f"{resultado['prob_cancelamento']:.2f}%"
        )

    with st.expander("Ver dados enviados ao modelo"):
        st.dataframe(resultado["entrada"])

    st.markdown("""
    <div class="section-card">
        <div class="section-title">Explicação do agente inteligente</div>
        <div class="section-subtitle">
            Interpretação gerada pela IA a partir da predição do modelo e dos dados informados.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="explanation-box">
        {resultado["explicacao"]}
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("scroll_to_result"):
        components.html(
            """
            <script>
                setTimeout(() => {
                    const doc = window.parent.document;
                    const target = doc.getElementById("resultado-predicao");

                    if (target) {
                        target.scrollIntoView({
                            behavior: "smooth",
                            block: "start"
                        });

                        setTimeout(() => {
                            window.parent.scrollBy({
                                top: -90,
                                behavior: "smooth"
                            });
                        }, 250);
                    }
                }, 350);
            </script>
            """,
            height=0
        )

        st.session_state["scroll_to_result"] = False
        st.session_state["highlight_result"] = False


if "contexto_analise" in st.session_state:
    st.markdown("""
    <div class="section-card">
        <div class="section-title">Converse com o agente</div>
        <div class="section-subtitle">
            Tire dúvidas sobre a predição, questione os fatores analisados ou peça uma explicação mais simples.
        </div>
    </div>
    """, unsafe_allow_html=True)

    for mensagem in st.session_state.get("chat_analise", []):
        with st.chat_message(mensagem["role"]):
            st.write(mensagem["content"])

    pergunta = st.chat_input("Digite sua dúvida sobre esta análise...")

    if pergunta:
        st.session_state["chat_analise"].append(
            {
                "role": "user",
                "content": pergunta
            }
        )

        with st.chat_message("user"):
            st.write(pergunta)

        with st.chat_message("assistant"):
            with st.spinner("Analisando sua dúvida..."):
                resposta = responder_duvida(
                    pergunta=pergunta,
                    contexto_analise=st.session_state["contexto_analise"],
                    historico_chat=st.session_state["chat_analise"]
                )

                st.write(resposta)

        st.session_state["chat_analise"].append(
            {
                "role": "assistant",
                "content": resposta
            }
        )