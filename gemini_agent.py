import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def explicar_predicao(
    dados_reserva,
    resultado,
    prob_nao_cancelamento,
    prob_cancelamento
):
    if not GEMINI_API_KEY:
        return (
            "A chave da API Gemini não foi configurada. "
            "Configure a variável GEMINI_API_KEY no arquivo .env."
        )

    status = "CANCELADA" if resultado == 1 else "NÃO CANCELADA"

    prompt = f"""
Você é um agente explicador de resultados de Machine Learning.

Contexto:
O modelo foi treinado para prever cancelamento de reservas de hotel.
A variável alvo é booking_status:
- 0 = Not_Canceled
- 1 = Canceled

Resultado previsto pelo modelo:
{status}

Probabilidade de não cancelamento:
{prob_nao_cancelamento:.2f}%

Probabilidade de cancelamento:
{prob_cancelamento:.2f}%

Dados da reserva:
{dados_reserva}

Regras para resposta:
- Responda em português do Brasil.
- Explique o resultado em linguagem simples.
- Não invente informações.
- Não afirme certeza absoluta.
- Diga que é uma estimativa baseada em dados históricos.
- Explique quais dados da reserva podem ter influenciado a previsão.
- Se houver algo aparentemente contraditório, como muitos cancelamentos anteriores e baixa chance de cancelamento, mencione que o modelo pode estar capturando relações estatísticas do conjunto de dados, mas que isso deve ser analisado com cautela.
- Seja objetivo.
"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)

        if response and response.text:
            return response.text

        return "Não foi possível gerar a explicação com o Gemini."

    except Exception as e:
        return f"Erro ao consultar o Gemini: {str(e)}"


def responder_duvida(pergunta, contexto_analise, historico_chat):
    if not GEMINI_API_KEY:
        return (
            "A chave da API Gemini não foi configurada. "
            "Configure a variável GEMINI_API_KEY no arquivo .env."
        )

    historico_formatado = ""

    for mensagem in historico_chat:
        papel = "Usuário" if mensagem["role"] == "user" else "Assistente"
        historico_formatado += f"{papel}: {mensagem['content']}\n"

    prompt = f"""
Você é um agente especialista em explicar predições de Machine Learning para reservas de hotel.

Contexto da análise inicial:
{contexto_analise}

Histórico da conversa:
{historico_formatado}

Pergunta atual do usuário:
{pergunta}

Regras:
- Responda em português do Brasil.
- Use apenas o contexto da análise.
- Não invente dados do dataset.
- Não diga que o modelo está certo com certeza.
- Explique de forma clara, objetiva e didática.
- Caso a pergunta envolva uma aparente contradição, explique que modelos estatísticos podem aprender relações não intuitivas e que a análise deve considerar as métricas e a distribuição dos dados.
"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)

        if response and response.text:
            return response.text

        return "Não foi possível gerar resposta com o Gemini."

    except Exception as e:
        return f"Erro ao consultar o Gemini: {str(e)}"