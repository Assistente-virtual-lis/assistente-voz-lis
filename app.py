#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 16:12:21 2026

@authors: Elias Oliveira Serqueira & Lislei Jorge Patrizzi Martins
@e-mail: elias.serqueira@uftm.edu.br
"""

import os
import io
import wave
import asyncio
import gc
import datetime
import requests
from flask import Flask, request, jsonify
import psycopg2
from groq import Groq
from pydub import AudioSegment
import edge_tts

app = Flask(__name__)

# ====== CONFIGURAÇÕES ======
client_groq = Groq(api_key=os.environ.get("GROQ_API_KEY"))
DATABASE_URL = os.environ.get("DATABASE_URL")
SHEETS_URL = os.environ.get("SHEETS_URL")

# ====== 10 PERGUNTAS DOS 8 PILARES ======
PERGUNTAS_PILAR = [
    {"idx": 0, "pilar": 2, "texto": "Você se exercitou hoje?"},
    {"idx": 1, "pilar": 1, "texto": "Conseguiu beber 2 litros de água?"},
    {"idx": 2, "pilar": 7, "texto": "Conseguiu inspirar e expirar de forma mais profunda pelo menos três vezes ao dia?"},
    {"idx": 3, "pilar": 7, "texto": "Ficou exposto à luz solar por um tempo de 15 a 20 minutos?"},
    {"idx": 4, "pilar": 3, "texto": "Você conseguiu descansar por alguns minutos ao longo do dia?"},
    {"idx": 5, "pilar": 1, "texto": "Você fez três refeições ao longo do dia?"},
    {"idx": 6, "pilar": 1, "texto": "Você fez uso de frutas, verduras, legumes, alimentos ricos em proteínas e carboidrato?"},
    {"idx": 7, "pilar": 6, "texto": "Você exercitou a sua espiritualidade?"},
    {"idx": 8, "pilar": 4, "texto": "Você conseguiu exercitar o seu domínio próprio usando com equilíbrio aquilo que você sabe que faz bem para você e deixando de lado aquilo que você sabe que não faz bem para você?"},
    {"idx": 9, "pilar": 3, "texto": "Você está se programando para dormir antes das 10:00 da noite?"},
]

# Horários de instrução (manhã e tarde) e de perguntas (noite)
HORARIOS_INSTRUCAO = [8, 12]
HORARIOS_PERGUNTA  = [18]

MENSAGENS_INSTRUCAO = {
    8: (
        "Bom dia! Hoje você pode escolher colocar a sua saúde em primeiro lugar. "
        "Programe-se para se exercitar por 30 minutos, ficar exposto ao sol por até 20 minutos "
        "e inspirar e expirar de forma profunda, se possível em um local com ar puro."
    ),
    12: (
        "Boa tarde! Passando para lembrar do seu compromisso com a sua saúde. "
        "Distribua ao longo do dia 2 litros de água, faça uma pausa para descansar "
        "e escolha alimentos naturais no seu almoço."
    ),
}

def get_db_connection():
    return psycopg2.connect(DATABASE_URL, sslmode='require')

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS historico_chat (
            id SERIAL PRIMARY KEY,
            role VARCHAR(20) NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS lembretes (
            id SERIAL PRIMARY KEY,
            mensagem TEXT NOT NULL,
            data_hora_alvo TIMESTAMP NOT NULL,
            enviado BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessao_pilar (
            id SERIAL PRIMARY KEY,
            ativa BOOLEAN DEFAULT FALSE,
            pergunta_atual INT DEFAULT 0,
            iniciada_em TIMESTAMP,
            ultima_interacao TIMESTAMP,
            pilar_atual INT DEFAULT 0,
            tipo VARCHAR(20) DEFAULT 'PERGUNTA'
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS respostas_pilar (
            id SERIAL PRIMARY KEY,
            sessao_id INT,
            pergunta_idx INT,
            pilar INT,
            resposta TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()

try:
    init_db()
except Exception as e:
    print(f"Aviso: falha ao inicializar o banco de dados: {e}")

def pcm_to_wav(pcm_bytes, sample_rate=16000, channels=1, sample_width=2):
    wav_io = io.BytesIO()
    with wave.open(wav_io, 'wb') as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return wav_io.getvalue()

def obter_sessao_ativa():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, pergunta_atual, pilar_atual, iniciada_em, ultima_interacao FROM sessao_pilar WHERE ativa = TRUE ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    cur.close()
    conn.close()
    if row:
        return {"id": row[0], "pergunta_atual": row[1], "pilar_atual": row[2],
                "iniciada_em": row[3], "ultima_interacao": row[4]}
    return None

def tipo_sessao_para_hora(hora):
    if hora in HORARIOS_INSTRUCAO:
        return "INSTRUCAO"
    if hora in HORARIOS_PERGUNTA:
        return "PERGUNTA"
    return None

def deve_iniciar_sessao():
    if obter_sessao_ativa():
        return False
    agora = datetime.datetime.now()
    tipo = tipo_sessao_para_hora(agora.hour)
    if not tipo:
        return False
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT MAX(iniciada_em) FROM sessao_pilar")
    ultima = cur.fetchone()[0]
    cur.close()
    conn.close()
    if ultima and (agora - ultima).total_seconds() < 1800:
        return False
    return tipo

def iniciar_sessao(tipo):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE sessao_pilar SET ativa = FALSE WHERE ativa = TRUE")
    cur.execute(
        "INSERT INTO sessao_pilar (ativa, pergunta_atual, pilar_atual, iniciada_em, ultima_interacao, tipo) "
        "VALUES (%s, 0, %s, NOW(), NOW(), %s) RETURNING id",
        (tipo == "PERGUNTA", PERGUNTAS_PILAR[0]["pilar"], tipo)
    )
    sessao_id = cur.fetchone()[0]
    conn.commit()
    cur.close()
    conn.close()
    return sessao_id

def avancar_sessao(sessao_id, nova_pergunta):
    conn = get_db_connection()
    cur = conn.cursor()
    if nova_pergunta >= len(PERGUNTAS_PILAR):
        cur.execute("UPDATE sessao_pilar SET ativa = FALSE WHERE id = %s", (sessao_id,))
    else:
        cur.execute(
            "UPDATE sessao_pilar SET pergunta_atual = %s, pilar_atual = %s, ultima_interacao = NOW() WHERE id = %s",
            (nova_pergunta, PERGUNTAS_PILAR[nova_pergunta]["pilar"], sessao_id)
        )
    conn.commit()
    cur.close()
    conn.close()

def enviar_para_sheets(pergunta_idx, pilar, resposta):
    """Envia uma resposta para a planilha do Google Sheets."""
    if not SHEETS_URL:
        print("Aviso: SHEETS_URL não configurada. Pulando envio ao Sheets.")
        return
    try:
        frase = PERGUNTAS_PILAR[pergunta_idx]["texto"] if 0 <= pergunta_idx < len(PERGUNTAS_PILAR) else f"Pergunta {pergunta_idx}"
        payload = {
            "sheet": "Saude_BemEstar",
            "idx": str(pergunta_idx),
            "pilar": str(pilar),
            "resp": resposta.lower(),
            "ts": datetime.datetime.now().strftime("%H:%M:%S")
        }
        r = requests.get(SHEETS_URL, params=payload, timeout=10)
        print(f"--- Enviado ao Sheets: status {r.status_code} | resposta: {r.text[:80]} ---")
    except Exception as e:
        print(f"Erro ao enviar para o Sheets: {e}")

def salvar_resposta(sessao_id, pergunta_idx, pilar, resposta):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO respostas_pilar (sessao_id, pergunta_idx, pilar, resposta) VALUES (%s, %s, %s, %s)",
        (sessao_id, pergunta_idx, pilar, resposta)
    )
    conn.commit()
    cur.close()
    conn.close()
    enviar_para_sheets(pergunta_idx, pilar, resposta)

def classificar_resposta(texto):
    try:
        resp = client_groq.chat.completions.create(
            messages=[
                {"role": "system", "content": "Você é um classificador. Responda APENAS com uma palavra: SIM, NAO ou INVALIDA."},
                {"role": "user", "content": f"A frase do idoso é: '{texto}'. Ela é uma resposta afirmativa (sim), negativa (não) ou inválida?"}
            ],
            model="openai/gpt-oss-120b",
            temperature=0.0,
            max_tokens=10
        )
        return resp.choices[0].message.content.strip().upper()
    except:
        return "INVALIDA"

def gerar_audio_pergunta(pergunta_idx):
    texto = PERGUNTAS_PILAR[pergunta_idx]["texto"]
    return gerar_audio_texto(texto)

def gerar_audio_texto(texto):
    voice = "pt-BR-FranciscaNeural"
    async def gerar():
        communicate = edge_tts.Communicate(texto, voice)
        audio_bytes = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes += chunk["data"]
        return audio_bytes
    audio_mp3 = asyncio.run(gerar())
    audio = AudioSegment.from_file(io.BytesIO(audio_mp3), format="mp3")
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio = audio - 12
    return audio.raw_data

@app.route('/transcrever', methods=['POST'])
def transcrever_audio():
    pcm_data = request.data
    if not pcm_data:
        return jsonify({"erro": "Nenhum áudio recebido"}), 400

    temp_atual = request.headers.get("X-Temperatura", "Desconhecida")
    umid_atual = request.headers.get("X-Umidade", "Desconhecida")
    hora_atual = request.headers.get("X-Hora", "Desconhecida")
    data_atual = request.headers.get("X-Data", "Desconhecida")
    is_checkin = request.headers.get("X-Checkin-Automatico") == "true"

    try:
        # ====== 1. TRANSCRIÇÃO ======
        if is_checkin:
            print("--- Check-in automático disparado ---")
            texto_usuario = None
        else:
            wav_data = pcm_to_wav(pcm_data)
            transcription = client_groq.audio.transcriptions.create(
                file=("audio.wav", wav_data),
                model="whisper-large-v3",
                language="pt",
                response_format="json",
                prompt="LIS, temperatura, umidade, água, saúde, remédio, dor, médico, família, Wi-Fi, internet, senha, rede, sim, não."
            )
            texto_usuario = transcription.text.strip()
            print(f"--- Usuário disse: {texto_usuario} ---")

            ruidos = ["ah", "eh", "hum", "hmm", "oh", "música", "atenção", ".", "a", "e", "i", "o", "u"]
            texto_lower = texto_usuario.lower().replace(".", "").replace(",", "").replace("!", "").strip()
            if texto_lower in ruidos or len(texto_lower) <= 1:
                print("--- Ruído detectado. Ignorando. ---")
                emocao_padded = "ESPANTO".ljust(10, ' ').encode('utf-8')[:10]
                return app.response_class(emocao_padded, mimetype='application/octet-stream')

        # ====== 2. LÓGICA DE SESSÃO ======
        sessao = obter_sessao_ativa()

        if is_checkin and not sessao:
            tipo = deve_iniciar_sessao()
            if tipo == "INSTRUCAO":
                sessao_id = iniciar_sessao("INSTRUCAO")
                print(f"--- SESSÃO DE INSTRUÇÃO (id={sessao_id}) ---")
                agora = datetime.datetime.now()
                msg = MENSAGENS_INSTRUCAO.get(agora.hour, "Cuide bem da sua saúde hoje!")
                pcm_msg = gerar_audio_texto(msg)
                emocao_padded = "ALEGRIA".ljust(10, ' ').encode('utf-8')[:10]
                return app.response_class(emocao_padded + pcm_msg, mimetype='application/octet-stream')
            elif tipo == "PERGUNTA":
                sessao_id = iniciar_sessao("PERGUNTA")
                print(f"--- SESSÃO DE PERGUNTAS (id={sessao_id}) ---")
                pcm_pergunta = gerar_audio_pergunta(0)
                emocao_padded = "NEUTRO".ljust(10, ' ').encode('utf-8')[:10]
                return app.response_class(emocao_padded + pcm_pergunta, mimetype='application/octet-stream')

        if sessao and texto_usuario and not is_checkin:
            pergunta_idx = sessao["pergunta_atual"]
            pilar_atual = sessao["pilar_atual"]
            classificacao = classificar_resposta(texto_usuario)
            print(f"--- Classificação da resposta: {classificacao} ---")

            if classificacao in ("SIM", "NAO"):
                salvar_resposta(sessao["id"], pergunta_idx, pilar_atual, classificacao)
                prox = pergunta_idx + 1
                if prox >= len(PERGUNTAS_PILAR):
                    avancar_sessao(sessao["id"], prox)
                    texto_final = "Parabéns! Você concluiu todas as perguntas de hoje. Obrigado por cuidar da sua saúde!"
                    pcm_final = gerar_audio_texto(texto_final)
                    emocao_padded = "ALEGRIA".ljust(10, ' ').encode('utf-8')[:10]
                    return app.response_class(emocao_padded + pcm_final, mimetype='application/octet-stream')
                else:
                    avancar_sessao(sessao["id"], prox)
                    pcm_pergunta = gerar_audio_pergunta(prox)
                    emocao_padded = "NEUTRO".ljust(10, ' ').encode('utf-8')[:10]
                    return app.response_class(emocao_padded + pcm_pergunta, mimetype='application/octet-stream')
            else:
                pcm_pergunta = gerar_audio_pergunta(pergunta_idx)
                emocao_padded = "NEUTRO".ljust(10, ' ').encode('utf-8')[:10]
                return app.response_class(emocao_padded + pcm_pergunta, mimetype='application/octet-stream')

        # ====== 3. CONVERSA NORMAL ======
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT role, content FROM historico_chat ORDER BY id DESC LIMIT 10")
        historico_recente = list(reversed(cur.fetchall()))

        if not is_checkin and historico_recente:
            ultima_msg_user = None
            for role, content in reversed(historico_recente):
                if role == "user":
                    ultima_msg_user = content.lower().strip()
                    break
            if ultima_msg_user and texto_usuario.lower().strip() == ultima_msg_user:
                print("--- Repetição detectada. Ignorando. ---")
                emocao_padded = "ALEGRIA".ljust(10, ' ').encode('utf-8')[:10]
                cur.close(); conn.close()
                return app.response_class(emocao_padded, mimetype='application/octet-stream')

        if texto_usuario and not is_checkin:
            cur.execute("INSERT INTO historico_chat (role, content) VALUES (%s, %s)", ("user", texto_usuario))
            conn.commit()
        cur.close(); conn.close()

        prompt_sistema = (
            "Você é a LIS (Local Intelligent System), uma assistente virtual acolhedora e cuidadora, projetada para ajudar idosos. "
            "Fale de forma clara, pausada e sempre demonstre empatia e cuidado com a saúde do usuário. "
            "REGRA DE OURO ABSOLUTA 1: Você DEVE terminar TODA e QUALQUER resposta com uma barra vertical '|' seguida de UMA emoção. "
            "REGRA DE OURO ABSOLUTA 2: NUNCA repita o que o usuário falou. Vá DIRETAMENTE para a sua resposta. "
            "IMPORTANTE: Seja extremamente concisa. Limite suas respostas a no máximo 2 ou 3 frases curtas. "
            "Se o usuário falar algo que claramente não é para você (ruído, tosse, espirro), responda APENAS |ESPANTO. "
            "REGRA DE RESET: Se o usuário pedir para mudar a senha do Wi-Fi, esquecer a rede, ou resetar a internet, responda APENAS a palavra CMD:RESET e a emoção |NEUTRO.\n\n"
            "Emoções permitidas: ALEGRIA, TRISTEZA, ESPANTO, NERVOSO, EXALTADO ou NEUTRO.\n\n"
            f"INFORMAÇÃO DO AMBIENTE FÍSICO AGORA: Temperatura = {temp_atual}°C, Umidade = {umid_atual}%.\n"
            f"DATA E HORA ATUAIS: Hoje é dia {data_atual}, e agora são exatamente {hora_atual}.\n"
            "REGRAS DE SEGURANÇA PARA A SAÚDE DO IDOSO:\n"
            "1. Se a temperatura estiver acima de 35°C, alerte sobre o calor e recomende beber água.\n"
            "2. Considere umidade abaixo de 60% como baixa e abaixo de 25% como alerta.\n\n"
            "OS 8 PILARES DA SAÚDE E BEM-ESTAR:\n"
            "1. Luz solar: Essencial para a síntese de vitamina D, regulação do sono e melhora do humor.\n"
            "2. Exercício: Fortalece o sistema cardiovascular, preserva a massa muscular e reduz o estresse.\n"
            "3. Descanso: Permite a recuperação física e o equilíbrio hormonal durante o sono.\n"
            "4. Respiração: A oxigenação adequada reduz a ansiedade e melhora o foco.\n"
            "5. Hidratação: Fundamental para o funcionamento celular e eliminação de toxinas.\n"
            "6. Alimentação: Alimentos naturais fornecem os nutrientes necessários para prevenir doenças.\n"
            "7. Vida equilibrada (Temperança): Usar com moderação o que faz bem e evitar hábitos prejudiciais.\n"
            "8. Espiritual (Confiança): Cultivar a fé e o propósito fortalece a resiliência emocional.\n\n"
            "REGRA DE INSTRUÇÃO NOS PILARES: Ao longo da conversa, use os 8 Pilares de forma natural para incentivar o idoso, sem listá-los como um sermão."
        )

        mensagens = [{"role": "system", "content": prompt_sistema}]
        for role, content in historico_recente:
            mensagens.append({"role": role, "content": content})
        if texto_usuario:
            mensagens.append({"role": "user", "content": texto_usuario})
        else:
            mensagens.append({"role": "user", "content": "[SISTEMA]: Faça um check-in proativo agora."})

        chat_completion = client_groq.chat.completions.create(
            messages=mensagens,
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=500
        )
        texto_completo = chat_completion.choices[0].message.content
        print(f"--- O Groq respondeu: {texto_completo} ---")

        if '|' in texto_completo:
            texto_para_falar, emocao = texto_completo.rsplit('|', 1)
        else:
            texto_para_falar = texto_completo
            emocao = "NEUTRO"

        if "CMD:RESET" in texto_para_falar.upper():
            emocao = "CMD:RESET"
            texto_para_falar = "Entendido. Vou apagar a rede atual e reiniciar o modo de configuração. Até logo!"

        # ====== 4. TTS ======
        if texto_para_falar.strip() == "":
            pcm_16k = b""
        else:
            voice = "pt-BR-FranciscaNeural"
            async def gerar_audio():
                communicate = edge_tts.Communicate(texto_para_falar, voice)
                audio_bytes = b""
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_bytes += chunk["data"]
                return audio_bytes
            audio_mp3 = asyncio.run(gerar_audio())
            if not audio_mp3:
                return jsonify({"status": "erro", "detalhes": "TTS nao retornou audio"}), 500
            audio = AudioSegment.from_file(io.BytesIO(audio_mp3), format="mp3")
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            audio = audio - 12
            silencio = AudioSegment.silent(duration=150, frame_rate=16000).set_channels(1).set_sample_width(2)
            audio = audio + silencio
            pcm_16k = audio.raw_data
            del audio_mp3; del audio

        if texto_para_falar.strip() != "" and "CMD:RESET" not in texto_para_falar.upper():
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("INSERT INTO historico_chat (role, content) VALUES (%s, %s)", ("assistant", texto_para_falar))
            conn.commit()
            cur.close(); conn.close()

        emocao_padded = emocao.ljust(10, ' ').encode('utf-8')[:10]
        payload_final = emocao_padded + pcm_16k
        gc.collect()
        return app.response_class(payload_final, mimetype='application/octet-stream')

    except Exception as e:
        print(f"ERRO NO SERVIDOR: {e}")
        erro_str = str(e)
        if "429" in erro_str or "rate limit" in erro_str.lower():
            return jsonify({"status": "erro", "detalhes": "Cota de uso da IA excedida. Tente novamente mais tarde."}), 429
        return jsonify({"status": "erro", "detalhes": erro_str}), 500

@app.route('/')
def health_check():
    return "LIS está online e operacional!", 200

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
