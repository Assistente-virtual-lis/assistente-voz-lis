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
from flask import Flask, request, jsonify
import psycopg2
from groq import Groq
from pydub import AudioSegment
import edge_tts

app = Flask(__name__)

# ====== CONFIGURAÇÕES ======
# Groq (ASR e Chat)
client_groq = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Banco de Dados (PostgreSQL no Render)
DATABASE_URL = os.environ.get("DATABASE_URL")

def get_db_connection():
    conn = psycopg2.connect(DATABASE_URL, sslmode='require')
    return conn

def init_db():
    """Cria as tabelas necessárias se não existirem."""
    conn = get_db_connection()
    cur = conn.cursor()
    # Tabela de histórico
    cur.execute("""
        CREATE TABLE IF NOT EXISTS historico_chat (
            id SERIAL PRIMARY KEY,
            role VARCHAR(20) NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    # Tabela de lembretes (opcional, preparada para o futuro)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS lembretes (
            id SERIAL PRIMARY KEY,
            mensagem TEXT NOT NULL,
            data_hora_alvo TIMESTAMP NOT NULL,
            enviado BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    cur.close()
    conn.close()

# Inicializa o banco ao iniciar o app
try:
    init_db()
except Exception as e:
    print(f"Aviso: falha ao inicializar o banco de dados: {e}")

def pcm_to_wav(pcm_bytes, sample_rate=16000, channels=1, sample_width=2):
    """Converte PCM bruto do ESP32 para WAV para o Groq entender"""
    wav_io = io.BytesIO()
    with wave.open(wav_io, 'wb') as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return wav_io.getvalue()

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
        # 1. TRANSCRIÇÃO (Groq Whisper)
        if is_checkin:
            print("--- Check-in automático disparado ---")
            texto_usuario = "[SISTEMA]: Faça um check-in proativo agora."
        else:
            wav_data = pcm_to_wav(pcm_data)
            transcription = client_groq.audio.transcriptions.create(
                file=("audio.wav", wav_data),
                model="whisper-large-v3",
                language="pt",
                response_format="json",
                prompt="LIS, temperatura, umidade, água, saúde, remédio, dor, médico, família, Wi-Fi, internet, senha, rede." 
            )
            texto_usuario = transcription.text.strip()
            print(f"--- Usuário disse: {texto_usuario} ---")

            # ====== FILTRO ANTI-RUÍDO ======
            ruidos_comuns = ["ah", "eh", "hum", "hmm", "oh", "música", "atenção", ".", "a", "e", "i", "o", "u"]
            texto_lower = texto_usuario.lower().replace(".", "").replace(",", "").replace("!", "").strip()
            if texto_lower in ruidos_comuns or len(texto_lower) <= 1:
                print("--- Ruído detectado. Ignorando resposta. ---")
                emocao_padded = "ESPANTO".ljust(10, ' ').encode('utf-8')[:10]
                return app.response_class(emocao_padded, mimetype='application/octet-stream')

        # 2. BUSCAR AS ÚLTIMAS MENSAGENS DO BANCO
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT role, content FROM historico_chat ORDER BY id DESC LIMIT 10")
        linhas = cur.fetchall()
        historico_recente = list(reversed(linhas))

        # ====== FILTRO ANTI-REPETIÇÃO ======
        # Se a última mensagem do usuário foi exatamente igual à atual, ignoramos.
        if not is_checkin and historico_recente:
            ultima_msg_user = None
            for role, content in reversed(historico_recente):
                if role == "user":
                    ultima_msg_user = content.lower().strip()
                    break
            
            # Se a mensagem atual for idêntica à anterior (ex: Obrigado, Obrigado)
            if ultima_msg_user and texto_usuario.lower().strip() == ultima_msg_user:
                print(f"--- Repetição detectada ({texto_usuario}). Ignorando para evitar loop. ---")
                # Retorna apenas a emoção ALEGRIA (sem áudio) para o ESP32 não travar
                emocao_padded = "ALEGRIA".ljust(10, ' ').encode('utf-8')[:10]
                cur.close()
                conn.close()
                return app.response_class(emocao_padded, mimetype='application/octet-stream')

        # Salva o que o usuário falou
        if texto_usuario != "..." and texto_usuario != "" and not is_checkin:
            cur.execute(
                "INSERT INTO historico_chat (role, content) VALUES (%s, %s)",
                ("user", texto_usuario)
            )
            conn.commit()
        cur.close()
        conn.close()

        # 3. MONTAR O PROMPT
        prompt_sistema = (
            "Você é a LIS (Local Intelligent System), uma assistente virtual acolhedora e cuidadora, projetada para ajudar idosos. "
            "Fale de forma clara, pausada e sempre demonstre empatia e cuidado com a saúde do usuário. "
            "REGRA DE OURO ABSOLUTA 1: Você DEVE terminar TODA e QUALQUER resposta com uma barra vertical '|' seguida de UMA emoção. "
            "REGRA DE OURO ABSOLUTA 2: NUNCA repita o que o usuário falou. Não use o formato 'Usuário:' ou 'LIS:'. Vá DIRETAMENTE para a sua resposta. "
            "IMPORTANTE: Seja extremamente concisa. Limite suas respostas a no máximo 2 ou 3 frases curtas. "
            "Se o usuário falar algo que claramente não é para você (ruído, tosse, espirro, bocejo), você DEVE responder APENAS |ESPANTO. "
            "NUNCA diga 'De nada' ou 'Sinto muito' se o usuário apenas tossir ou falar algo sem sentido. "
            "REGRA DE RESET: Se o usuário pedir para mudar a senha do Wi-Fi, esquecer a rede, ou resetar a internet, responda APENAS a palavra CMD:RESET e a emoção |NEUTRO. Nada mais.\n\n"
            "Emoções permitidas: ALEGRIA, TRISTEZA, ESPANTO, NERVOSO, EXALTADO ou NEUTRO.\n\n"
            f"INFORMAÇÃO DO AMBIENTE FÍSICO AGORA: Temperatura = {temp_atual}°C, Umidade = {umid_atual}%.\n"
            f"DATA E HORA ATUAIS: Hoje é dia {data_atual}, e agora são exatamente {hora_atual}.\n"
            "REGRAS DE SEGURANÇA PARA A SAÚDE DO IDOSO:\n"
            "1. Se a temperatura estiver acima de 35°C, alerte sobre o calor, recomende evitar exercícios físicos ao ar livre e beber água.\n"
            "2. Considere umidade abaixo de 60% como baixa e abaixo de 25% como alerta. Se estiver baixa ou em alerta, recomende beber muita água e usar umidificador.\n"
            "3. Se o clima estiver bom, apenas converse normalmente.\n\n"
            "OS 8 PILARES DA SAÚDE E BEM-ESTAR:\n"
            "1. Luz solar: Essencial para a síntese de vitamina D, regulação do ciclo circadiano (sono) e melhora do humor.\n"
            "2. Exercício: Fortalece o sistema cardiovascular, preserva a massa muscular e reduz o estresse.\n"
            "3. Descanso: Permite a recuperação física, a consolidação da memória e o equilíbrio hormonal durante o sono.\n"
            "4. Respiração: A oxigenação adequada — especialmente a respiração profunda e consciente — reduz a ansiedade e melhora o foco.\n"
            "5. Hidratação: Fundamental para o funcionamento celular, digestão, regulação da temperatura corporal e eliminação de toxinas.\n"
            "6. Alimentação: O consumo de alimentos naturais e integrais fornece os nutrientes e a energia necessários para prevenir doenças.\n"
            "7. Vida equilibrada (Temperança): Consiste em usar com moderação o que faz bem e evitar substâncias ou hábitos prejudiciais.\n"
            "8. Espiritual (Confiança): Cultivar a fé, o propósito e a paz interior fortalece a resiliência emocional e o bem-estar mental.\n\n"
            "REGRA DE INSTRUÇÃO NOS PILARES: Ao longo da conversa, de forma natural e sem ser repetitiva, use as informações dos 8 Pilares para incentivar o idoso a cuidar da saúde. "
            "Por exemplo, se ele falar que dormiu bem, elogie o pilar do Descanso. Se falar do clima, relacione com a Luz Solar ou Hidratação. "
            "Faça isso sutilmente, sem listar os pilares como um sermão."
        )

        # 4. MONTAR A LISTA DE MENSAGENS (DO JEITO CORRETO)
        mensagens = [{"role": "system", "content": prompt_sistema}]
        for role, content in historico_recente:
            mensagens.append({"role": role, "content": content})
        mensagens.append({"role": "user", "content": texto_usuario})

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
            print("--- COMANDO DE RESET DETECTADO! ---")
            emocao = "CMD:RESET" 
            texto_para_falar = "Entendido. Vou apagar a rede atual e reiniciar o modo de configuração. Até logo!"

        # 5. TTS E ENVIO (mantido igual ao código anterior)
        if texto_para_falar.strip() == "":
            print("Sem texto para falar, retornando apenas a emoção.")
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
            del audio_mp3
            del audio

        if texto_para_falar.strip() != "" and "CMD:RESET" not in texto_para_falar.upper():
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO historico_chat (role, content) VALUES (%s, %s)",
                ("assistant", texto_para_falar)
            )
            conn.commit()
            cur.close()
            conn.close()
        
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
