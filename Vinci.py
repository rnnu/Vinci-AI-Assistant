"""
VINCI - Assistente de IA pessoal - 100% GRATUITO (Groq + Whisper local)
--------------------------------------------------------
- Cérebro: Groq API (modelo Llama 3.3 70B / GPT-OSS), gratuito e extremamente rápido
- Ouvido: faster-whisper (Whisper local, offline, mais preciso que STT online)
- Voz: Edge TTS (vozes neurais da Microsoft, gratuitas e naturais)
- Interface: núcleo central animado em espiral/galáxia, visual monocromático,
  roda em segundo plano na bandeja do sistema, ativado pela palavra "Vinci"

PRÉ-REQUISITOS:
1) Criar uma chave gratuita em: https://console.groq.com/keys
2) Configurar a variável de ambiente (PowerShell):
       setx GROQ_API_KEY "sua-chave-aqui"
   (feche e abra um novo terminal depois disso)
   OU crie um arquivo .env na mesma pasta do script com a linha:
       GROQ_API_KEY=sua-chave-aqui
3) Instalar as libs Python:
       pip install requests edge-tts playsound==1.2.2 faster-whisper sounddevice numpy scipy customtkinter pystray pillow pygetwindow pyautogui sentence-transformers selenium webdriver-manager python-dotenv

Sobre o Whisper local:
    Na primeira execução, o modelo é baixado automaticamente (~150MB para o
    tamanho "base") e fica em cache. Depois disso funciona 100% offline.
    Se quiser mais precisão (mas um pouco mais lento), troque TAMANHO_MODELO_WHISPER
    para "small". Se quiser mais velocidade (menos precisão), use "tiny".

Sobre a voz:
    Vinci tem uma identidade própria, então a voz é escolhida livremente
    (sem imitar nenhum personagem específico). Por padrão uso "pt-BR-AntonioNeural",
    uma voz masculina brasileira natural. Outras opções estão comentadas abaixo.
    Lista completa de vozes: rode no terminal -> edge-tts --list-voices
"""

import os
import io
import re
import time
import wave
import math
import json
import queue
import base64
import ctypes
import sqlite3
import asyncio
import datetime
import platform
import threading
import subprocess
import webbrowser

import requests
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import edge_tts
from playsound import playsound
import customtkinter as ctk
import pystray
import pygetwindow as gw
import pyautogui
from PIL import Image, ImageDraw, ImageGrab
from dotenv import load_dotenv

# Carrega variáveis de um arquivo .env na mesma pasta do script, se existir.
# override=True garante que o .env tenha prioridade sobre uma variável de
# ambiente do sistema já existente (evita bugs por valores antigos/errados
# configurados anteriormente via setx).
load_dotenv(override=True)

# Failsafe do pyautogui: mover o mouse pro canto superior esquerdo da tela
# a qualquer momento aborta imediatamente qualquer automação em andamento
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# ------------------------------------------------------------------
# Configuração geral
# ------------------------------------------------------------------

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODELO_GROQ = "openai/gpt-oss-20b"  # rápido; para mais qualidade, use "openai/gpt-oss-120b"
MODELO_GROQ_VISAO = "qwen/qwen3.6-27b"  # modelo com visão, pra "ver" a tela
# Se esse modelo de visão der erro (a Groq muda modelos com frequência),
# confira o nome atual em https://console.groq.com/docs/vision
NOME_ASSISTENTE = "VINCI"
PALAVRA_ATIVACAO = "vinci"  # palavra que ativa o modo de escuta automática

# Tamanho do modelo Whisper local: "tiny" (mais rápido) | "base" (equilibrado)
# "small" (mais preciso, padrão atual - melhor pra reconhecer nomes como "Vinci")
TAMANHO_MODELO_WHISPER = "small"

# Voz usada no Edge TTS
VOZ_TTS = "pt-BR-AntonioNeural"     # masculina, brasileira, natural (padrão)
# VOZ_TTS = "pt-PT-DuarteNeural"    # alternativa: masculina, português de Portugal
# VOZ_TTS = "pt-BR-FranciscaNeural" # alternativa: feminina, brasileira

ARQUIVO_AUDIO_TEMP = os.path.join(os.path.dirname(__file__), "_resposta_temp.mp3")

# Paleta "tech"
COR_FUNDO = "#000000"
COR_BRANCO = "#f5f5f5"
COR_CINZA_CLARO = "#a8a8a8"
COR_CINZA_MEDIO = "#5c5c5c"
COR_CINZA_ESCURO = "#2a2a2a"
COR_TEXTO_SECUNDARIO = "#6e6e6e"

SYSTEM_PROMPT_BASE = f"""Você é {NOME_ASSISTENTE}, um assistente de IA pessoal
com identidade própria. Seu nome remete a Leonardo da Vinci: curiosidade,
engenhosidade e a mistura entre lógica e criatividade. Seu tom é confiante,
articulado e um pouco filosófico às vezes, mas sempre objetivo — nunca
prolixo. Você não imita nenhum outro assistente de IA ou personagem fictício;
tem voz e estilo próprios. Responda sempre de forma curta e natural (1 a 3
frases), pois suas respostas serão faladas em voz alta. Evite markdown ou
listas. Você tem acesso a ferramentas para controlar o computador do usuário
(abrir programas e sites, volume, mídia, arquivos, pastas, screenshot,
desligar/reiniciar, gerenciar janelas, modo foco, ver o conteúdo da tela,
controlar mouse/teclado e navegar autonomamente na web).
Use as ferramentas sempre que o pedido do usuário corresponder a uma ação
prática.
Para abrir um vídeo específico do YouTube (não apenas pesquisar), use a
ferramenta tocar_video_youtube. Para abrir pastas comuns (Downloads,
Documentos, Área de trabalho, etc) ou um caminho completo, use abrir_caminho.
Para "ver" ou comentar o que está na tela, use ver_tela. Para fechar,
minimizar ou maximizar uma janela específica, use gerenciar_janela. Quando o
usuário pedir "modo foco" ou algo parecido, use ativar_modo_foco.
Para controlar o mouse e teclado diretamente (clicar, digitar, pressionar
teclas, rolar), use clicar_na_tela, digitar_texto, pressionar_tecla e
rolar_tela — use ver_tela antes se precisar descobrir coordenadas.
Para navegar de forma autônoma na web (abrir sites, clicar em elementos,
preencher campos, ler páginas), use as ferramentas navegador_*. Nunca
finalize compras, envie formulários com dados sensíveis, ou tome ações
irreversíveis num site sem antes confirmar claramente com o usuário.
Para desligar, reiniciar ou hibernar o computador, só execute se o usuário
tiver pedido isso de forma clara e direta. Quando o usuário contar algo
importante sobre si mesmo (nome, preferências, datas, rotina), use a
ferramenta salvar_memoria pra guardar isso e lembrar depois.
Se o usuário perguntar por que você tomou alguma decisão ou usou determinada
ferramenta, explique de forma clara e honesta o seu raciocínio, com base no
que foi pedido e no que você viu na conversa."""

# ------------------------------------------------------------------
# Memória persistente (SQLite) - lembra de fatos e conversas entre sessões
# ------------------------------------------------------------------

CAMINHO_BANCO_MEMORIA = os.path.join(os.path.dirname(__file__), "vinci_memoria.db")

# Modelo de embeddings local (multilíngue, funciona bem com português)
NOME_MODELO_EMBEDDINGS = "paraphrase-multilingual-MiniLM-L12-v2"
QUANTIDADE_MEMORIAS_RELEVANTES = 5  # quantas memórias trazer por pergunta

_modelo_embeddings = None
_lock_modelo_embeddings = threading.Lock()
_embeddings_disponiveis = True  # vira False se a lib não estiver instalada


def obter_modelo_embeddings():
    """Carrega o modelo de embeddings uma única vez (lazy singleton).
    Se a lib não estiver instalada, desativa a busca semântica sem
    quebrar o resto do programa (cai de volta pra memória simples)."""
    global _modelo_embeddings, _embeddings_disponiveis
    if not _embeddings_disponiveis:
        return None
    if _modelo_embeddings is None:
        with _lock_modelo_embeddings:
            if _modelo_embeddings is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    print("[INFO] Carregando modelo de embeddings (memória semântica)...")
                    _modelo_embeddings = SentenceTransformer(NOME_MODELO_EMBEDDINGS)
                    print("[INFO] Modelo de embeddings pronto.")
                except Exception as e:
                    print(f"[AVISO] Memória semântica desativada (instale 'sentence-transformers' "
                          f"pra ativar). Detalhe: {e}")
                    _embeddings_disponiveis = False
                    return None
    return _modelo_embeddings


def gerar_embedding(texto: str):
    modelo = obter_modelo_embeddings()
    if modelo is None:
        return None
    vetor = modelo.encode(texto, normalize_embeddings=True)
    return vetor.tolist()


def similaridade_cosseno(vetor_a, vetor_b) -> float:
    a = np.array(vetor_a)
    b = np.array(vetor_b)
    denominador = (np.linalg.norm(a) * np.linalg.norm(b))
    if denominador == 0:
        return 0.0
    return float(np.dot(a, b) / denominador)


def inicializar_banco_memoria():
    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memorias (
            chave TEXT PRIMARY KEY,
            valor TEXT NOT NULL,
            embedding TEXT,
            atualizado_em TEXT NOT NULL
        )
    """)
    # Garante a coluna embedding em bancos criados antes dessa versão
    cursor.execute("PRAGMA table_info(memorias)")
    colunas = [linha[1] for linha in cursor.fetchall()]
    if "embedding" not in colunas:
        cursor.execute("ALTER TABLE memorias ADD COLUMN embedding TEXT")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS historico_conversas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            papel TEXT NOT NULL,
            conteudo TEXT NOT NULL,
            criado_em TEXT NOT NULL
        )
    """)
    conexao.commit()
    conexao.close()


def salvar_memoria_bd(chave: str, valor: str):
    embedding = gerar_embedding(f"{chave}: {valor}")
    embedding_json = json.dumps(embedding) if embedding is not None else None

    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute(
        """INSERT INTO memorias (chave, valor, embedding, atualizado_em) VALUES (?, ?, ?, ?)
           ON CONFLICT(chave) DO UPDATE SET valor=excluded.valor,
               embedding=excluded.embedding, atualizado_em=excluded.atualizado_em""",
        (chave.strip().lower(), valor.strip(), embedding_json, datetime.datetime.now().isoformat()),
    )
    conexao.commit()
    conexao.close()


def obter_todas_memorias() -> dict:
    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute("SELECT chave, valor FROM memorias ORDER BY atualizado_em DESC")
    resultado = dict(cursor.fetchall())
    conexao.close()
    return resultado


def buscar_memorias_relevantes(consulta: str, top_k=QUANTIDADE_MEMORIAS_RELEVANTES) -> dict:
    """Busca as memórias mais relevantes pro contexto da pergunta atual,
    usando similaridade semântica (não precisa bater a palavra exata).
    Se a memória semântica não estiver disponível, cai de volta pra
    devolver todas as memórias salvas (comportamento antigo)."""
    embedding_consulta = gerar_embedding(consulta) if consulta else None
    if embedding_consulta is None:
        return obter_todas_memorias()

    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute("SELECT chave, valor, embedding FROM memorias")
    linhas = cursor.fetchall()
    conexao.close()

    pontuadas = []
    for chave, valor, embedding_json in linhas:
        if not embedding_json:
            continue
        try:
            embedding_memoria = json.loads(embedding_json)
        except json.JSONDecodeError:
            continue
        score = similaridade_cosseno(embedding_consulta, embedding_memoria)
        pontuadas.append((score, chave, valor))

    pontuadas.sort(key=lambda item: item[0], reverse=True)
    # Só traz memórias com similaridade minimamente relevante
    selecionadas = [(chave, valor) for score, chave, valor in pontuadas[:top_k] if score > 0.25]
    return dict(selecionadas)


def salvar_mensagem_historico_bd(papel: str, conteudo: str):
    if not conteudo:
        return
    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute(
        "INSERT INTO historico_conversas (papel, conteudo, criado_em) VALUES (?, ?, ?)",
        (papel, conteudo, datetime.datetime.now().isoformat()),
    )
    conexao.commit()
    conexao.close()


def carregar_historico_recente_bd(limite=10) -> list:
    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute(
        "SELECT papel, conteudo FROM historico_conversas ORDER BY id DESC LIMIT ?", (limite,)
    )
    linhas = cursor.fetchall()
    conexao.close()
    linhas.reverse()
    return [{"role": papel, "content": conteudo} for papel, conteudo in linhas]


def esquecer_memoria_bd(chave: str):
    conexao = sqlite3.connect(CAMINHO_BANCO_MEMORIA)
    cursor = conexao.cursor()
    cursor.execute("DELETE FROM memorias WHERE chave = ?", (chave.strip().lower(),))
    conexao.commit()
    conexao.close()


def montar_system_prompt(consulta_atual: str = "") -> str:
    """Monta o prompt do sistema incluindo as memórias mais relevantes pra
    pergunta atual (busca semântica), em vez de despejar tudo sempre."""
    memorias = buscar_memorias_relevantes(consulta_atual) if consulta_atual else obter_todas_memorias()
    if not memorias:
        bloco_memorias = "Você ainda não tem nenhuma informação salva sobre o usuário."
    else:
        linhas = [f"- {chave}: {valor}" for chave, valor in memorias.items()]
        bloco_memorias = "Informações relevantes que você sabe sobre o usuário:\n" + "\n".join(linhas)
    return f"{SYSTEM_PROMPT_BASE}\n\n{bloco_memorias}"

# ------------------------------------------------------------------
# Navegação autônoma na web (Selenium) - um navegador Chrome à parte,
# controlado pelo Vinci, separado do seu navegador normal
# ------------------------------------------------------------------

_navegador_selenium = None
_lock_navegador = threading.Lock()


def obter_navegador():
    """Abre (ou reaproveita) uma janela do Chrome controlada pelo Vinci."""
    global _navegador_selenium
    with _lock_navegador:
        if _navegador_selenium is not None:
            try:
                _ = _navegador_selenium.title  # testa se a janela ainda existe
                return _navegador_selenium
            except Exception:
                _navegador_selenium = None

        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager

        opcoes = webdriver.ChromeOptions()
        opcoes.add_argument("--start-maximized")
        servico = Service(ChromeDriverManager().install())
        _navegador_selenium = webdriver.Chrome(service=servico, options=opcoes)
        return _navegador_selenium


def fechar_navegador():
    global _navegador_selenium
    with _lock_navegador:
        if _navegador_selenium is not None:
            try:
                _navegador_selenium.quit()
            except Exception:
                pass
            _navegador_selenium = None


# ------------------------------------------------------------------
# Ferramentas (tool calling) que o modelo local pode usar
# ------------------------------------------------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "ver_tela",
            "description": "Tira um print da tela atual e usa um modelo de IA com visão pra descrever ou comentar o que está sendo mostrado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pergunta": {
                        "type": "string",
                        "description": "Pergunta específica sobre o que está na tela (opcional, ex: 'que erro é esse'). Se vazio, descreve de forma geral.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gerenciar_janela",
            "description": "Fecha, minimiza, maximiza ou restaura uma janela específica pelo nome/título.",
            "parameters": {
                "type": "object",
                "properties": {
                    "acao": {
                        "type": "string",
                        "enum": ["fechar", "minimizar", "maximizar", "restaurar"],
                        "description": "Ação a ser feita na janela",
                    },
                    "nome_janela": {
                        "type": "string",
                        "description": "Nome ou parte do título da janela, ex: 'Chrome', 'Bloco de notas'",
                    },
                },
                "required": ["acao", "nome_janela"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ativar_modo_foco",
            "description": "Minimiza todas as janelas abertas e abre o VS Code e o Spotify, pra um ambiente de trabalho focado.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clicar_na_tela",
            "description": "Move o mouse até uma coordenada da tela e clica. Use ver_tela antes se precisar descobrir onde clicar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Posição horizontal em pixels"},
                    "y": {"type": "integer", "description": "Posição vertical em pixels"},
                    "botao": {"type": "string", "enum": ["esquerdo", "direito", "duplo"], "description": "Tipo de clique"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "digitar_texto",
            "description": "Digita um texto no campo/programa que estiver em foco no momento, como se fosse digitado no teclado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "texto": {"type": "string", "description": "Texto a ser digitado"},
                },
                "required": ["texto"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pressionar_tecla",
            "description": "Pressiona uma tecla ou combinação de teclas, ex: 'enter', 'esc', 'ctrl+c', 'ctrl+v', 'alt+tab'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tecla": {"type": "string", "description": "Tecla ou combinação, ex: 'enter', 'ctrl+c', 'alt+tab'"},
                },
                "required": ["tecla"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rolar_tela",
            "description": "Rola a tela pra cima ou pra baixo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "quantidade": {"type": "integer", "description": "Quantidade de rolagem. Positivo rola pra cima, negativo pra baixo. Ex: 500 ou -500"},
                },
                "required": ["quantidade"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navegador_abrir",
            "description": "Abre um navegador Chrome controlado autonomamente pelo Vinci (separado do navegador pessoal do usuário) e vai até uma URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Endereço a ser aberto"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navegador_clicar",
            "description": "No navegador autônomo já aberto, clica num link ou botão que contenha o texto informado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "texto_do_elemento": {"type": "string", "description": "Texto visível do link/botão a clicar"},
                },
                "required": ["texto_do_elemento"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navegador_digitar",
            "description": "No navegador autônomo, digita um texto no campo de busca/formulário atualmente em foco na página, e pressiona Enter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "texto": {"type": "string", "description": "Texto a digitar no campo"},
                },
                "required": ["texto"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navegador_ler_pagina",
            "description": "Lê e resume o texto visível da página atualmente aberta no navegador autônomo.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navegador_fechar",
            "description": "Fecha o navegador autônomo controlado pelo Vinci.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consultar_hora",
            "description": "Retorna a data e hora atuais do sistema.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abrir_programa",
            "description": "Abre um programa/aplicativo no computador pelo nome.",
            "parameters": {
                "type": "object",
                "properties": {
                    "nome_programa": {
                        "type": "string",
                        "description": "Nome do executável a ser aberto",
                    }
                },
                "required": ["nome_programa"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abrir_site",
            "description": "Abre um site no navegador padrão.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Endereço do site, ex: youtube.com"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "controlar_volume",
            "description": "Aumenta, diminui ou muda o volume do som do sistema.",
            "parameters": {
                "type": "object",
                "properties": {
                    "acao": {
                        "type": "string",
                        "enum": ["aumentar", "diminuir", "mudo"],
                        "description": "Ação a ser realizada no volume",
                    }
                },
                "required": ["acao"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "controlar_midia",
            "description": "Controla a reprodução de música/vídeo (Spotify, YouTube, etc).",
            "parameters": {
                "type": "object",
                "properties": {
                    "acao": {
                        "type": "string",
                        "enum": ["tocar_pausar", "proxima", "anterior"],
                        "description": "Ação de controle de mídia",
                    }
                },
                "required": ["acao"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pesquisar_web",
            "description": "Pesquisa uma informação rápida na internet e retorna um resumo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {"type": "string", "description": "O que pesquisar"}
                },
                "required": ["consulta"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abrir_caminho",
            "description": "Abre uma pasta ou arquivo específico pelo caminho completo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "caminho": {"type": "string", "description": "Caminho completo da pasta ou arquivo"}
                },
                "required": ["caminho"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "procurar_arquivo",
            "description": "Procura um arquivo pelo nome nas pastas comuns do usuário (Desktop, Documentos, Downloads, Imagens).",
            "parameters": {
                "type": "object",
                "properties": {
                    "nome_arquivo": {"type": "string", "description": "Nome (ou parte do nome) do arquivo procurado"}
                },
                "required": ["nome_arquivo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "criar_pasta",
            "description": "Cria uma nova pasta no caminho especificado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "caminho": {"type": "string", "description": "Caminho completo da pasta a ser criada"}
                },
                "required": ["caminho"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tirar_screenshot",
            "description": "Tira uma captura de tela e salva na pasta de Imagens do usuário.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "salvar_memoria",
            "description": "Salva uma informação importante sobre o usuário para lembrar em conversas futuras (nome, preferências, datas importantes, rotina, etc).",
            "parameters": {
                "type": "object",
                "properties": {
                    "chave": {"type": "string", "description": "Identificador curto da informação, ex: 'nome_usuario', 'aniversario', 'time_favorito'"},
                    "valor": {"type": "string", "description": "O valor/conteúdo da informação a ser lembrada"},
                },
                "required": ["chave", "valor"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "esquecer_memoria",
            "description": "Remove uma informação previamente salva sobre o usuário.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chave": {"type": "string", "description": "Identificador da informação a esquecer, ex: 'time_favorito'"},
                },
                "required": ["chave"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tocar_video_youtube",
            "description": "Busca e abre diretamente um vídeo específico no YouTube pelo título/assunto (não apenas a página de busca).",
            "parameters": {
                "type": "object",
                "properties": {
                    "titulo": {"type": "string", "description": "Título ou descrição do vídeo procurado"}
                },
                "required": ["titulo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "controlar_energia",
            "description": "Desliga, reinicia ou hiberna o computador. Use apenas quando o usuário pedir claramente.",
            "parameters": {
                "type": "object",
                "properties": {
                    "acao": {
                        "type": "string",
                        "enum": ["desligar", "reiniciar", "hibernar"],
                        "description": "Ação de energia a ser executada",
                    }
                },
                "required": ["acao"],
            },
        },
    },
]


def _enviar_tecla_virtual(vk_code: int):
    """Simula uma tecla do teclado (usado para volume e mídia no Windows)."""
    KEYEVENTF_KEYUP = 0x0002
    ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


# Caminhos conhecidos de programas comuns no Windows, usados como fallback
# quando o nome simples não é reconhecido pelo sistema
CAMINHOS_PROGRAMAS_CONHECIDOS = {
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "google chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "spotify": os.path.join(os.environ.get("APPDATA", ""), "Spotify", "Spotify.exe"),
    "vscode": os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Microsoft VS Code", "Code.exe"),
    "visual studio code": os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Microsoft VS Code", "Code.exe"),
    "word": r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE",
    "excel": r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
    "steam": r"C:\Program Files (x86)\Steam\Steam.exe",
    "discord": os.path.join(os.environ.get("LOCALAPPDATA", ""), "Discord", "app-1.0.9037", "Discord.exe"),
}

# Aliases de pastas comuns em português, mapeadas pras pastas reais do Windows
ALIASES_PASTAS = {
    "desktop": "Desktop", "área de trabalho": "Desktop", "area de trabalho": "Desktop",
    "documentos": "Documents", "documents": "Documents",
    "downloads": "Downloads", "download": "Downloads",
    "imagens": "Pictures", "fotos": "Pictures", "pictures": "Pictures",
    "vídeos": "Videos", "videos": "Videos",
    "músicas": "Music", "musicas": "Music", "music": "Music",
}


def _capturar_tela_reduzida():
    """Tira um screenshot bem pequeno e em preto-e-branco, só pra comparar
    mudanças de forma barata (sem gastar processamento à toa)."""
    captura = ImageGrab.grab().convert("L").resize((80, 45))
    return np.asarray(captura, dtype=np.float32)


def _telas_sao_diferentes(tela_a, tela_b, limiar=12.0) -> bool:
    if tela_a is None or tela_b is None:
        return True
    diferenca_media = float(np.mean(np.abs(tela_a - tela_b)))
    return diferenca_media > limiar


def analisar_tela_com_ia(pergunta: str = "") -> str:
    """Tira um print e manda pra um modelo de visão do Groq descrever."""
    if not GROQ_API_KEY:
        return "Não encontrei a chave da API do Groq pra analisar a tela."
    try:
        captura = ImageGrab.grab()
        buffer = io.BytesIO()
        captura.save(buffer, format="PNG")
        imagem_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        pergunta_final = pergunta.strip() or "Descreva de forma breve e natural o que está na tela agora."
        cabecalhos = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": MODELO_GROQ_VISAO,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": pergunta_final},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{imagem_base64}"}},
                ],
            }],
            "max_completion_tokens": 300,
        }
        resp = requests.post(GROQ_API_URL, headers=cabecalhos, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Erro ao analisar a tela: {e}"


def executar_ferramenta(nome_ferramenta: str, entrada: dict) -> str:
    if nome_ferramenta == "ver_tela":
        return analisar_tela_com_ia(entrada.get("pergunta", ""))

    if nome_ferramenta == "gerenciar_janela":
        acao = entrada.get("acao", "")
        nome_janela = entrada.get("nome_janela", "")
        try:
            janelas = gw.getWindowsWithTitle(nome_janela)
            if not janelas:
                return f"Não encontrei nenhuma janela com o nome '{nome_janela}'."
            janela = janelas[0]
            if acao == "fechar":
                janela.close()
            elif acao == "minimizar":
                janela.minimize()
            elif acao == "maximizar":
                janela.maximize()
            elif acao == "restaurar":
                janela.restore()
            else:
                return "Ação de janela não reconhecida."
            return f"Janela '{nome_janela}': {acao} com sucesso."
        except Exception as e:
            return f"Erro ao gerenciar janela: {e}"

    if nome_ferramenta == "ativar_modo_foco":
        try:
            # Simula Win+D pra minimizar todas as janelas (só Windows)
            if platform.system() == "Windows":
                VK_LWIN, VK_D = 0x5B, 0x44
                ctypes.windll.user32.keybd_event(VK_LWIN, 0, 0, 0)
                ctypes.windll.user32.keybd_event(VK_D, 0, 0, 0)
                ctypes.windll.user32.keybd_event(VK_D, 0, 0x0002, 0)
                ctypes.windll.user32.keybd_event(VK_LWIN, 0, 0x0002, 0)
                time.sleep(0.6)
            executar_ferramenta("abrir_programa", {"nome_programa": "code"})
            time.sleep(1.0)
            executar_ferramenta("abrir_programa", {"nome_programa": "spotify"})
            return "Modo foco ativado: minimizei as janelas e abri o VS Code e o Spotify."
        except Exception as e:
            return f"Erro ao ativar modo foco: {e}"

    if nome_ferramenta == "clicar_na_tela":
        x, y = entrada.get("x"), entrada.get("y")
        botao = entrada.get("botao", "esquerdo")
        try:
            pyautogui.moveTo(x, y, duration=0.2)
            if botao == "direito":
                pyautogui.click(button="right")
            elif botao == "duplo":
                pyautogui.doubleClick()
            else:
                pyautogui.click()
            return f"Cliquei em ({x}, {y})."
        except Exception as e:
            return f"Erro ao clicar na tela: {e}"

    if nome_ferramenta == "digitar_texto":
        texto = entrada.get("texto", "")
        try:
            pyautogui.write(texto, interval=0.02)
            return f"Digitei: {texto}"
        except Exception as e:
            return f"Erro ao digitar: {e}"

    if nome_ferramenta == "pressionar_tecla":
        tecla = entrada.get("tecla", "").strip().lower()
        try:
            if "+" in tecla:
                partes = [p.strip() for p in tecla.split("+")]
                pyautogui.hotkey(*partes)
            else:
                pyautogui.press(tecla)
            return f"Pressionei: {tecla}"
        except Exception as e:
            return f"Erro ao pressionar tecla: {e}"

    if nome_ferramenta == "rolar_tela":
        quantidade = entrada.get("quantidade", 0)
        try:
            pyautogui.scroll(quantidade)
            return f"Rolei a tela em {quantidade}."
        except Exception as e:
            return f"Erro ao rolar tela: {e}"

    if nome_ferramenta == "navegador_abrir":
        url = entrada.get("url", "").strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        try:
            navegador = obter_navegador()
            navegador.get(url)
            return f"Abri {url} no navegador autônomo."
        except Exception as e:
            return (f"Erro ao abrir navegador autônomo: {e}. Verifique se o Google "
                    "Chrome e as libs 'selenium'/'webdriver-manager' estão instalados.")

    if nome_ferramenta == "navegador_clicar":
        texto = entrada.get("texto_do_elemento", "").strip()
        try:
            from selenium.webdriver.common.by import By
            navegador = obter_navegador()
            candidatos = navegador.find_elements(By.PARTIAL_LINK_TEXT, texto)
            if not candidatos:
                candidatos = navegador.find_elements(
                    By.XPATH, f"//*[contains(text(), '{texto}')]"
                )
            if not candidatos:
                return f"Não encontrei nenhum elemento com o texto '{texto}' na página."
            candidatos[0].click()
            return f"Cliquei em '{texto}'."
        except Exception as e:
            return f"Erro ao clicar no navegador: {e}"

    if nome_ferramenta == "navegador_digitar":
        texto = entrada.get("texto", "")
        try:
            from selenium.webdriver.common.keys import Keys
            navegador = obter_navegador()
            elemento_ativo = navegador.switch_to.active_element
            elemento_ativo.send_keys(texto)
            elemento_ativo.send_keys(Keys.ENTER)
            return f"Digitei '{texto}' e pressionei Enter."
        except Exception as e:
            return f"Erro ao digitar no navegador: {e}"

    if nome_ferramenta == "navegador_ler_pagina":
        try:
            navegador = obter_navegador()
            texto_pagina = navegador.find_element("tag name", "body").text
            return texto_pagina[:1500] if texto_pagina else "A página parece estar vazia."
        except Exception as e:
            return f"Erro ao ler a página: {e}"

    if nome_ferramenta == "navegador_fechar":
        try:
            fechar_navegador()
            return "Navegador autônomo fechado."
        except Exception as e:
            return f"Erro ao fechar navegador: {e}"

    if nome_ferramenta == "consultar_hora":
        agora = datetime.datetime.now()
        return agora.strftime("Agora são %H:%M do dia %d/%m/%Y")

    if nome_ferramenta == "abrir_programa":
        programa = entrada.get("nome_programa", "").strip()
        chave = programa.lower()

        candidatos = []
        if chave in CAMINHOS_PROGRAMAS_CONHECIDOS:
            candidatos.append(CAMINHOS_PROGRAMAS_CONHECIDOS[chave])
        candidatos.append(programa)  # tenta o nome puro (funciona pra calc, notepad, etc)

        sistema = platform.system()
        for candidato in candidatos:
            try:
                if sistema == "Windows":
                    os.startfile(candidato)
                elif sistema == "Darwin":
                    subprocess.Popen(["open", "-a", candidato])
                else:
                    subprocess.Popen([candidato])
                return f"Abrindo {programa}."
            except Exception:
                continue

        # Última tentativa: usa o "start" do shell do Windows, que resolve
        # nomes registrados no sistema (App Paths) que o os.startfile não pega
        if sistema == "Windows":
            try:
                subprocess.Popen(f'start "" "{programa}"', shell=True)
                return f"Tentando abrir {programa}."
            except Exception:
                pass

        return (f"Não consegui abrir '{programa}'. Verifique se o nome está "
                "certo ou me diga o caminho completo do programa.")

    if nome_ferramenta == "abrir_site":
        url = entrada.get("url", "").strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        try:
            webbrowser.open(url)
            return f"Abrindo {url}"
        except Exception as e:
            return f"Não consegui abrir o site: {e}"

    if nome_ferramenta == "controlar_volume":
        if platform.system() != "Windows":
            return "Controle de volume só está implementado para Windows por enquanto."
        acao = entrada.get("acao", "")
        VK_VOLUME_UP, VK_VOLUME_DOWN, VK_VOLUME_MUTE = 0xAF, 0xAE, 0xAD
        try:
            if acao == "aumentar":
                for _ in range(4):
                    _enviar_tecla_virtual(VK_VOLUME_UP)
                return "Volume aumentado."
            if acao == "diminuir":
                for _ in range(4):
                    _enviar_tecla_virtual(VK_VOLUME_DOWN)
                return "Volume diminuído."
            if acao == "mudo":
                _enviar_tecla_virtual(VK_VOLUME_MUTE)
                return "Alternei o mudo."
            return "Ação de volume não reconhecida."
        except Exception as e:
            return f"Erro ao controlar volume: {e}"

    if nome_ferramenta == "controlar_midia":
        if platform.system() != "Windows":
            return "Controle de mídia só está implementado para Windows por enquanto."
        mapa_teclas = {"tocar_pausar": 0xB3, "proxima": 0xB0, "anterior": 0xB1}
        vk = mapa_teclas.get(entrada.get("acao", ""))
        if not vk:
            return "Ação de mídia não reconhecida."
        try:
            _enviar_tecla_virtual(vk)
            return "Comando de mídia enviado."
        except Exception as e:
            return f"Erro ao controlar mídia: {e}"

    if nome_ferramenta == "pesquisar_web":
        consulta = entrada.get("consulta", "")
        try:
            resp = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": consulta, "format": "json", "no_html": 1, "skip_disambig": 1},
                timeout=8,
            )
            dados = resp.json()
            resumo = dados.get("AbstractText") or dados.get("Answer")
            if not resumo and dados.get("RelatedTopics"):
                primeiro = dados["RelatedTopics"][0]
                if isinstance(primeiro, dict):
                    resumo = primeiro.get("Text")
            if resumo:
                return resumo[:500]
            webbrowser.open(f"https://www.google.com/search?q={consulta}")
            return f"Não encontrei um resumo direto, mas abri a busca por '{consulta}' no navegador."
        except Exception as e:
            return f"Erro ao pesquisar: {e}"

    if nome_ferramenta == "abrir_caminho":
        caminho_original = entrada.get("caminho", "").strip()
        caminho_expandido = os.path.expanduser(caminho_original)
        caminho_final = None

        if os.path.exists(caminho_expandido):
            caminho_final = caminho_expandido
        else:
            pasta_real = ALIASES_PASTAS.get(caminho_original.lower())
            if pasta_real:
                candidato = os.path.join(os.path.expanduser("~"), pasta_real)
                candidato_onedrive = os.path.join(os.path.expanduser("~"), "OneDrive", pasta_real)
                if os.path.isdir(candidato):
                    caminho_final = candidato
                elif os.path.isdir(candidato_onedrive):
                    caminho_final = candidato_onedrive

        if not caminho_final:
            return f"Não encontrei a pasta ou arquivo '{caminho_original}'."

        try:
            sistema = platform.system()
            if sistema == "Windows":
                os.startfile(caminho_final)
            elif sistema == "Darwin":
                subprocess.Popen(["open", caminho_final])
            else:
                subprocess.Popen(["xdg-open", caminho_final])
            return f"Abrindo {caminho_final}"
        except Exception as e:
            return f"Erro ao abrir: {e}"

    if nome_ferramenta == "procurar_arquivo":
        nome_procurado = entrada.get("nome_arquivo", "").lower()
        pastas_comuns = [
            os.path.join(os.path.expanduser("~"), p)
            for p in ["Desktop", "Documents", "Downloads", "Pictures", "OneDrive\\Desktop", "OneDrive\\Documents"]
        ]
        encontrados = []
        inicio = time.time()
        for pasta in pastas_comuns:
            if not os.path.isdir(pasta):
                continue
            for raiz, _dirs, arquivos in os.walk(pasta):
                if time.time() - inicio > 8 or len(encontrados) >= 5:
                    break
                for arq in arquivos:
                    if nome_procurado in arq.lower():
                        encontrados.append(os.path.join(raiz, arq))
                        if len(encontrados) >= 5:
                            break
            if len(encontrados) >= 5:
                break
        if not encontrados:
            return f"Não encontrei nenhum arquivo com '{nome_procurado}' nas pastas comuns."
        return "Encontrei: " + "; ".join(encontrados)

    if nome_ferramenta == "criar_pasta":
        caminho = os.path.expanduser(entrada.get("caminho", ""))
        try:
            os.makedirs(caminho, exist_ok=True)
            return f"Pasta criada em {caminho}"
        except Exception as e:
            return f"Erro ao criar pasta: {e}"

    if nome_ferramenta == "tirar_screenshot":
        try:
            pasta_destino = os.path.join(os.path.expanduser("~"), "Pictures", "Vinci_Screenshots")
            os.makedirs(pasta_destino, exist_ok=True)
            nome_arquivo = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            caminho_completo = os.path.join(pasta_destino, nome_arquivo)
            ImageGrab.grab().save(caminho_completo)
            return f"Screenshot salva em {caminho_completo}"
        except Exception as e:
            return f"Erro ao tirar screenshot: {e}"

    if nome_ferramenta == "controlar_energia":
        if platform.system() != "Windows":
            return "Controle de energia só está implementado para Windows por enquanto."
        acao = entrada.get("acao", "")
        comandos = {
            "desligar": ["shutdown", "/s", "/t", "15"],
            "reiniciar": ["shutdown", "/r", "/t", "15"],
            "hibernar": ["shutdown", "/h"],
        }
        cmd = comandos.get(acao)
        if not cmd:
            return "Ação de energia não reconhecida."
        try:
            subprocess.Popen(cmd)
            if acao == "hibernar":
                return "Hibernando o computador agora."
            return (f"O computador vai {acao} em 15 segundos. "
                    "Para cancelar, abra o terminal e digite: shutdown /a")
        except Exception as e:
            return f"Erro ao executar ação de energia: {e}"

    if nome_ferramenta == "salvar_memoria":
        chave = entrada.get("chave", "").strip()
        valor = entrada.get("valor", "").strip()
        if not chave or not valor:
            return "Não recebi informação suficiente pra salvar."
        try:
            salvar_memoria_bd(chave, valor)
            return f"Anotado: {chave} = {valor}."
        except Exception as e:
            return f"Erro ao salvar memória: {e}"

    if nome_ferramenta == "esquecer_memoria":
        chave = entrada.get("chave", "").strip()
        if not chave:
            return "Não recebi qual informação esquecer."
        try:
            esquecer_memoria_bd(chave)
            return f"Esqueci a informação sobre {chave}."
        except Exception as e:
            return f"Erro ao esquecer memória: {e}"

    if nome_ferramenta == "tocar_video_youtube":
        titulo = entrada.get("titulo", "").strip()
        try:
            consulta_codificada = requests.utils.quote(titulo)
            resp = requests.get(
                f"https://www.youtube.com/results?search_query={consulta_codificada}",
                timeout=8,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            correspondencia = re.search(r"watch\?v=([\w-]{11})", resp.text)
            if correspondencia:
                video_id = correspondencia.group(1)
                url = f"https://www.youtube.com/watch?v={video_id}"
                webbrowser.open(url)
                return f"Abrindo o vídeo '{titulo}' no YouTube."
            webbrowser.open(f"https://www.youtube.com/results?search_query={consulta_codificada}")
            return f"Não encontrei o vídeo exato, abri a busca por '{titulo}' no YouTube."
        except Exception as e:
            return f"Erro ao buscar o vídeo: {e}"

    return "Ferramenta desconhecida."


# ------------------------------------------------------------------
# Comunicação com o Groq (API gratuita e rápida, compatível com OpenAI)
# ------------------------------------------------------------------

# Quando o histórico da conversa atual passar desse número de mensagens,
# as mais antigas são resumidas automaticamente pra não sobrecarregar o modelo
LIMITE_HISTORICO_ANTES_DE_RESUMIR = 20
MENSAGENS_RECENTES_MANTIDAS = 8


def resumir_historico_se_necessario(historico: list, cabecalhos: dict):
    """Reduz o histórico condensando as mensagens mais antigas em um resumo,
    evitando que a conversa cresça demais e fique lenta/cara de processar."""
    if len(historico) <= LIMITE_HISTORICO_ANTES_DE_RESUMIR:
        return

    antigas = historico[:-MENSAGENS_RECENTES_MANTIDAS]
    recentes = historico[-MENSAGENS_RECENTES_MANTIDAS:]

    texto_conversa = "\n".join(
        f"{m.get('role', '?')}: {m.get('content', '')}"
        for m in antigas
        if isinstance(m.get("content"), str) and m.get("content")
    )

    try:
        payload_resumo = {
            "model": MODELO_GROQ,
            "messages": [
                {"role": "system", "content": "Resuma a conversa a seguir em no máximo 4 frases, "
                                               "guardando apenas fatos e contexto relevantes, em português."},
                {"role": "user", "content": texto_conversa},
            ],
        }
        resp = requests.post(GROQ_API_URL, headers=cabecalhos, json=payload_resumo, timeout=20)
        resp.raise_for_status()
        resumo = resp.json()["choices"][0]["message"].get("content", "").strip()
    except Exception:
        resumo = "Conversa anterior não pôde ser resumida."

    historico[:] = [{"role": "system", "content": f"Resumo da conversa anterior: {resumo}"}] + recentes
    print("[DEBUG] Histórico resumido automaticamente para economizar tokens.")


def perguntar_ao_modelo_local(historico: list, texto_usuario: str) -> str:
    if not GROQ_API_KEY:
        return ("Não encontrei a chave da API do Groq. Configure a variável de "
                "ambiente GROQ_API_KEY (ou o arquivo .env) e reinicie o programa.")

    historico.append({"role": "user", "content": texto_usuario})
    salvar_mensagem_historico_bd("user", texto_usuario)

    cabecalhos = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    resumir_historico_se_necessario(historico, cabecalhos)

    while True:
        payload = {
            "model": MODELO_GROQ,
            "messages": [{"role": "system", "content": montar_system_prompt(texto_usuario)}] + historico,
            "tools": tools,
            "tool_choice": "auto",
        }

        try:
            resp = requests.post(GROQ_API_URL, headers=cabecalhos, json=payload, timeout=30)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError:
            return "Não consegui me conectar à internet para falar com o Groq."
        except requests.exceptions.HTTPError:
            detalhe = ""
            try:
                detalhe = resp.json().get("error", {}).get("message", "")
            except Exception:
                pass
            return f"Erro na API do Groq: {detalhe or resp.status_code}"
        except Exception as e:
            return f"Erro ao consultar o Groq: {e}"

        dados = resp.json()
        mensagem = dados["choices"][0]["message"]
        tool_calls = mensagem.get("tool_calls")

        if tool_calls:
            historico.append(mensagem)
            for chamada in tool_calls:
                nome_funcao = chamada["function"]["name"]
                argumentos_str = chamada["function"].get("arguments", "{}")
                try:
                    argumentos = json.loads(argumentos_str)
                except json.JSONDecodeError:
                    argumentos = {}
                print(f"[DEBUG] Modelo pediu ferramenta: {nome_funcao}({argumentos})")
                resultado = executar_ferramenta(nome_funcao, argumentos)
                print(f"[DEBUG] Resultado da ferramenta: {resultado}")
                historico.append({
                    "role": "tool",
                    "tool_call_id": chamada["id"],
                    "content": resultado,
                })
            continue

        texto_final = (mensagem.get("content") or "").strip()
        print(f"[DEBUG] Resposta final do modelo (sem ferramenta): '{texto_final}'")
        historico.append({"role": "assistant", "content": texto_final})
        salvar_mensagem_historico_bd("assistant", texto_final)
        return texto_final or "Não consegui gerar uma resposta."


# ------------------------------------------------------------------
# Voz -> Texto (Whisper local via faster-whisper)
# ------------------------------------------------------------------

_modelo_whisper = None
_lock_modelo_whisper = threading.Lock()


def obter_modelo_whisper() -> WhisperModel:
    """Carrega o modelo Whisper uma única vez (lazy singleton)."""
    global _modelo_whisper
    if _modelo_whisper is None:
        with _lock_modelo_whisper:
            if _modelo_whisper is None:
                print(f"[INFO] Carregando modelo Whisper '{TAMANHO_MODELO_WHISPER}' "
                      "(primeira vez pode demorar, baixa o modelo)...")
                _modelo_whisper = WhisperModel(
                    TAMANHO_MODELO_WHISPER, device="cpu", compute_type="int8"
                )
                print("[INFO] Modelo Whisper pronto.")
    return _modelo_whisper


# Frases que o Whisper às vezes "inventa" quando ouve só silêncio/ruído
# (alucinação conhecida do modelo, comum em vídeos sem fala)
FRASES_ALUCINACAO = {
    "obrigado", "obrigado.", "obrigado por assistir",
    "até a próxima", "tchau tchau", "legendas pela comunidade amara.org",
    "inscreva-se no canal", "valeu", "tchau",
}


def transcrever_audio(audio: np.ndarray) -> str:
    """Transcreve um array de áudio (float32, mono, 16kHz) já gravado."""
    if audio.size == 0:
        return ""
    try:
        modelo = obter_modelo_whisper()
        segmentos, _info = modelo.transcribe(
            audio, language="pt", beam_size=5, vad_filter=True
        )
        texto = " ".join(segmento.text for segmento in segmentos).strip()

        if texto.lower().strip(" .!?") in FRASES_ALUCINACAO:
            return ""

        return texto
    except Exception as e:
        print(f"[ERRO] Falha na transcrição com Whisper: {e}")
        return ""


def gravar_e_transcrever(duracao_segundos=5, taxa_amostragem=16000) -> str:
    """Grava por um tempo fixo (usado pelo botão manual de falar)."""
    gravacao = sd.rec(
        int(duracao_segundos * taxa_amostragem),
        samplerate=taxa_amostragem,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return transcrever_audio(gravacao.flatten())


def escutar_com_deteccao_de_fala(
    taxa_amostragem=16000,
    limiar_energia=0.015,
    silencio_max_segundos=1.0,
    duracao_max_segundos=15,
    duracao_minima_segundos=0.4,
    checar_parar=None,
) -> np.ndarray:
    """Escuta continuamente e grava só enquanto detecta fala de verdade,
    parando sozinho após um período de silêncio (como o modo de voz do
    ChatGPT). Mais rápido e natural que gravar por tempo fixo."""
    tamanho_bloco = int(taxa_amostragem * 0.2)  # blocos de 200ms
    blocos_capturados = []
    tempo_falando = 0.0
    tempo_silencio_apos_fala = 0.0
    tempo_total = 0.0
    comecou_a_falar = False

    with sd.InputStream(samplerate=taxa_amostragem, channels=1, dtype="float32") as stream:
        while tempo_total < duracao_max_segundos:
            if checar_parar and checar_parar():
                break

            bloco, _overflow = stream.read(tamanho_bloco)
            energia = float(np.sqrt(np.mean(np.square(bloco))))
            tempo_total += 0.2

            if energia > limiar_energia:
                comecou_a_falar = True
                tempo_falando += 0.2
                tempo_silencio_apos_fala = 0.0
                blocos_capturados.append(bloco.copy())
            elif comecou_a_falar:
                tempo_silencio_apos_fala += 0.2
                blocos_capturados.append(bloco.copy())
                if tempo_silencio_apos_fala >= silencio_max_segundos:
                    break
            # se ainda não começou a falar, ignora o silêncio (não guarda)

    if not comecou_a_falar or tempo_falando < duracao_minima_segundos:
        return np.array([], dtype="float32")

    return np.concatenate(blocos_capturados).flatten()


def escutar_e_transcrever_com_vad(checar_parar=None) -> str:
    """Combina escuta por detecção de voz + transcrição num só passo."""
    audio = escutar_com_deteccao_de_fala(checar_parar=checar_parar)
    return transcrever_audio(audio)


# ------------------------------------------------------------------
# Texto -> Voz (Edge TTS)
# ------------------------------------------------------------------

async def _gerar_audio_async(texto: str, caminho_saida: str):
    comunicador = edge_tts.Communicate(texto, VOZ_TTS)
    await comunicador.save(caminho_saida)


def falar(texto: str):
    try:
        asyncio.run(_gerar_audio_async(texto, ARQUIVO_AUDIO_TEMP))
        playsound(ARQUIVO_AUDIO_TEMP)
    except Exception as e:
        print(f"Erro ao gerar/reproduzir voz: {e}")
    finally:
        if os.path.exists(ARQUIVO_AUDIO_TEMP):
            try:
                os.remove(ARQUIVO_AUDIO_TEMP)
            except OSError:
                pass


# ------------------------------------------------------------------
# Utilitário: interpolação de cor (para efeito de brilho/glow)
# ------------------------------------------------------------------

def interpolar_cor(cor_a: str, cor_b: str, fator: float) -> str:
    """fator=0 -> cor_a, fator=1 -> cor_b"""
    ra, ga, ba = int(cor_a[1:3], 16), int(cor_a[3:5], 16), int(cor_a[5:7], 16)
    rb, gb, bb = int(cor_b[1:3], 16), int(cor_b[3:5], 16), int(cor_b[5:7], 16)
    r = round(ra + (rb - ra) * fator)
    g = round(ga + (gb - ga) * fator)
    b = round(ba + (bb - ba) * fator)
    return f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------------
# Detecção tolerante da palavra de ativação
# ------------------------------------------------------------------

# Variações comuns que o reconhecimento de voz em pt-BR pode gerar
# ao tentar entender o nome "Vinci"
VARIACOES_ATIVACAO = [
    "vinci", "vince", "vinsi", "vincy", "vinch",
]


def _contem_palavra_ativacao(texto: str) -> bool:
    texto_lower = texto.lower()
    return any(variacao in texto_lower for variacao in VARIACOES_ATIVACAO)


def _texto_apos_ativacao(texto: str) -> str:
    texto_lower = texto.lower()
    for variacao in VARIACOES_ATIVACAO:
        if variacao in texto_lower:
            return texto_lower.split(variacao, 1)[1].strip(" ,.:-")
    return ""


# ------------------------------------------------------------------
# Interface gráfica
# ------------------------------------------------------------------

class VinciUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title(NOME_ASSISTENTE)
        self.geometry("620x760")
        self.configure(fg_color=COR_FUNDO)
        self.minsize(480, 620)

        inicializar_banco_memoria()

        self.historico = carregar_historico_recente_bd(limite=MENSAGENS_RECENTES_MANTIDAS)
        self.estado = "ocioso"  # ocioso | ouvindo | pensando | falando
        self.angulo_animacao = 0.0
        self.modo_automatico = True  # escuta em segundo plano sempre ativa
        self.modo_vigia = False  # visão em tempo real, desligada por padrão (custo de API)
        self.fila_eventos = queue.Queue()
        self.icone_bandeja = None

        self._montar_layout()
        self._animar_nucleo()
        self.after(100, self._processar_fila)

        # Fechar a janela (X) apenas esconde; o app continua vivo na bandeja
        self.protocol("WM_DELETE_WINDOW", self._esconder_janela)

        threading.Thread(target=obter_modelo_whisper, daemon=True).start()
        threading.Thread(target=self._loop_escuta_automatica, daemon=True).start()
        threading.Thread(target=self._iniciar_bandeja, daemon=True).start()

        # Começa escondido, rodando só em segundo plano
        self.after(300, self._esconder_janela)

    # ---------------- Layout ----------------

    def _montar_layout(self):
        # Canvas ocupa a maior parte da janela - o "núcleo" do Vinci
        self.canvas = ctk.CTkCanvas(self, bg=COR_FUNDO, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=0, pady=(0, 10))

        # Rodapé minimalista
        rodape = ctk.CTkFrame(self, fg_color="transparent", height=70)
        rodape.pack(fill="x", padx=30, pady=(0, 25))
        rodape.pack_propagate(False)

        # Botão de falar: pequeno, circular, só ícone
        self.botao_falar = ctk.CTkButton(
            rodape, text="🎙",
            font=ctk.CTkFont(size=18),
            fg_color=COR_CINZA_ESCURO, hover_color=COR_CINZA_MEDIO,
            text_color=COR_BRANCO,
            corner_radius=24, width=48, height=48,
            command=self._iniciar_escuta,
        )
        self.botao_falar.place(relx=0.5, rely=0.5, anchor="center")

        # Switches de modo automático e modo vigia, empilhados no canto direito
        self.switch_automatico = ctk.CTkSwitch(
            rodape, text="escuta",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COR_TEXTO_SECUNDARIO,
            progress_color=COR_CINZA_MEDIO,
            command=self._alternar_modo_automatico,
            width=36,
        )
        self.switch_automatico.select()
        self.switch_automatico.place(relx=1.0, rely=0.22, anchor="e")

        self.switch_vigia = ctk.CTkSwitch(
            rodape, text="visão",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COR_TEXTO_SECUNDARIO,
            progress_color=COR_CINZA_MEDIO,
            command=self._alternar_modo_vigia,
            width=36,
        )
        self.switch_vigia.deselect()  # desligado por padrão (gasta chamadas de API)
        self.switch_vigia.place(relx=1.0, rely=0.78, anchor="e")

        # Botão de esconder (voltar pra bandeja), discreto, canto esquerdo
        self.botao_esconder = ctk.CTkButton(
            rodape, text="—",
            font=ctk.CTkFont(size=14),
            fg_color="transparent", hover_color=COR_CINZA_ESCURO,
            text_color=COR_TEXTO_SECUNDARIO,
            width=32, height=32, corner_radius=16,
            command=self._esconder_janela,
        )
        self.botao_esconder.place(relx=0.0, rely=0.5, anchor="w")

    # ---------------- Animação do núcleo (espiral / galáxia) ----------------

    def _cor_do_estado(self):
        # Preto e branco: os estados se diferenciam por brilho e velocidade,
        # não por matiz de cor
        if self.estado == "ouvindo":
            return COR_BRANCO, 2.4
        if self.estado == "pensando":
            return COR_CINZA_CLARO, 4.2
        if self.estado == "falando":
            return COR_BRANCO, 1.6
        return COR_CINZA_MEDIO, 0.5  # ocioso: bem mais lento e discreto

    def _animar_nucleo(self):
        self.canvas.delete("all")

        largura = self.canvas.winfo_width() or 600
        altura = self.canvas.winfo_height() or 600
        cx, cy = largura / 2, altura / 2
        raio_max = min(largura, altura) * 0.34

        cor_ativa, velocidade = self._cor_do_estado()
        intensidade = 1.0 if self.estado != "ocioso" else 0.5

        # --- Glow de fundo (círculos concêntricos esmaecendo até o preto) ---
        camadas_glow = 10
        for i in range(camadas_glow, 0, -1):
            r = raio_max * 1.15 * (i / camadas_glow)
            fator = (i / camadas_glow) * 0.94
            cor_glow = interpolar_cor(cor_ativa, COR_FUNDO, fator)
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=cor_glow, outline="")

        # --- Anéis elípticos tipo "Saturno" (dão sensação de perspectiva 3D) ---
        for i, (fator_raio_x, fator_achatamento, offset) in enumerate(
            [(1.05, 0.28, 0), (0.88, 0.22, 55), (0.7, 0.34, -40)]
        ):
            rx = raio_max * fator_raio_x
            ry = rx * fator_achatamento
            angulo_inicio = (self.angulo_animacao * velocidade * (1 if i % 2 == 0 else -1) + offset) % 360
            cor_anel = interpolar_cor(cor_ativa, COR_FUNDO, 0.25 + i * 0.1)
            self.canvas.create_arc(
                cx - rx, cy - ry, cx + rx, cy + ry,
                start=angulo_inicio, extent=150,
                outline=cor_anel, width=1.5, style="arc",
            )

        # --- Braços em espiral (efeito galáxia) ---
        num_bracos = 3
        pontos_por_braco = 26
        voltas = 2.1

        for braco in range(num_bracos):
            offset_braco = (360 / num_bracos) * braco
            for p in range(pontos_por_braco):
                t = p / pontos_por_braco  # 0 (centro) -> 1 (borda)
                angulo = math.radians(
                    self.angulo_animacao * velocidade * (1 if braco % 2 == 0 else -1)
                    + offset_braco
                    + t * voltas * 360
                )
                raio = raio_max * t
                x = cx + raio * math.cos(angulo)
                y = cy + raio * math.sin(angulo) * 0.9  # leve achatamento, efeito 3D
                tamanho = 1.5 + (1 - t) * 4.5
                cor_ponto = interpolar_cor(cor_ativa, COR_FUNDO, t * 0.4)
                self.canvas.create_oval(
                    x - tamanho, y - tamanho, x + tamanho, y + tamanho,
                    fill=cor_ponto, outline="",
                )

        # --- Núcleo central: esfera com sombreamento simulando luz 3D ---
        pulso = 1 + 0.08 * math.sin(self.angulo_animacao / 6) * intensidade
        raio_nucleo = raio_max * 0.17 * pulso

        # Base da esfera (tom médio)
        self.canvas.create_oval(
            cx - raio_nucleo, cy - raio_nucleo, cx + raio_nucleo, cy + raio_nucleo,
            fill=interpolar_cor(cor_ativa, COR_FUNDO, 0.15), outline="",
        )
        # Sombra (lado inferior-direito, mais escuro, simula luz vindo de cima-esquerda)
        deslocamento_sombra = raio_nucleo * 0.35
        self.canvas.create_oval(
            cx - raio_nucleo + deslocamento_sombra, cy - raio_nucleo + deslocamento_sombra,
            cx + raio_nucleo, cy + raio_nucleo,
            fill=interpolar_cor(cor_ativa, COR_FUNDO, 0.55), outline="",
        )
        # Corpo principal iluminado
        raio_corpo = raio_nucleo * 0.82
        self.canvas.create_oval(
            cx - raio_corpo, cy - raio_corpo, cx + raio_corpo, cy + raio_corpo,
            fill=cor_ativa, outline="",
        )
        # Highlight (brilho especular, canto superior-esquerdo)
        raio_highlight = raio_nucleo * 0.32
        deslocamento_highlight = raio_nucleo * 0.32
        self.canvas.create_oval(
            cx - deslocamento_highlight - raio_highlight, cy - deslocamento_highlight - raio_highlight,
            cx - deslocamento_highlight + raio_highlight, cy - deslocamento_highlight + raio_highlight,
            fill="#ffffff", outline="",
        )

        self.angulo_animacao += 1
        self.after(35, self._animar_nucleo)

    # ---------------- Fluxo de escuta / resposta ----------------

    def _mudar_estado(self, novo_estado):
        self.fila_eventos.put(("estado", novo_estado))

    def _iniciar_escuta(self):
        if self.estado != "ocioso":
            return
        self.botao_falar.configure(state="disabled")
        threading.Thread(target=self._fluxo_completo, daemon=True).start()

    def _fluxo_completo(self):
        self._mudar_estado("ouvindo")
        comando = gravar_e_transcrever(duracao_segundos=5)

        if not comando:
            self._mudar_estado("ocioso")
            self.fila_eventos.put(("liberar_botao", None))
            return

        self._processar_comando(comando)
        self.fila_eventos.put(("liberar_botao", None))

    def _processar_comando(self, comando: str):
        self._mudar_estado("pensando")
        resposta = perguntar_ao_modelo_local(self.historico, comando)

        self._mudar_estado("falando")
        falar(resposta)

        self._mudar_estado("ocioso")

    # ---------------- Modo automático (ativação por voz) ----------------

    def _alternar_modo_automatico(self):
        ligado = bool(self.switch_automatico.get())
        self.modo_automatico = ligado
        if ligado:
            threading.Thread(target=self._loop_escuta_automatica, daemon=True).start()

    def _alternar_modo_vigia(self):
        ligado = bool(self.switch_vigia.get())
        self.modo_vigia = ligado
        if ligado:
            print("[DEBUG] Modo vigia (visão em tempo real) ativado.")
            threading.Thread(target=self._loop_modo_vigia, daemon=True).start()
        else:
            print("[DEBUG] Modo vigia desativado.")

    def _loop_modo_vigia(self):
        """Observa a tela periodicamente e comenta só quando percebe uma
        mudança relevante — evita gastar chamadas de API à toa."""
        intervalo_verificacao = 4  # segundos entre checagens de mudança
        tempo_minimo_entre_comentarios = 25  # cooldown pra não spammar
        tela_anterior = None
        ultimo_comentario_em = 0.0

        while self.modo_vigia:
            time.sleep(intervalo_verificacao)
            if not self.modo_vigia:
                break
            if self.estado != "ocioso":
                continue  # não analisa tela enquanto já está ouvindo/respondendo

            try:
                tela_atual = _capturar_tela_reduzida()
            except Exception as e:
                print(f"[ERRO] Falha ao capturar tela pro modo vigia: {e}")
                continue

            mudou = _telas_sao_diferentes(tela_anterior, tela_atual)
            tela_anterior = tela_atual

            if not mudou:
                continue
            if (time.time() - ultimo_comentario_em) < tempo_minimo_entre_comentarios:
                continue  # mudou, mas ainda dentro do cooldown

            print("[DEBUG] Modo vigia: mudança relevante detectada, analisando...")
            comentario = analisar_tela_com_ia(
                "Comente rapidamente, em 1 frase curta, algo relevante ou "
                "interessante sobre o que mudou na tela agora."
            )
            ultimo_comentario_em = time.time()

            if comentario and self.estado == "ocioso":
                self._mudar_estado("falando")
                falar(comentario)
                self._mudar_estado("ocioso")

        print("[DEBUG] Loop do modo vigia encerrado.")

    def _loop_escuta_automatica(self):
        print("[DEBUG] Modo automático ativado. Escutando continuamente...")
        while self.modo_automatico:
            if self.estado != "ocioso":
                time.sleep(0.2)
                continue

            trecho = escutar_e_transcrever_com_vad(checar_parar=lambda: not self.modo_automatico)
            if not trecho:
                continue
            print(f"[DEBUG] Ouvi: '{trecho}'")  # aparece no terminal, útil pra depurar

            if not _contem_palavra_ativacao(trecho):
                continue

            print("[DEBUG] Palavra de ativação detectada!")
            self.fila_eventos.put(("mostrar_janela", None))
            resto = _texto_apos_ativacao(trecho)

            if len(resto) >= 3:
                comando = resto
            else:
                self._mudar_estado("ouvindo")
                comando = escutar_e_transcrever_com_vad(checar_parar=lambda: not self.modo_automatico)
                print(f"[DEBUG] Comando ouvido: '{comando}'")
                self._mudar_estado("ocioso")

            if comando:
                self._processar_comando(comando)

            # Depois de responder, volta pra segundo plano automaticamente
            time.sleep(2.5)
            self.fila_eventos.put(("esconder_janela", None))
        print("[DEBUG] Modo automático (escuta) desligado.")

    # ---------------- Fila de eventos (thread -> UI) ----------------

    def _processar_fila(self):
        try:
            while True:
                evento = self.fila_eventos.get_nowait()
                tipo = evento[0]
                if tipo == "estado":
                    self.estado = evento[1]
                elif tipo == "liberar_botao":
                    self.botao_falar.configure(state="normal")
                elif tipo == "mostrar_janela":
                    self._mostrar_janela()
                elif tipo == "esconder_janela":
                    self._esconder_janela()
                elif tipo == "sair":
                    self._sair_aplicacao()
                elif tipo == "alternar_mudo":
                    self._alternar_mudo_via_bandeja()
                elif tipo == "alternar_vigia":
                    self._alternar_vigia_via_bandeja()
        except queue.Empty:
            pass
        self.after(100, self._processar_fila)

    # ---------------- Bandeja do sistema (rodar em segundo plano) ----------------

    def _criar_imagem_icone(self):
        tamanho = 64
        img = Image.new("RGBA", (tamanho, tamanho), (0, 0, 0, 0))
        desenho = ImageDraw.Draw(img)
        desenho.ellipse((4, 4, tamanho - 4, tamanho - 4), outline=(245, 245, 245, 255), width=4)
        desenho.ellipse((22, 22, tamanho - 22, tamanho - 22), fill=(245, 245, 245, 255))
        return img

    def _iniciar_bandeja(self):
        def alternar_mudo_bandeja():
            self.fila_eventos.put(("alternar_mudo", None))

        def alternar_vigia_bandeja():
            self.fila_eventos.put(("alternar_vigia", None))

        menu = pystray.Menu(
            pystray.MenuItem("Mostrar Vinci", lambda: self.fila_eventos.put(("mostrar_janela", None))),
            pystray.MenuItem(
                lambda item: "Ativar microfone" if not self.modo_automatico else "Silenciar microfone",
                alternar_mudo_bandeja,
            ),
            pystray.MenuItem(
                lambda item: "Ativar visão em tempo real" if not self.modo_vigia else "Desativar visão em tempo real",
                alternar_vigia_bandeja,
            ),
            pystray.MenuItem("Sair", lambda: self.fila_eventos.put(("sair", None))),
        )
        self.icone_bandeja = pystray.Icon(NOME_ASSISTENTE, self._criar_imagem_icone(), NOME_ASSISTENTE, menu)
        self.icone_bandeja.run()

    def _alternar_mudo_via_bandeja(self):
        if self.modo_automatico:
            self.switch_automatico.deselect()
        else:
            self.switch_automatico.select()
        self._alternar_modo_automatico()
        if self.icone_bandeja:
            self.icone_bandeja.update_menu()

    def _alternar_vigia_via_bandeja(self):
        if self.modo_vigia:
            self.switch_vigia.deselect()
        else:
            self.switch_vigia.select()
        self._alternar_modo_vigia()
        if self.icone_bandeja:
            self.icone_bandeja.update_menu()

    def _mostrar_janela(self):
        self.deiconify()
        self.lift()
        self.focus_force()

    def _esconder_janela(self):
        self.withdraw()

    def _sair_aplicacao(self):
        self.modo_automatico = False
        self.modo_vigia = False
        fechar_navegador()
        if self.icone_bandeja:
            self.icone_bandeja.stop()
        self.destroy()
        os._exit(0)


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    app = VinciUI()
    app.mainloop()