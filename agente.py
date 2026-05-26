"""Agente de pesquisa web usando a API Gemini (Google).

Demonstra o loop do agente:
    pergunta do usuario
        -> modelo decide se precisa buscar
        -> ferramenta Google Search executa (server-side)
        -> modelo le os resultados e decide se busca de novo ou responde
        -> resposta final em streaming

A ferramenta `google_search` e server-side: a Google faz a busca para voce.
Voce so cuida do loop de conversa.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODELO = "gemini-2.5-flash"

SYSTEM = """Voce e um agente de pesquisa web que responde em portugues.

Regras:
1. Se a pergunta exigir informacao atual ou especifica da web, use a busca
   Google. Voce pode buscar varias vezes para refinar.
2. Se a pergunta for trivial e voce ja souber a resposta com confianca,
   responda direto sem buscar.
3. Ao final de respostas baseadas em busca, liste as fontes no formato:
   [n] Titulo curto - URL
4. Seja direto e factual. Nao invente fontes nem dados."""


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERRO: defina GEMINI_API_KEY no arquivo .env.")
        print("Pegue uma chave em https://aistudio.google.com/apikey")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    chat = client.chats.create(
        model=MODELO,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ),
    )

    print(f"Agente de pesquisa web ({MODELO})")
    print("Digite sua pergunta. Linha vazia ou Ctrl+C para sair.\n")

    while True:
        try:
            pergunta = input("voce> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not pergunta:
            return

        print("\nagente> ", end="", flush=True)
        ultima_resposta = None
        for chunk in chat.send_message_stream(pergunta):
            if chunk.text:
                print(chunk.text, end="", flush=True)
            ultima_resposta = chunk

        # Mostra as fontes que o grounding usou (se houver).
        fontes = _extrair_fontes(ultima_resposta)
        if fontes:
            print("\n\n[fontes citadas pelo Google Search]")
            for i, (titulo, uri) in enumerate(fontes, 1):
                print(f"  [{i}] {titulo} - {uri}")
        print("\n")


def _extrair_fontes(resposta) -> list[tuple[str, str]]:
    """Le grounding_metadata.grounding_chunks da resposta do Gemini."""
    if resposta is None or not resposta.candidates:
        return []
    meta = getattr(resposta.candidates[0], "grounding_metadata", None)
    chunks = getattr(meta, "grounding_chunks", None) if meta else None
    if not chunks:
        return []
    fontes = []
    for c in chunks:
        web = getattr(c, "web", None)
        if web:
            fontes.append((web.title or "(sem titulo)", web.uri or ""))
    return fontes


if __name__ == "__main__":
    main()
