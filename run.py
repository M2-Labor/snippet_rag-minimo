"""Demo offline do RAG mínimo: indexa, busca e monta o prompt.

Uso::

    python run.py
"""

from __future__ import annotations

from rag import Indice, montar_prompt

DOCUMENTOS = {
    "manual.txt": "Para trocar a senha acesse o portal e clique em Esqueci minha senha. "
    "O reset leva até cinco minutos.",
    "politica.txt": "Chamados de prioridade alta devem ser atendidos em até duas horas. "
    "O cancelamento é permitido com quatro horas de antecedência.",
}


def main() -> int:
    """Executa a demo e imprime o prompt montado.

    Returns:
        ``0`` em sucesso.
    """
    indice = Indice()
    for fonte, texto in DOCUMENTOS.items():
        indice.indexar(fonte, texto, tamanho=70, overlap=15)

    pergunta = "Em quanto tempo um chamado de prioridade alta é atendido?"
    trechos = indice.buscar(pergunta, k=2)
    print("trechos:", [(t["fonte"], t["score"]) for t in trechos])
    print("--- prompt ---")
    print(montar_prompt(pergunta, trechos))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
