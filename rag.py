"""RAG mínimo (offline): chunking, busca por relevância e prompt com citação.

Demonstra conectar um LLM a uma fonte de dados: o texto é dividido em
chunks, indexado por sobreposição de termos e os trechos mais relevantes são
injetados no prompt com identificador de fonte. Sem dependências externas.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_TOKEN = re.compile(r"\w+", re.UNICODE)


def chunkar(texto: str, tamanho: int = 80, overlap: int = 20) -> list[str]:
    """Divide o texto em chunks com sobreposição.

    Args:
        texto: Texto de origem.
        tamanho: Número de caracteres por chunk.
        overlap: Sobreposição entre chunks consecutivos.

    Returns:
        Lista de chunks não vazios.

    Raises:
        ValueError: Se ``tamanho`` não for positivo ou ``overlap`` >= ``tamanho``.
    """
    if tamanho <= 0:
        raise ValueError("tamanho deve ser positivo")
    if overlap < 0 or overlap >= tamanho:
        raise ValueError("overlap deve estar entre 0 e tamanho-1")

    limpo = texto.strip()
    if not limpo:
        return []

    passo = tamanho - overlap
    return [limpo[i : i + tamanho] for i in range(0, len(limpo), passo)]


def _tokens(texto: str) -> set[str]:
    """Extrai tokens normalizados do texto."""
    return {t.lower() for t in _TOKEN.findall(texto)}


class Indice:
    """Índice lexical de chunks por documento."""

    def __init__(self) -> None:
        """Cria um índice vazio."""
        self._itens: list[tuple[str, str, set[str]]] = []

    def indexar(self, fonte: str, texto: str, tamanho: int = 80, overlap: int = 20) -> int:
        """Indexa um documento dividido em chunks.

        Args:
            fonte: Identificador da fonte (ex.: nome do arquivo).
            texto: Conteúdo do documento.
            tamanho: Tamanho do chunk em caracteres.
            overlap: Sobreposição entre chunks.

        Returns:
            Quantidade de chunks indexados.
        """
        chunks = chunkar(texto, tamanho=tamanho, overlap=overlap)
        for chunk in chunks:
            self._itens.append((fonte, chunk, _tokens(chunk)))
        return len(chunks)

    def buscar(self, consulta: str, k: int = 2) -> list[dict[str, str]]:
        """Busca os ``k`` chunks com maior sobreposição de termos.

        Args:
            consulta: Pergunta ou termos procurados.
            k: Número máximo de trechos retornados.

        Returns:
            Lista de ``{"fonte": ..., "trecho": ..., "score": ...}`` ordenada
            por score decrescente (sem empate por ordem de inserção).
        """
        if k <= 0:
            return []
        termos = _tokens(consulta)
        if not termos:
            return []

        pontuados = [
            (len(termos & tokens), idx, fonte, trecho)
            for idx, (fonte, trecho, tokens) in enumerate(self._itens)
        ]
        pontuados.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"fonte": fonte, "trecho": trecho, "score": str(score)}
            for score, _, fonte, trecho in pontuados[:k]
            if score > 0
        ]


def montar_prompt(pergunta: str, trechos: Iterable[dict[str, str]]) -> str:
    """Monta o prompt com os trechos recuperados e instrução de citação.

    Args:
        pergunta: Pergunta do usuário.
        trechos: Saída de :meth:`Indice.buscar`.

    Returns:
        Prompt pronto para o LLM, com fontes numeradas.
    """
    linhas = [
        "Responda usando somente o contexto abaixo e cite as fontes entre colchetes.",
        "",
        "Contexto:",
    ]
    for i, trecho in enumerate(trechos, start=1):
        linhas.append(f"[{i}] ({trecho['fonte']}) {trecho['trecho']}")
    linhas += ["", f"Pergunta: {pergunta}"]
    return "\n".join(linhas)
