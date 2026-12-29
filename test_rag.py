"""Testes offline do RAG mínimo."""

from __future__ import annotations

import pytest

from rag import Indice, chunkar, montar_prompt


def test_chunkar_com_overlap() -> None:
    """Chunks consecutivos compartilham a região de overlap."""
    chunks = chunkar("abcdefghij", tamanho=6, overlap=2)
    assert chunks[0] == "abcdef"
    assert chunks[1].startswith("ef")


def test_chunkar_texto_vazio() -> None:
    """Texto vazio não gera chunks."""
    assert chunkar("   ") == []


def test_chunkar_parametros_invalidos() -> None:
    """Tamanho não positivo ou overlap inválido levantam ValueError."""
    with pytest.raises(ValueError, match="tamanho"):
        chunkar("abc", tamanho=0)
    with pytest.raises(ValueError, match="overlap"):
        chunkar("abc", tamanho=5, overlap=5)


def test_busca_encontra_documento_relevante() -> None:
    """Consulta recupera o chunk do documento que contém os termos."""
    indice = Indice()
    indice.indexar("manual.txt", "Troque a senha no portal.")
    indice.indexar("politica.txt", "Chamados de prioridade alta em duas horas.")

    resultado = indice.buscar("prioridade alta", k=1)
    assert len(resultado) == 1
    assert resultado[0]["fonte"] == "politica.txt"


def test_busca_sem_correspondencia_retorna_vazio() -> None:
    """Consulta sem termos presentes não devolve trechos."""
    indice = Indice()
    indice.indexar("manual.txt", "Troque a senha no portal.")
    assert indice.buscar("orçamento de foguete") == []


def test_busca_consulta_vazia_ou_k_zero() -> None:
    """Consulta vazia ou k<=0 retornam lista vazia."""
    indice = Indice()
    indice.indexar("manual.txt", "Troque a senha no portal.")
    assert indice.buscar("") == []
    assert indice.buscar("senha", k=0) == []


def test_ordena_por_score() -> None:
    """Chunk com mais termos em comum vem primeiro."""
    indice = Indice()
    indice.indexar("a.txt", "senha")
    indice.indexar("b.txt", "senha portal troca")
    resultado = indice.buscar("senha portal troca")
    assert resultado[0]["fonte"] == "b.txt"


def test_montar_prompt_inclui_fontes_e_pergunta() -> None:
    """Prompt contém contexto numerado e a pergunta."""
    trechos = [{"fonte": "manual.txt", "trecho": "troque a senha", "score": "2"}]
    prompt = montar_prompt("como trocar a senha?", trechos)
    assert "[1] (manual.txt) troque a senha" in prompt
    assert "Pergunta: como trocar a senha?" in prompt
