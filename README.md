# rag-minimo

![Banner](assets/banner.svg)

[![CI](https://github.com/M2-Labor/snippet_rag-minimo/actions/workflows/ci.yml/badge.svg)](https://github.com/M2-Labor/snippet_rag-minimo/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Tests](https://img.shields.io/badge/tests-8%20passed-brightgreen)

RAG mínimo offline: divide documentos em chunks com overlap, indexa por
sobreposição de termos, recupera os trechos mais relevantes e monta o prompt
com citações. Stdlib only — zero dependências externas.

## Como rodar

```bash
python run.py
```

Testes:

```bash
python -m pytest -q --cov=rag --cov-report=term
```

## O que prova

- **Chunking** com tamanho e overlap configuráveis (validação de parâmetros)
- **Recuperação** por relevância de termos, determinística e ordenada por score
- **Prompt grounded**: contexto numerado com fonte + instrução de citação
- Trata consulta vazia, sem correspondência e `k <= 0` sem quebrar
- 8 testes offline, sem vetor/external API

## Output real

```text
$ python run.py
trechos: [('politica.txt', '4'), ('politica.txt', '2')]
--- prompt ---
Responda usando somente o contexto abaixo e cite as fontes entre colchetes.

Contexto:
[1] (politica.txt) Chamados de prioridade alta devem ser atendidos em até duas horas. O c
[2] (politica.txt) duas horas. O cancelamento é permitido com quatro horas de antecedênci

Pergunta: Em quanto tempo um chamado de prioridade alta é atendido?
```

## Limitação

Busca lexical (não embeddings/semântica) e índice em memória. Próximo passo:
trocar o score por embeddings (ex.: Ollama `nomic-embed-text`) mantendo a
mesma interface `Indexar/Buscar`.

## Estrutura

```text
rag.py        # chunking, índice lexical, montagem do prompt
run.py        # demo offline
test_rag.py
```
