"""Helpers e fixtures reutilizáveis para os testes da aplicação.

Todo dado de aluno aqui é sintético e gerado em memória — o repositório é
público e mapas de turma reais contêm dados pessoais (LGPD).
"""

import pandas as pd
import pytest

import core.manipulacao as manipulacao


def mapa_sintetico(curso="TÉCNICO EM TRÂNSITO", bimestre=1, turma="TRA.1A",
                   disciplinas=None, alunos=None):
    """Devolve o DataFrame bruto de um Mapa de Turma do SIGAA (.xls).

    Monta o cabeçalho (Curso/Etapa/Período Letivo/Turma), a tabela de notas
    e faltas (uma coluna "N" e uma "F" por disciplina) e o bloco LEGENDA,
    imitando o layout lido por `core.manipulacao`.

    - `disciplinas`: dict {codigo: nome_da_legenda}.
    - `alunos`: lista de tuplas (matricula, nome, {cod: nota}, {cod: faltas}).
    """
    if isinstance(bimestre, int):
        bimestre = f"{bimestre}º Bimestre"
    if disciplinas is None:
        disciplinas = {
            "MAT": "Matemática I",
            "POR": "Língua Portuguesa I",
            "TRA01": "Legislação de Trânsito",
        }

    codigos = list(disciplinas)
    linhas = [
        ["Curso:", curso],
        ["Etapa:", bimestre],
        ["Período Letivo:", "2026/1"],
        ["Turma:", turma],
        [],
    ]

    cabecalho = ["Matrícula", "Nome do Aluno"]
    tipos = ["", ""]
    for codigo in codigos:
        cabecalho += [codigo, codigo]
        tipos += ["N", "F"]
    linhas.append(cabecalho)
    linhas.append(tipos)

    if alunos is None:
        alunos = [
            ("20260000001", "Aluno 1",
             {c: 15.0 for c in codigos}, {c: 2 for c in codigos}),
            ("20260000002", "Aluno 2",
             {c: 12.0 for c in codigos}, {c: 0 for c in codigos}),
        ]
    for matricula, nome, notas, faltas in alunos:
        linha = [matricula, nome]
        for codigo in codigos:
            linha += [str(notas.get(codigo, 0.0)), str(faltas.get(codigo, 0))]
        linhas.append(linha)

    linhas.append([])
    linhas.append(["", "LEGENDA", ""])
    for codigo, nome in disciplinas.items():
        linhas.append(["", codigo, nome])

    n_colunas = max(len(linha) for linha in linhas)
    return pd.DataFrame(
        [linha + [None] * (n_colunas - len(linha)) for linha in linhas])


def mapa_final_sintetico(
    curso="TÉCNICO EM TRÂNSITO",
    etapa="Nota Anual (1+2+3+4B)",
    turma="TRA.1A",
    disciplinas=None,
    alunos=None,
    disciplinas_com_coluna_vazia=None,
):
    """Devolve o DataFrame bruto de um Mapa Final do SIGAA (.xls).

    Reproduz o layout real da etapa ``Nota Anual (1+2+3+4B)``: notas na escala
    0–100, coluna ``Situação`` após o nome, ``Total Faltas`` ao final, uma
    disciplina com coluna vazia entre ``N`` e ``F`` (como ``1TLP1.INT``) e um
    aluno com notas vazias (``NaN``) em algumas disciplinas.

    - ``disciplinas``: dict {codigo: nome_da_legenda}.
    - ``alunos``: lista de tuplas (matricula, nome, {cod: nota|None}, {cod: faltas}).
    - ``disciplinas_com_coluna_vazia``: iterável de códigos que ocupam 3 colunas
      (``N``, coluna vazia sem rótulo, ``F``). Por padrão, ``{"1TLP1.INT"}`` se
      esse código estiver em ``disciplinas``.
    """
    if disciplinas is None:
        disciplinas = {
            "1MAT.006": "MATEMÁTICA - 1ª SÉRIE",
            "1TLP1.INT": "LÍNGUA PORTUGUESA - 1ª SÉRIE",
            "1TT.009": "PLANEJAMENTO DE TRANSPORTES",
        }

    codigos = list(disciplinas)
    if disciplinas_com_coluna_vazia is None:
        cols_vazias = {"1TLP1.INT"} if "1TLP1.INT" in disciplinas else set()
    else:
        cols_vazias = set(disciplinas_com_coluna_vazia)

    linhas = [
        ["Curso:", curso],
        ["Etapa:", etapa],
        ["Período Letivo:", "2026/1"],
        ["Turma:", turma],
        [],
    ]

    cabecalho = ["Matrícula", "Nome do Aluno", "Situação"]
    tipos = ["", "", ""]
    for codigo in codigos:
        if codigo in cols_vazias:
            cabecalho += [codigo, None, None]
            tipos += ["N", None, "F"]
        else:
            cabecalho += [codigo, None]
            tipos += ["N", "F"]
    cabecalho += ["Total Faltas"]
    tipos += [None]
    linhas.append(cabecalho)
    linhas.append(tipos)

    if alunos is None:
        notas_aprovado = {c: float(75 + 5 * i) for i, c in enumerate(codigos)}
        faltas_aprovado = {c: 4 + 2 * i for i, c in enumerate(codigos)}
        notas_rec = {c: (52.0 if i == 0 else 68.0) for i, c in enumerate(codigos)}
        faltas_rec = {c: 10 + i for i, c in enumerate(codigos)}
        notas_parcial = {
            c: (None if i % 2 == 1 else 80.0) for i, c in enumerate(codigos)
        }
        faltas_parcial = {
            c: (0 if i % 2 == 1 else 2) for i, c in enumerate(codigos)
        }
        alunos = [
            ("20260000001", "Aluno Aprovado", notas_aprovado, faltas_aprovado),
            ("20260000002", "Aluno Recuperação", notas_rec, faltas_rec),
            ("20260000003", "Aluno Sem Nota Parcial", notas_parcial, faltas_parcial),
        ]

    for matricula, nome, notas, faltas in alunos:
        linha = [matricula, nome, "ATIVO"]
        total_faltas = 0
        for codigo in codigos:
            nota = notas.get(codigo)
            nota_cel = None if nota is None or pd.isna(nota) else str(nota)

            falta = faltas.get(codigo, 0)
            if falta is None or pd.isna(falta):
                falta_cel = None
            else:
                falta_cel = str(falta)
                total_faltas += int(falta)

            if codigo in cols_vazias:
                linha += [nota_cel, None, falta_cel]
            else:
                linha += [nota_cel, falta_cel]
        linha.append(str(total_faltas))
        linhas.append(linha)

    linhas.append([])
    linhas.append(["", "LEGENDA", ""])
    for codigo, nome in disciplinas.items():
        linhas.append(["", codigo, nome])

    n_colunas = max(len(linha) for linha in linhas)
    return pd.DataFrame(
        [linha + [None] * (n_colunas - len(linha)) for linha in linhas])


@pytest.fixture(autouse=True)
def _ler_xls_sintetico(monkeypatch):
    """Faz `_ler_xls_bruto` aceitar os DataFrames sintéticos como se fossem XLS.

    Com isso, os testes entregam o DataFrame do helper no lugar do arquivo,
    sem versionar `.xls` reais nem depender de arquivo fora do repositório.
    """
    original = manipulacao._ler_xls_bruto

    def _ler(arquivo_xls):
        if isinstance(arquivo_xls, pd.DataFrame):
            return arquivo_xls
        return original(arquivo_xls)

    monkeypatch.setattr(manipulacao, "_ler_xls_bruto", _ler)


@pytest.fixture(autouse=True)
def _fechar_figuras_matplotlib():
    """Fecha as figuras matplotlib após cada teste — os gráficos do relatório
    são criados via pyplot e ficariam retidos em memória entre os testes."""
    yield
    import matplotlib.pyplot as plt
    plt.close('all')
