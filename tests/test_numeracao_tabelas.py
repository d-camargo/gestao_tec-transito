"""Testes de numeração sequencial das tabelas nos relatórios PDF (turma e aluno).

Verifica:
(a) Teste unitário de `legenda_tabela(3, 'X')`: texto puro 'Tabela 3 – X',
    estilo 'LegendaTabela' com keepWithNext verdadeiro.
(b) Para o relatório da turma (1 e 3 bimestres) e do aluno (1 e 3 bimestres com faltas),
    extrai o texto do PDF com fitz, busca os números com a regex `Tabela (\\d+) –` e
    afirma que a lista é exatamente [1, 2, ..., N] (sequencial, sem buraco nem repetição).
(c) Afirma que N do relatório da turma de 3 bimestres é maior que o de 1 bimestre.
(d) Com Table.setStyle interceptado, afirma que N é igual ao número de tabelas com
    BACKGROUND de cabeçalho mais 2 (glossário e painel) no relatório da turma, e igual
    ao número de tabelas com cabeçalho no do aluno.
"""

import re
import pytest
from reportlab.platypus import Table, TableStyle

from core.relatorios import COR_CABECALHO_TABELA, legenda_tabela
from tests.test_cabecalho_tabelas import (
    _gerar_pdf_aluno_com_resultado_final,
    _gerar_pdf_aluno_tres_bimestres,
    _gerar_pdf_aluno_um_bimestre,
    _gerar_pdf_tres_bimestres,
    _gerar_pdf_um_bimestre,
)

_ORIGINAL_SET_STYLE = Table.setStyle


def _extrair_numeros_tabelas(buf):
    """Extrai os números das legendas de tabelas a partir do texto do PDF com fitz."""
    fitz = pytest.importorskip('fitz')
    doc = fitz.open(stream=buf.getvalue(), filetype='pdf')
    try:
        texto = '\n'.join(pagina.get_text() for pagina in doc)
    finally:
        doc.close()
    return [int(m) for m in re.findall(r'Tabela (\d+) –', texto)]


def _interceptar_e_gerar(gerador_pdf, monkeypatch):
    """Gera o PDF interceptando Table.setStyle e conta tabelas com BACKGROUND de cabeçalho."""
    comandos_interceptados = []

    def fake_set_style(self, tblstyle):
        if isinstance(tblstyle, TableStyle):
            cmds = tblstyle.getCommands()
        elif isinstance(tblstyle, (list, tuple)):
            cmds = TableStyle(tblstyle).getCommands()
        else:
            cmds = []
        comandos_interceptados.append(list(cmds))
        return _ORIGINAL_SET_STYLE(self, tblstyle)

    monkeypatch.setattr(Table, 'setStyle', fake_set_style)
    buf = gerador_pdf()

    total_com_cabecalho = 0
    for cmds in comandos_interceptados:
        bg_cabecalho = any(
            c[0] == 'BACKGROUND' and c[1] == (0, 0) and c[2] == (-1, 0) and c[3] == COR_CABECALHO_TABELA
            for c in cmds
        )
        if bg_cabecalho:
            total_com_cabecalho += 1

    return buf, total_com_cabecalho


def test_unitario_legenda_tabela():
    """(a) Teste unitário de legenda_tabela(3, 'X'): texto puro, estilo LegendaTabela e keepWithNext."""
    p = legenda_tabela(3, 'X')
    assert p.getPlainText() == 'Tabela 3 – X'
    assert re.sub(r'<[^>]+>', '', p.text) == 'Tabela 3 – X'
    assert p.style.name == 'LegendaTabela'
    assert bool(p.style.keepWithNext) is True


def test_numeracao_tabelas_relatorio_turma(monkeypatch):
    """(b, c, d) Numeração sequencial e contagem de tabelas no relatório da turma em 1 e 3 bimestres."""
    # 1 bimestre
    buf_1, qtd_cab_1 = _interceptar_e_gerar(_gerar_pdf_um_bimestre, monkeypatch)
    nums_1 = _extrair_numeros_tabelas(buf_1)
    n_1 = len(nums_1)

    assert n_1 > 0
    assert nums_1 == list(range(1, n_1 + 1))
    assert n_1 == qtd_cab_1 + 2

    # 3 bimestres
    buf_3, qtd_cab_3 = _interceptar_e_gerar(_gerar_pdf_tres_bimestres, monkeypatch)
    nums_3 = _extrair_numeros_tabelas(buf_3)
    n_3 = len(nums_3)

    assert n_3 > 0
    assert nums_3 == list(range(1, n_3 + 1))
    assert n_3 == qtd_cab_3 + 2

    # (c) N de 3 bimestres é maior que o de 1 bimestre
    assert n_3 > n_1


def test_numeracao_tabelas_relatorio_aluno(monkeypatch):
    """(b, d) Numeração sequencial e contagem de tabelas no relatório do aluno em 1 e 3 bimestres com faltas."""
    # 1 bimestre com faltas
    buf_1, qtd_cab_1 = _interceptar_e_gerar(_gerar_pdf_aluno_um_bimestre, monkeypatch)
    nums_1 = _extrair_numeros_tabelas(buf_1)
    n_1 = len(nums_1)

    assert n_1 > 0
    assert nums_1 == list(range(1, n_1 + 1))
    assert n_1 == qtd_cab_1

    # 3 bimestres com faltas
    buf_3, qtd_cab_3 = _interceptar_e_gerar(_gerar_pdf_aluno_tres_bimestres, monkeypatch)
    nums_3 = _extrair_numeros_tabelas(buf_3)
    n_3 = len(nums_3)

    assert n_3 > 0
    assert nums_3 == list(range(1, n_3 + 1))
    assert n_3 == qtd_cab_3

    # 3 bimestres com faltas + resultado_final_aluno
    buf_rf, qtd_cab_rf = _interceptar_e_gerar(_gerar_pdf_aluno_com_resultado_final, monkeypatch)
    nums_rf = _extrair_numeros_tabelas(buf_rf)
    n_rf = len(nums_rf)

    assert n_rf > 0
    assert nums_rf == list(range(1, n_rf + 1))
    assert n_rf == qtd_cab_rf
    assert n_rf > n_3
