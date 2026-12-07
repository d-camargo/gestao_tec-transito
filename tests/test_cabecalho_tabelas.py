"""Testes de estilo do cabeçalho das tabelas dos relatórios PDF (turma e aluno).

Intercepta `Table.setStyle` via `monkeypatch` para inspecionar os comandos e células
aplicados a cada tabela gerada nos relatórios da turma e do aluno (1 e 3 bimestres).

Verifica:
(a) Todo comando BACKGROUND na linha 0 inteira ((0, 0) -> (-1, 0)) usa COR_CABECALHO_TABELA.
(b) Toda tabela com esse BACKGROUND tem também TEXTCOLOR na linha 0 igual a COR_TEXTO_CABECALHO_TABELA.
(c) Em toda tabela com cabeçalho, toda célula Paragraph da linha 0 tem style.textColor igual
    a COR_TEXTO_CABECALHO_TABELA.
(d) Cada cenário registra pelo menos uma tabela com cabeçalho (turma e aluno), e no da turma
    o de 3 bimestres registra mais tabelas com cabeçalho que o de 1 bimestre.
"""

import pandas as pd
from reportlab.platypus import Paragraph, Table, TableStyle

from core.relatorio_aluno import (
    comparar_aluno_turma,
    criar_relatorio_aluno_pdf,
    evolucao_aluno_turma,
)
from core.relatorios import (
    COR_CABECALHO_TABELA,
    COR_TEXTO_CABECALHO_TABELA,
    calcular_estatisticas,
    calcular_estatisticas_multibimestre,
    criar_relatorio_pdf,
    gerar_todos_graficos,
)
from core.resultado_final import (
    calcular_resultado_final,
    resultado_final_do_aluno,
)
from tests.test_pdf_ponta_a_ponta import _turma
from tests.test_relatorio_aluno import (
    _turma_sintetica,
    _turma_sintetica_tres_bimestres,
)


def _gerar_pdf_um_bimestre():
    """Gera o relatório PDF de 1 bimestre seguindo o roteiro de test_pdf_ponta_a_ponta."""
    df_notas, df_faltas, disciplinas, metadados = _turma(1)
    stats = calcular_estatisticas(
        df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados
    )
    figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
    return criar_relatorio_pdf('Trânsito', stats, figuras)


def _gerar_pdf_tres_bimestres():
    """Gera o relatório PDF de 3 bimestres seguindo o roteiro de test_pdf_ponta_a_ponta."""
    conjuntos = [_turma(1, seed=0), _turma(2, seed=1), _turma(3, seed=2)]
    estatisticas_multibimestre = calcular_estatisticas_multibimestre(conjuntos)
    df_notas, df_faltas, disciplinas, metadados = conjuntos[-1]
    stats = calcular_estatisticas(
        df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados
    )
    figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
    return criar_relatorio_pdf(
        'Trânsito',
        stats,
        figuras,
        estatisticas_multibimestre=estatisticas_multibimestre,
    )


def _gerar_pdf_aluno_um_bimestre():
    """Gera o relatório individual do aluno em 1 bimestre com faltas."""
    df_notas, df_faltas, disc_dict, meta = _turma_sintetica(1)
    estat = calcular_estatisticas(df_notas, disc_dict, df_faltas=df_faltas, metadados=meta)
    comp = comparar_aluno_turma(df_notas, df_faltas, disc_dict, estat, '2026001')
    return criar_relatorio_aluno_pdf('Trânsito', comp, estat)


def _gerar_pdf_aluno_tres_bimestres():
    """Gera o relatório individual do aluno em 3 bimestres com faltas."""
    grupo = _turma_sintetica_tres_bimestres(com_faltas=True)
    df_notas, df_faltas, disc_dict, meta = grupo[-1]
    estat = calcular_estatisticas(df_notas, disc_dict, df_faltas=df_faltas, metadados=meta)
    comp = comparar_aluno_turma(df_notas, df_faltas, disc_dict, estat, '2026001')
    evo = evolucao_aluno_turma(grupo, '2026001')
    return criar_relatorio_aluno_pdf('Trânsito', comp, estat, evolucao=evo)


def _gerar_pdf_aluno_com_resultado_final():
    """Gera o relatório individual do aluno em 3 bimestres com resultado final (recuperação)."""
    grupo = _turma_sintetica_tres_bimestres(com_faltas=True)
    df_notas, df_faltas, disc_dict, meta = grupo[-1]
    estat = calcular_estatisticas(df_notas, disc_dict, df_faltas=df_faltas, metadados=meta)
    comp = comparar_aluno_turma(df_notas, df_faltas, disc_dict, estat, '2026002')
    evo = evolucao_aluno_turma(grupo, '2026002')

    disc_finais = {
        'MAT': 'MATEMÁTICA - 2ª SÉRIE',
        'FIS': 'FÍSICA - 2ª SÉRIE',
        'QUI': 'QUÍMICA - 2ª SÉRIE',
    }
    df_notas_rf = pd.DataFrame({
        'matricula': ['2026001', '2026002'],
        'nome': ['Ana', 'Beto'],
        'MAT': [80.0, 52.0],
        'FIS': [75.0, 38.0],
        'QUI': [82.0, 70.0],
    })
    df_faltas_rf = pd.DataFrame({
        'matricula': ['2026001', '2026002'],
        'nome': ['Ana', 'Beto'],
        'MAT': [2, 6],
        'FIS': [1, 4],
        'QUI': [0, 2],
    })
    rf = calcular_resultado_final(df_notas_rf, df_faltas_rf, disc_finais, ch_anual=100)
    rf_beto = resultado_final_do_aluno(rf, '2026002')
    return criar_relatorio_aluno_pdf(
        'Trânsito',
        comp,
        estat,
        evolucao=evo,
        resultado_final_aluno=rf_beto,
    )


def _verificar_comandos_tabelas(lista_comandos_tabelas):
    """Valida asserções sobre os comandos de estilo e cor de texto das células da linha 0.

    Retorna o número de tabelas que possuem cabeçalho padronizado.
    """
    total_com_cabecalho = 0

    for cmds, linha_0 in lista_comandos_tabelas:
        bg_cabecalho_cmds = [
            c for c in cmds
            if c[0] == 'BACKGROUND' and c[1] == (0, 0) and c[2] == (-1, 0)
        ]

        # (a) Todo comando BACKGROUND cujo intervalo é a linha 0 inteira usa COR_CABECALHO_TABELA
        for cmd in bg_cabecalho_cmds:
            cor_bg = cmd[3]
            assert cor_bg == COR_CABECALHO_TABELA, (
                f"Comando BACKGROUND na linha 0 usou {cor_bg}, esperado {COR_CABECALHO_TABELA}"
            )

        # (b) Toda tabela com esse BACKGROUND tem também TEXTCOLOR na linha 0 igual a COR_TEXTO_CABECALHO_TABELA
        if bg_cabecalho_cmds:
            total_com_cabecalho += 1
            tc_cabecalho_cmds = [
                c for c in cmds
                if c[0] == 'TEXTCOLOR' and c[1] == (0, 0) and c[2] == (-1, 0)
            ]
            assert any(cmd[3] == COR_TEXTO_CABECALHO_TABELA for cmd in tc_cabecalho_cmds), (
                f"Tabela com BACKGROUND de cabeçalho não tem TEXTCOLOR={COR_TEXTO_CABECALHO_TABELA} "
                f"na linha 0. Comandos TEXTCOLOR encontrados: {tc_cabecalho_cmds}"
            )

            # (c) Toda célula Paragraph da linha 0 tem style.textColor == COR_TEXTO_CABECALHO_TABELA
            for celula in linha_0:
                if isinstance(celula, Paragraph):
                    assert celula.style.textColor == COR_TEXTO_CABECALHO_TABELA, (
                        f"Célula Paragraph com texto '{celula.text}' na linha 0 tem "
                        f"textColor={celula.style.textColor}, esperado {COR_TEXTO_CABECALHO_TABELA}"
                    )

    return total_com_cabecalho


def test_cabecalho_tabelas_um_e_tres_bimestres(monkeypatch):
    """Intercepta Table.setStyle para verificar as cores do cabeçalho em 1 e 3 bimestres."""
    comandos_interceptados = []
    original_set_style = Table.setStyle

    def fake_set_style(self, tblstyle):
        if isinstance(tblstyle, TableStyle):
            cmds = tblstyle.getCommands()
        elif isinstance(tblstyle, (list, tuple)):
            cmds = TableStyle(tblstyle).getCommands()
        else:
            cmds = []
        comandos_interceptados.append((list(cmds), self._cellvalues[0]))
        return original_set_style(self, tblstyle)

    monkeypatch.setattr(Table, 'setStyle', fake_set_style)

    # Cenário 1: 1 bimestre
    comandos_interceptados.clear()
    _gerar_pdf_um_bimestre()
    tabelas_1_bim = list(comandos_interceptados)
    qtd_cabecalhos_1 = _verificar_comandos_tabelas(tabelas_1_bim)

    # Cenário 2: 3 bimestres
    comandos_interceptados.clear()
    _gerar_pdf_tres_bimestres()
    tabelas_3_bim = list(comandos_interceptados)
    qtd_cabecalhos_3 = _verificar_comandos_tabelas(tabelas_3_bim)

    # (d) Cada cenário registra pelo menos uma tabela com cabeçalho,
    # e o de 3 bimestres mais que o de 1 (as 5.x só existem nele)
    assert qtd_cabecalhos_1 >= 1, (
        f"Cenário de 1 bimestre não registrou nenhuma tabela com cabeçalho (total={qtd_cabecalhos_1})"
    )
    assert qtd_cabecalhos_3 >= 1, (
        f"Cenário de 3 bimestres não registrou nenhuma tabela com cabeçalho (total={qtd_cabecalhos_3})"
    )
    assert qtd_cabecalhos_3 > qtd_cabecalhos_1, (
        f"Cenário de 3 bimestres ({qtd_cabecalhos_3}) deveria registrar mais tabelas com cabeçalho "
        f"do que o cenário de 1 bimestre ({qtd_cabecalhos_1})"
    )


def test_cabecalho_tabelas_relatorio_aluno(monkeypatch):
    """Intercepta Table.setStyle para verificar as cores do cabeçalho no relatório do aluno."""
    comandos_interceptados = []
    original_set_style = Table.setStyle

    def fake_set_style(self, tblstyle):
        if isinstance(tblstyle, TableStyle):
            cmds = tblstyle.getCommands()
        elif isinstance(tblstyle, (list, tuple)):
            cmds = TableStyle(tblstyle).getCommands()
        else:
            cmds = []
        comandos_interceptados.append((list(cmds), self._cellvalues[0]))
        return original_set_style(self, tblstyle)

    monkeypatch.setattr(Table, 'setStyle', fake_set_style)

    # Cenário 1: 1 bimestre com faltas
    comandos_interceptados.clear()
    _gerar_pdf_aluno_um_bimestre()
    tabelas_1_bim = list(comandos_interceptados)
    qtd_cabecalhos_1 = _verificar_comandos_tabelas(tabelas_1_bim)

    # Cenário 2: 3 bimestres com faltas
    comandos_interceptados.clear()
    _gerar_pdf_aluno_tres_bimestres()
    tabelas_3_bim = list(comandos_interceptados)
    qtd_cabecalhos_3 = _verificar_comandos_tabelas(tabelas_3_bim)

    # Cenário 3: 3 bimestres com faltas + resultado_final_aluno
    comandos_interceptados.clear()
    _gerar_pdf_aluno_com_resultado_final()
    tabelas_rf = list(comandos_interceptados)
    qtd_cabecalhos_rf = _verificar_comandos_tabelas(tabelas_rf)

    # Exige >= 1 tabela com cabeçalho por cenário e mais tabelas quando há resultado final
    assert qtd_cabecalhos_1 >= 1, (
        f"Relatório do aluno em 1 bimestre não registrou nenhuma tabela com cabeçalho (total={qtd_cabecalhos_1})"
    )
    assert qtd_cabecalhos_3 >= 1, (
        f"Relatório do aluno em 3 bimestres não registrou nenhuma tabela com cabeçalho (total={qtd_cabecalhos_3})"
    )
    assert qtd_cabecalhos_rf > qtd_cabecalhos_3, (
        f"Relatório do aluno com resultado final ({qtd_cabecalhos_rf}) deveria registrar mais tabelas "
        f"com cabeçalho do que o de 3 bimestres sem resultado final ({qtd_cabecalhos_3})"
    )
