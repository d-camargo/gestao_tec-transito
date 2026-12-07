"""Testes do capítulo 'Resultado Final do Ano' no relatório PDF da turma.

Gera o PDF da turma seguindo o roteiro de `tests/test_cabecalho_tabelas.py`
(3 bimestres + multibimestral) com `resultado_final` calculado por
`calcular_resultado_final` sobre dados sintéticos e inspeciona o texto extraído
com `fitz` (PyMuPDF).
"""

import re
import pandas as pd
import pytest
from reportlab.platypus import Table, TableStyle

from core.relatorios import (
    calcular_estatisticas,
    calcular_estatisticas_multibimestre,
    criar_relatorio_pdf,
    gerar_todos_graficos,
)
from core.resultado_final import calcular_resultado_final
from tests.test_cabecalho_tabelas import (
    _gerar_pdf_tres_bimestres,
    _verificar_comandos_tabelas,
)
from tests.test_pdf_ponta_a_ponta import _turma


DISCIPLINAS_FINAIS = {
    "1MAT.006": "MATEMÁTICA - 2ª SÉRIE",
    "1FIS.001": "FÍSICA - 2ª SÉRIE",
    "1QUI.001": "QUÍMICA - 2ª SÉRIE",
    "1POR.001": "LÍNGUA PORTUGUESA - 2ª SÉRIE",
    "1BIO.001": "BIOLOGIA - 2ª SÉRIE",
    "1TRA.001": "LEGISLAÇÃO DE TRÂNSITO",
}

VERBETES_RESULTADO_FINAL = (
    "Nota Anual (mapa final)",
    "Reprovação Direta",
    "Possibilidade de Recuperação",
)


def _extrair_texto(buf):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    try:
        return "\n".join(pagina.get_text() for pagina in doc)
    finally:
        doc.close()


def _montar_dfs_finais(registros):
    codigos = list(DISCIPLINAS_FINAIS.keys())
    linhas_n = []
    linhas_f = []
    for matricula, nome, notas, faltas in registros:
        ln = {"matricula": matricula, "nome": nome}
        lf = {"matricula": matricula, "nome": nome}
        for cod in codigos:
            ln[cod] = notas.get(cod, 75.0)
            lf[cod] = faltas.get(cod, 0)
        linhas_n.append(ln)
        linhas_f.append(lf)
    return pd.DataFrame(linhas_n), pd.DataFrame(linhas_f)


def _gerar_pdf_tres_bimestres_com_resultado_final(resultado_final=None):
    """Reaproveita o roteiro de `_gerar_pdf_tres_bimestres` passando `resultado_final`."""
    conjuntos = [_turma(1, seed=0), _turma(2, seed=1), _turma(3, seed=2)]
    estatisticas_multibimestre = calcular_estatisticas_multibimestre(conjuntos)
    df_notas, df_faltas, disciplinas, metadados = conjuntos[-1]
    stats = calcular_estatisticas(
        df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados
    )
    figuras = gerar_todos_graficos(df_notas, "Trânsito", disciplinas, stats, df_faltas)
    return criar_relatorio_pdf(
        "Trânsito",
        stats,
        figuras,
        estatisticas_multibimestre=estatisticas_multibimestre,
        resultado_final=resultado_final,
    )


def _trecho_corpo_resultado_final(texto):
    """Recorta o texto a partir do título do capítulo no corpo (última ocorrência)."""
    pos = texto.rindex("Resultado Final do Ano")
    return texto[pos:]


def _dados_turma_mista():
    cods = list(DISCIPLINAS_FINAIS.keys())
    return _montar_dfs_finais([
        # Aprovada em tudo, poucas faltas
        ("20260000101", "Helena Aprovada", {}, {cods[0]: 4}),
        # Recuperação: 2 disciplinas < 60
        (
            "20260000102",
            "Beatriz Recuperacao",
            {cods[0]: 52.0, cods[1]: 48.0},
            {cods[0]: 5},
        ),
        # Reprovação direta por nota (< 40 em 3 disciplinas)
        (
            "20260000103",
            "Daniel Tres Abaixo40",
            {cods[0]: 20.0, cods[1]: 30.0, cods[2]: 39.0},
            {cods[0]: 4},
        ),
        # Boas notas, mas 30 faltas (> 25 em CH=100 → infrequente com CH)
        (
            "20260000104",
            "Igor Infrequente",
            {},
            {cods[0]: 18, cods[1]: 12},
        ),
    ])


def test_pdf_resultado_final_sem_ch():
    """Sem CH: ordem após Análise Multibimestral, aviso CEPE-013/2022, frase de
    infrequência não avaliada, reprovado por 3 < 40 e aluno em recuperação."""
    df_n, df_f = _dados_turma_mista()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)

    buf = _gerar_pdf_tres_bimestres_com_resultado_final(resultado_final=rf)
    texto = _extrair_texto(buf)

    # Título presente e DEPOIS de "Análise Multibimestral" (no sumário e no corpo)
    assert "Análise Multibimestral" in texto
    assert "Resultado Final do Ano" in texto
    assert texto.index("Análise Multibimestral") < texto.index("Resultado Final do Ano")
    assert texto.rindex("Análise Multibimestral") < texto.rindex("Resultado Final do Ano")

    # Os 3 verbetes condicionais do glossário presentes
    for verbete in VERBETES_RESULTADO_FINAL:
        assert verbete in texto

    corpo_rf = _trecho_corpo_resultado_final(texto)

    # Caixa de aviso antes do Quadro Geral cita Resolução CEPE-013/2022
    pos_quadro = corpo_rf.index("Quadro Geral do Ano")
    trecho_abertura = corpo_rf[:pos_quadro]
    assert "Quadro de acompanhamento" in trecho_abertura
    assert "Resolução CEPE-013/2022" in trecho_abertura

    # Subseção Reprovações Diretas (entre o título dela e Recuperação)
    pos_rep = corpo_rf.index("Reprovações Diretas")
    pos_rec = corpo_rf.index("Alunos com Possibilidade de Recuperação")
    pos_disc = corpo_rf.index("Resultado por Disciplina")
    pos_aluno = corpo_rf.index("Resultado Final por Aluno")
    trecho_rep = corpo_rf[pos_rep:pos_rec]
    trecho_rec = corpo_rf[pos_rec:pos_disc]
    trecho_disc = corpo_rf[pos_disc:pos_aluno]
    trecho_aluno = corpo_rf[pos_aluno:]

    assert "Reprovação por infrequência (Art. 61, III) não avaliada" in trecho_rep
    assert "Daniel Tres Abaixo40" in trecho_rep
    # Sem CH, Igor não é listado em Reprovações Diretas
    assert "Igor Infrequente" not in trecho_rep

    # Aluno em recuperação presente na subseção de Recuperação
    assert "Beatriz Recuperacao" in trecho_rec

    # Subseção Resultado por Disciplina (D6: Abaixo de 60 / Abaixo de 40, vírgula decimal)
    assert re.search(r"Tabela \d+ – Resultado final por disciplina", trecho_disc)
    assert "Abaixo de 60" in trecho_disc
    assert "Abaixo de 40" in trecho_disc
    assert "Matemática - 2ª Série" in trecho_disc
    assert "55,5" in trecho_disc
    assert "7,8" in trecho_disc
    assert "100,0%" in trecho_disc
    # Remove apenas a numeração da seção seguinte (ex.: "6.5 ") no fim do recorte
    trecho_disc_sem_sec = re.sub(r"\n\d+\.\d+\s*$", "", trecho_disc)
    assert not re.search(r"\b\d+\.\d+\b", trecho_disc_sem_sec)

    # Subseção Resultado Final por Aluno (D6: < 60 / < 40, sem Frequência, ordem alfabética, vírgula decimal)
    assert re.search(r"Tabela \d+ – Resultado final por aluno", trecho_aluno)
    assert "< 60" in trecho_aluno
    assert "< 40" in trecho_aluno
    assert "Frequência" not in trecho_aluno
    assert "75,0" in trecho_aluno
    assert not re.search(r"\b\d+\.\d+\b", trecho_aluno)
    ordem_alunos = [
        "Beatriz Recuperacao",
        "Daniel Tres Abaixo40",
        "Helena Aprovada",
        "Igor Infrequente",
    ]
    posicoes = [trecho_aluno.index(nome) for nome in ordem_alunos]
    assert posicoes == sorted(posicoes)


def test_pdf_resultado_final_com_ch_lista_infrequente():
    """Com CH informada: aluno infrequente aparece em Reprovações Diretas e a frase
    de infrequência não avaliada não aparece."""
    df_n, df_f = _dados_turma_mista()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=100)

    buf = _gerar_pdf_tres_bimestres_com_resultado_final(resultado_final=rf)
    texto = _extrair_texto(buf)
    corpo_rf = _trecho_corpo_resultado_final(texto)

    pos_rep = corpo_rf.index("Reprovações Diretas")
    pos_rec = corpo_rf.index("Alunos com Possibilidade de Recuperação")
    trecho_rep = corpo_rf[pos_rep:pos_rec]

    assert "Reprovação por infrequência (Art. 61, III) não avaliada" not in texto
    assert "Igor Infrequente" in trecho_rep
    assert "Reprovado por infrequência" in trecho_rep
    assert "Daniel Tres Abaixo40" in trecho_rep

    # Com CH, a tabela "Resultado Final por Aluno" exibe a coluna condicional Frequência
    pos_aluno = corpo_rf.index("Resultado Final por Aluno")
    trecho_aluno = corpo_rf[pos_aluno:]
    assert re.search(r"Tabela \d+ – Resultado final por aluno", trecho_aluno)
    assert "Frequência" in trecho_aluno
    assert "70,0%" in trecho_aluno  # Igor: 30 faltas em CH=100
    assert "96,0%" in trecho_aluno  # Helena: 4 faltas em CH=100


def test_pdf_resultado_final_reprovacoes_diretas_vazia_gera_paragrafo():
    """Quando não há reprovações diretas, exibe parágrafo em vez de tabela."""
    cods = list(DISCIPLINAS_FINAIS.keys())
    df_n, df_f = _montar_dfs_finais([
        ("20260000201", "Helena Aprovada", {}, {cods[0]: 2}),
        ("20260000202", "Beatriz Recuperacao", {cods[0]: 55.0}, {cods[0]: 3}),
    ])
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    assert rf["reprovacoes_diretas"].empty

    buf = _gerar_pdf_tres_bimestres_com_resultado_final(resultado_final=rf)
    texto = _extrair_texto(buf)
    corpo_rf = _trecho_corpo_resultado_final(texto)

    pos_rep = corpo_rf.index("Reprovações Diretas")
    pos_rec = corpo_rf.index("Alunos com Possibilidade de Recuperação")
    trecho_rep = corpo_rf[pos_rep:pos_rec]

    assert "Nenhum aluno enquadrado em reprovação direta" in trecho_rep
    assert "Alunos com reprovação direta" not in corpo_rf
    assert "Beatriz Recuperacao" in corpo_rf[pos_rec:]


def test_pdf_sem_resultado_final_nao_exibe_capitulo_nem_verbetes():
    """Sem `resultado_final`, nem o capítulo nem os 3 verbetes aparecem no PDF."""
    buf = _gerar_pdf_tres_bimestres()
    texto = _extrair_texto(buf)

    assert "Resultado Final do Ano" not in texto
    assert "Resolução CEPE-013/2022" not in texto
    for verbete in VERBETES_RESULTADO_FINAL:
        assert verbete not in texto


@pytest.mark.parametrize("ch_anual", [None, 100])
def test_cabecalhos_e_numeracao_tabelas_com_resultado_final(monkeypatch, ch_anual):
    """Tabelas do novo capítulo seguem o padrão de cabeçalho e numeração sequencial."""
    df_n, df_f = _dados_turma_mista()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=ch_anual)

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

    monkeypatch.setattr(Table, "setStyle", fake_set_style)
    buf = _gerar_pdf_tres_bimestres_com_resultado_final(resultado_final=rf)

    qtd_cabecalhos = _verificar_comandos_tabelas(comandos_interceptados)
    texto = _extrair_texto(buf)
    nums = [int(m) for m in re.findall(r"Tabela (\d+) –", texto)]

    assert len(nums) > 0
    assert nums == list(range(1, len(nums) + 1))
    # Mesmo invariante de test_numeracao_tabelas.py: glossário + painel geral (+2)
    assert len(nums) == qtd_cabecalhos + 2
    # As duas novas legendas do capítulo estão presentes na numeração
    assert re.search(r"Tabela \d+ – Resultado final por disciplina", texto)
    assert re.search(r"Tabela \d+ – Resultado final por aluno", texto)
