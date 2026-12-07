"""Testes da seção 'Resultado Final do Ano' no relatório individual PDF do aluno.

Reaproveita os helpers de `tests/test_relatorio_aluno.py` para os dados
bimestrais e monta `resultado_final` via `calcular_resultado_final` e
`resultado_final_do_aluno` sobre notas anuais sintéticas (escala 0–100).
Extrai o texto do PDF com `fitz` (PyMuPDF) para validar conteúdo, ordem,
enquadramento normativo (Resolução CEPE-013/2022) e privacidade (LGPD).
"""

import re

import pandas as pd
import pytest

from core.relatorio_aluno import (
    comparar_aluno_turma,
    criar_relatorio_aluno_pdf,
    evolucao_aluno_turma,
)
from core.relatorios import calcular_estatisticas
from core.resultado_final import (
    calcular_resultado_final,
    resultado_final_do_aluno,
)
from tests.test_relatorio_aluno import (
    _turma_sintetica,
    _turma_sintetica_tres_bimestres,
)


DISCIPLINAS_FINAIS = {
    "1MAT.006": "MATEMÁTICA - 2ª SÉRIE",
    "1FIS.001": "FÍSICA - 2ª SÉRIE",
    "1QUI.001": "QUÍMICA - 2ª SÉRIE",
    "1POR.001": "LÍNGUA PORTUGUESA - 2ª SÉRIE",
    "1BIO.001": "BIOLOGIA - 2ª SÉRIE",
    "1TRA.001": "LEGISLAÇÃO DE TRÂNSITO",
}

ALUNOS_TURMA = {
    "2026001": "Ana",
    "2026002": "Beto",
    "2026003": "Caio",
    "2026004": "Duda",
    "2026005": "Elis",
}


def _extrair_texto(buf):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    try:
        texto = "\n".join(pagina.get_text() for pagina in doc)
    finally:
        doc.close()
    # Colunas estreitas da tabela de situação quebram rotulo/fundamento em
    # várias linhas; normalizar espaços mantém as asserções de frase válidas.
    return " ".join(texto.split())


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


def _dados_finais_turma():
    """Monta mapa final sintético (notas 0–100) cobrindo todas as situações."""
    cods = list(DISCIPLINAS_FINAIS.keys())
    return _montar_dfs_finais([
        # 2026001 - Ana: Aprovada em todas as disciplinas
        ("2026001", "Ana", {}, {cods[0]: 4}),
        # 2026002 - Beto: Recuperação (2 disciplinas < 60: MAT=52,0 -> 8,0; FIS=35,0 -> 25,0)
        (
            "2026002",
            "Beto",
            {cods[0]: 52.0, cods[1]: 35.0},
            {cods[0]: 5},
        ),
        # 2026003 - Caio: Reprovado direto — nota (3 < 40 → Art. 61, II)
        (
            "2026003",
            "Caio",
            {cods[0]: 15.0, cods[1]: 25.0, cods[2]: 38.0},
            {cods[0]: 3},
        ),
        # 2026004 - Duda: Reprovado direto — nota (5 < 60, todas >= 40 → Art. 61, I)
        (
            "2026004",
            "Duda",
            {
                cods[0]: 42.0,
                cods[1]: 48.0,
                cods[2]: 51.0,
                cods[3]: 55.0,
                cods[4]: 58.0,
            },
            {cods[0]: 2},
        ),
        # 2026005 - Elis: Infrequente com CH=100 (30 faltas → 70,0% < 75% → Art. 61, III)
        (
            "2026005",
            "Elis",
            {},
            {cods[0]: 18, cods[1]: 12},
        ),
        # 2026006 - Fabio: colega extra presente apenas no mapa final (teste LGPD)
        (
            "2026006",
            "Fabio Colega",
            {cods[0]: 30.0},
            {cods[0]: 10},
        ),
    ])


def _gerar_pdf_aluno(matricula, resultado_final_aluno=None, tres_bimestres=False):
    if tres_bimestres:
        grupo = _turma_sintetica_tres_bimestres(com_faltas=True)
        df_notas, df_faltas, disc_dict, meta = grupo[-1]
        estat = calcular_estatisticas(
            df_notas, disc_dict, df_faltas=df_faltas, metadados=meta
        )
        comp = comparar_aluno_turma(df_notas, df_faltas, disc_dict, estat, matricula)
        evo = evolucao_aluno_turma(grupo, matricula)
        return criar_relatorio_aluno_pdf(
            "Trânsito",
            comp,
            estat,
            evolucao=evo,
            resultado_final_aluno=resultado_final_aluno,
        )

    df_notas, df_faltas, disc_dict, meta = _turma_sintetica(1)
    estat = calcular_estatisticas(
        df_notas, disc_dict, df_faltas=df_faltas, metadados=meta
    )
    comp = comparar_aluno_turma(df_notas, df_faltas, disc_dict, estat, matricula)
    return criar_relatorio_aluno_pdf(
        "Trânsito",
        comp,
        estat,
        resultado_final_aluno=resultado_final_aluno,
    )


def _assert_lgpd(texto, matricula_escolhida):
    """Afirma que nenhum outro aluno (nome ou matrícula) aparece no texto do PDF."""
    nome_escolhido = ALUNOS_TURMA[matricula_escolhida]
    assert nome_escolhido in texto
    assert matricula_escolhida in texto

    for mat, nome in ALUNOS_TURMA.items():
        if mat == matricula_escolhida:
            continue
        assert mat not in texto
        assert not re.search(rf"\b{re.escape(nome)}\b", texto)

    assert "Fabio Colega" not in texto
    assert "Fabio" not in texto
    assert "2026006" not in texto


def test_pdf_aluno_recuperacao_e_ordem_secoes():
    """Aluno em recuperação: seção depois de 'Desempenho por Disciplina',
    CEPE-013/2022, 'Direito à recuperação', disciplinas < 60, pontos faltantes e LGPD."""
    df_n, df_f = _dados_finais_turma()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    rf_beto = resultado_final_do_aluno(rf, "2026002")

    buf = _gerar_pdf_aluno("2026002", resultado_final_aluno=rf_beto)
    texto = _extrair_texto(buf)

    assert "Desempenho por Disciplina" in texto
    assert "Resultado Final do Ano" in texto
    assert texto.index("Desempenho por Disciplina") < texto.index("Resultado Final do Ano")

    trecho_rf = texto[texto.index("Resultado Final do Ano"):]
    assert "Resolução CEPE-013/2022" in trecho_rf
    assert "Direito à recuperação" in trecho_rf
    assert "não avaliada" in trecho_rf

    # Disciplinas abaixo de 60 e pontos que faltam (Física 35,0 -> 25,0; Matemática 52,0 -> 8,0)
    assert "Física - 2ª Série" in trecho_rf
    assert "35,0" in trecho_rf
    assert "25,0" in trecho_rf
    assert "Matemática - 2ª Série" in trecho_rf
    assert "52,0" in trecho_rf
    assert "8,0" in trecho_rf
    # Disciplinas aprovadas não devem constar na tabela de disciplinas abaixo de 60
    assert "Biologia - 2ª Série" not in trecho_rf

    _assert_lgpd(texto, "2026002")


def test_pdf_aluno_reprovado_direto_tres_abaixo_40():
    """Aluno com 3 disciplinas < 40: 'Reprovado direto — nota', 'Art. 61, II'
    e a lista das 3 disciplinas."""
    df_n, df_f = _dados_finais_turma()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    rf_caio = resultado_final_do_aluno(rf, "2026003")

    buf = _gerar_pdf_aluno("2026003", resultado_final_aluno=rf_caio)
    texto = _extrair_texto(buf)
    trecho_rf = texto[texto.index("Resultado Final do Ano"):]

    assert "Resolução CEPE-013/2022" in trecho_rf
    assert "Reprovado direto — nota" in trecho_rf
    assert "Art. 61, II" in trecho_rf
    assert "Matemática - 2ª Série" in trecho_rf
    assert "Física - 2ª Série" in trecho_rf
    assert "Química - 2ª Série" in trecho_rf
    assert "15,0" in trecho_rf
    assert "25,0" in trecho_rf
    assert "38,0" in trecho_rf
    assert "Biologia - 2ª Série" not in trecho_rf

    _assert_lgpd(texto, "2026003")


def test_pdf_aluno_reprovado_direto_cinco_abaixo_60():
    """Aluno com 5 disciplinas < 60: 'Reprovado direto — nota' e 'Art. 61, I'."""
    df_n, df_f = _dados_finais_turma()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    rf_duda = resultado_final_do_aluno(rf, "2026004")

    buf = _gerar_pdf_aluno("2026004", resultado_final_aluno=rf_duda)
    texto = _extrair_texto(buf)
    trecho_rf = texto[texto.index("Resultado Final do Ano"):]

    assert "Resolução CEPE-013/2022" in trecho_rf
    assert "Reprovado direto — nota" in trecho_rf
    assert "Art. 61, I" in trecho_rf
    assert "Língua Portuguesa - 2ª Série" in trecho_rf
    assert "Biologia - 2ª Série" in trecho_rf

    _assert_lgpd(texto, "2026004")


def test_pdf_aluno_infrequente_com_ch_e_sem_ch():
    """Com CH: 'Reprovado direto — infrequência', 'Art. 61, III' e frequência formatada.
    Sem CH: frequência 'não avaliada'."""
    df_n, df_f = _dados_finais_turma()

    # Com CH=100 → 30 faltas → 70,0% < 75% → reprovado direto por infrequência
    rf_com_ch = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=100)
    rf_elis_ch = resultado_final_do_aluno(rf_com_ch, "2026005")

    buf_ch = _gerar_pdf_aluno("2026005", resultado_final_aluno=rf_elis_ch)
    texto_ch = _extrair_texto(buf_ch)
    trecho_ch = texto_ch[texto_ch.index("Resultado Final do Ano"):]

    assert "Resolução CEPE-013/2022" in trecho_ch
    assert "Reprovado direto — infrequência" in trecho_ch
    assert "Art. 61, III" in trecho_ch
    assert "70,0%" in trecho_ch
    assert "não avaliada" not in trecho_ch
    _assert_lgpd(texto_ch, "2026005")

    # Sem CH → frequência não avaliada
    rf_sem_ch = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    rf_elis_sem_ch = resultado_final_do_aluno(rf_sem_ch, "2026005")

    buf_sem = _gerar_pdf_aluno("2026005", resultado_final_aluno=rf_elis_sem_ch)
    texto_sem = _extrair_texto(buf_sem)
    trecho_sem = texto_sem[texto_sem.index("Resultado Final do Ano"):]

    assert "não avaliada" in trecho_sem
    assert "Reprovado direto — infrequência" not in trecho_sem
    _assert_lgpd(texto_sem, "2026005")


def test_pdf_aluno_aprovado():
    """Aluno aprovado: 'Nenhuma disciplina com nota anual abaixo de 60'."""
    df_n, df_f = _dados_finais_turma()
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=100)
    rf_ana = resultado_final_do_aluno(rf, "2026001")

    buf = _gerar_pdf_aluno("2026001", resultado_final_aluno=rf_ana, tres_bimestres=True)
    texto = _extrair_texto(buf)

    assert texto.index("Desempenho por Disciplina") < texto.index("Resultado Final do Ano")
    trecho_rf = texto[texto.index("Resultado Final do Ano"):]
    assert "Resolução CEPE-013/2022" in trecho_rf
    assert "Aprovado" in trecho_rf
    assert "96,0%" in trecho_rf
    assert "Nenhuma disciplina com nota anual abaixo de 60" in trecho_rf

    _assert_lgpd(texto, "2026001")


def test_pdf_aluno_nao_encontrado_no_mapa_final():
    """Quando encontrado=False, informa que o aluno não consta no mapa final."""
    cods = list(DISCIPLINAS_FINAIS.keys())
    df_n, df_f = _montar_dfs_finais([
        ("2026002", "Beto", {cods[0]: 52.0}, {cods[0]: 5}),
        ("2026006", "Fabio Colega", {cods[0]: 30.0}, {cods[0]: 10}),
    ])
    rf = calcular_resultado_final(df_n, df_f, DISCIPLINAS_FINAIS, ch_anual=None)
    rf_ausente = resultado_final_do_aluno(rf, "2026001")
    assert rf_ausente["encontrado"] is False

    buf = _gerar_pdf_aluno("2026001", resultado_final_aluno=rf_ausente)
    texto = _extrair_texto(buf)

    assert texto.index("Desempenho por Disciplina") < texto.index("Resultado Final do Ano")
    trecho_rf = texto[texto.index("Resultado Final do Ano"):]
    assert "Resolução CEPE-013/2022" in trecho_rf
    assert "não consta no mapa final" in trecho_rf

    _assert_lgpd(texto, "2026001")


def test_pdf_aluno_sem_resultado_final_omite_secao():
    """Sem resultado_final_aluno, a seção 'Resultado Final do Ano' fica ausente."""
    buf = _gerar_pdf_aluno("2026001", resultado_final_aluno=None)
    texto = _extrair_texto(buf)

    assert "Desempenho por Disciplina" in texto
    assert "Resultado Final do Ano" not in texto
    assert "Resolução CEPE-013/2022" not in texto
    _assert_lgpd(texto, "2026001")
