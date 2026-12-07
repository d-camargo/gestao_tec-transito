"""Testes unitários para leitura, roteamento e validação do mapa final (Nota Anual)."""

import pandas as pd
import pytest

import core.manipulacao as manipulacao
from core.manipulacao import (
    ArquivoInvalidoError,
    extrair_metadados,
    processar_curso_generico,
    processar_mapa_final,
    processar_transito_estradas,
    separar_mapa_final,
    validar_mapa_final,
)
from tests.conftest import mapa_final_sintetico, mapa_sintetico


MENSAGEM_D1 = (
    "Este é o **mapa final do ano** (Nota Anual). Ele é aceito junto com "
    "os mapas bimestrais: envie-o no mesmo campo, com ao menos um mapa "
    "de bimestre."
)


class _ArquivoComSeek:
    """Wrapper file-like mínimo para verificar chamadas a ``seek(0)``."""

    def __init__(self, df):
        self.df = df
        self.seeks = []

    def seek(self, pos):
        self.seeks.append(pos)


def test_extrair_metadados_mapa_final_aceito_com_true():
    df_final = mapa_final_sintetico(turma="TRA.1A")
    meta = extrair_metadados(df_final, aceitar_mapa_final=True)

    assert meta["mapa_final"] is True
    assert meta["bimestre_num"] is None
    assert meta["etapa"] == "Nota Anual (1+2+3+4B)"
    assert meta["turma"] == "TRA.1A"
    assert meta["periodo_letivo"] == "2026/1"


def test_extrair_metadados_mapa_final_case_e_espacos():
    df_final = mapa_final_sintetico(etapa="  nota anual ( 1 + 2 + 3 + 4b ) ")
    meta = extrair_metadados(df_final, aceitar_mapa_final=True)

    assert meta["mapa_final"] is True
    assert meta["bimestre_num"] is None


def test_extrair_metadados_mapa_final_recusado_com_false():
    df_final = mapa_final_sintetico()

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        extrair_metadados(df_final)

    assert str(exc_info.value) == MENSAGEM_D1


def test_extrair_metadados_bimestral_tem_flag_mapa_final_false():
    df_b1 = mapa_sintetico(bimestre=1)

    meta_padrao = extrair_metadados(df_b1)
    meta_com_final = extrair_metadados(df_b1, aceitar_mapa_final=True)

    assert meta_padrao["mapa_final"] is False
    assert meta_padrao["bimestre_num"] == 1
    assert meta_com_final["mapa_final"] is False
    assert meta_com_final["bimestre_num"] == 1


@pytest.mark.parametrize("aceitar_mapa_final", [False, True])
def test_extrair_metadados_recusa_nota_anual_parcial(aceitar_mapa_final):
    df_parcial = mapa_final_sintetico(etapa="Nota Anual (1+2B)")

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        extrair_metadados(df_parcial, aceitar_mapa_final=aceitar_mapa_final)

    mensagem = str(exc_info.value)
    assert "um bimestre por vez" in mensagem
    assert "Nota Anual (1+2B)" in mensagem


def test_processar_curso_generico_recusa_final_por_padrao():
    df_final = mapa_final_sintetico()

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        processar_curso_generico(df_final)

    assert str(exc_info.value) == MENSAGEM_D1


def test_processar_mapa_final_coluna_vazia_nan_e_exclusoes():
    df_final = mapa_final_sintetico(
        curso="TÉCNICO EM TRÂNSITO - BH-1TRANS",
        turma="TRA.1A",
    )

    df_notas, df_faltas, disciplinas_dict, metadados = processar_mapa_final(df_final)

    assert metadados["mapa_final"] is True
    assert metadados["bimestre_num"] is None
    assert metadados["curso_amigavel"] == "Trânsito"
    assert metadados["serie"] == 1

    # Situação e Total Faltas não podem virar disciplinas
    for coluna_excluida in ("Situação", "Situacao", "Total Faltas"):
        assert coluna_excluida not in df_notas.columns
        assert coluna_excluida not in df_faltas.columns
        assert coluna_excluida not in disciplinas_dict

    assert list(disciplinas_dict.keys()) == ["1MAT.006", "1TLP1.INT", "1TT.009"]
    assert disciplinas_dict["1TLP1.INT"] == "LÍNGUA PORTUGUESA - 1ª SÉRIE"

    # Aluno Aprovado (matrícula 20260000001): notas 75, 80, 85 e faltas 4, 6, 8
    linha_n1 = df_notas.loc[df_notas["matricula"] == "20260000001"].iloc[0]
    linha_f1 = df_faltas.loc[df_faltas["matricula"] == "20260000001"].iloc[0]
    assert linha_n1["1MAT.006"] == 75.0
    assert linha_n1["1TLP1.INT"] == 80.0
    assert linha_n1["1TT.009"] == 85.0
    assert linha_f1["1MAT.006"] == 4
    assert linha_f1["1TLP1.INT"] == 6
    assert linha_f1["1TT.009"] == 8

    # Aluno Sem Nota Parcial (matrícula 20260000003): NaN preservado em 1TLP1.INT
    linha_n3 = df_notas.loc[df_notas["matricula"] == "20260000003"].iloc[0]
    linha_f3 = df_faltas.loc[df_faltas["matricula"] == "20260000003"].iloc[0]
    assert linha_n3["1MAT.006"] == 80.0
    assert pd.isna(linha_n3["1TLP1.INT"])
    assert linha_n3["1TT.009"] == 80.0
    assert linha_f3["1TLP1.INT"] == 0


def test_separar_mapa_final_com_dataframes_sinteticos():
    df_b1 = mapa_sintetico(bimestre=1, turma="TRA.1A")
    df_final = mapa_final_sintetico(turma="TRA.1A")
    df_b3 = mapa_sintetico(bimestre=3, turma="TRA.1A")

    bimestrais, finais = separar_mapa_final([df_b1, df_final, df_b3])

    assert len(bimestrais) == 2
    assert len(finais) == 1
    assert bimestrais[0] is df_b1
    assert bimestrais[1] is df_b3
    assert finais[0] is df_final


def test_separar_mapa_final_lista_vazia():
    assert separar_mapa_final([]) == ([], [])


def test_separar_mapa_final_faz_seek_antes_e_depois(monkeypatch):
    ler_anterior = manipulacao._ler_xls_bruto

    def _ler_wrapper(arq):
        if isinstance(arq, _ArquivoComSeek):
            return arq.df
        return ler_anterior(arq)

    monkeypatch.setattr(manipulacao, "_ler_xls_bruto", _ler_wrapper)

    arq_b1 = _ArquivoComSeek(mapa_sintetico(bimestre=1))
    arq_final = _ArquivoComSeek(mapa_final_sintetico())

    bimestrais, finais = separar_mapa_final([arq_b1, arq_final])

    assert bimestrais == [arq_b1]
    assert finais == [arq_final]
    assert arq_b1.seeks == [0, 0]
    assert arq_final.seeks == [0, 0]


def test_separar_mapa_final_recusa_etapa_parcial():
    df_parcial = mapa_final_sintetico(etapa="Nota Anual (1+2B)")

    with pytest.raises(ArquivoInvalidoError):
        separar_mapa_final([mapa_sintetico(bimestre=1), df_parcial])


def test_validar_mapa_final_aceita_mesma_turma():
    conj_b1 = processar_curso_generico(mapa_sintetico(bimestre=1, turma="TRA.1A"))
    conj_final = processar_mapa_final(mapa_final_sintetico(turma="TRA.1A"))

    validar_mapa_final(conj_final, [conj_b1])


def test_validar_mapa_final_recusa_turma_diferente():
    conj_b1 = processar_curso_generico(
        mapa_sintetico(curso="TÉCNICO EM EDIFICAÇÕES", bimestre=1, turma="EDI.1A")
    )
    conj_final = processar_mapa_final(
        mapa_final_sintetico(curso="TÉCNICO EM EDIFICAÇÕES", turma="EDI.2A")
    )

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        validar_mapa_final(conj_final, [conj_b1])

    mensagem = str(exc_info.value)
    assert "turmas diferentes" in mensagem
    assert "EDI.1A" in mensagem
    assert "EDI.2A" in mensagem
    assert "Envie apenas arquivos da mesma turma." in mensagem


def test_validar_mapa_final_turma_diferente_transito_estradas():
    conj_b1 = processar_curso_generico(
        mapa_sintetico(curso="TÉCNICO EM TRÂNSITO", bimestre=1, turma="TRA.1A")
    )
    conj_final = processar_mapa_final(
        mapa_final_sintetico(curso="TÉCNICO EM ESTRADAS", turma="EST.1A")
    )

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        validar_mapa_final(conj_final, [conj_b1])

    mensagem = str(exc_info.value)
    assert "turmas diferentes" in mensagem
    assert "Curso integrado Trânsito + Estradas (1ª série)" in mensagem


def test_processar_transito_estradas_com_dois_finais():
    df_tt_final = mapa_final_sintetico(
        curso="TÉCNICO EM TRÂNSITO",
        turma="TRA.1A",
        disciplinas={"1TT.009": "PLANEJAMENTO DE TRANSPORTES"},
        alunos=[
            ("20260000001", "Aluno Trânsito", {"1TT.009": 78.0}, {"1TT.009": 6}),
        ],
    )
    df_est_final = mapa_final_sintetico(
        curso="TÉCNICO EM ESTRADAS",
        turma="EST.1A",
        disciplinas={
            "1MAT.006": "MATEMÁTICA - 1ª SÉRIE",
            "1TLP1.INT": "LÍNGUA PORTUGUESA - 1ª SÉRIE",
            "1TT.43": "LABORATÓRIO DE SOLOS",
        },
        alunos=[
            (
                "20260000001",
                "Aluno Trânsito",
                {"1MAT.006": 64.0, "1TLP1.INT": 72.0, "1TT.43": 80.0},
                {"1MAT.006": 4, "1TLP1.INT": 8, "1TT.43": 2},
            ),
            (
                "20260000002",
                "Aluno Estradas",
                {"1MAT.006": 85.0, "1TLP1.INT": None, "1TT.43": 90.0},
                {"1MAT.006": 2, "1TLP1.INT": 0, "1TT.43": 4},
            ),
        ],
    )

    # Por padrão (aceitar_mapa_final=False) deve recusar com a mensagem da D1
    with pytest.raises(ArquivoInvalidoError) as exc_info:
        processar_transito_estradas(df_tt_final, df_est_final)
    assert str(exc_info.value) == MENSAGEM_D1

    # Com aceitar_mapa_final=True deve processar os dois finais
    conj_tt, conj_est = processar_transito_estradas(
        df_tt_final, df_est_final, aceitar_mapa_final=True
    )
    df_notas_tt, df_faltas_tt, disc_tt, meta_tt = conj_tt
    df_notas_est, df_faltas_est, disc_est, meta_est = conj_est

    assert meta_tt["mapa_final"] is True
    assert meta_est["mapa_final"] is True
    assert meta_tt["bimestre_num"] is None
    assert meta_est["bimestre_num"] is None
    assert meta_tt["curso_amigavel"] == "Trânsito"
    assert meta_est["curso_amigavel"] == "Estradas"

    # Trânsito herda as disciplinas de EM (incluindo 1TLP1.INT com coluna vazia)
    assert "1MAT.006" in df_notas_tt.columns
    assert "1TLP1.INT" in df_notas_tt.columns
    assert "1TT.43" not in df_notas_tt.columns
    assert df_notas_tt.loc[0, "1MAT.006"] == 64.0
    assert df_notas_tt.loc[0, "1TLP1.INT"] == 72.0
    assert df_faltas_tt.loc[0, "1TLP1.INT"] == 8
    assert disc_tt["1TLP1.INT"] == "LÍNGUA PORTUGUESA - 1ª SÉRIE"

    # Estradas remove o aluno de Trânsito e preserva NaN no aluno restante
    assert list(df_notas_est["matricula"]) == ["20260000002"]
    assert pd.isna(df_notas_est.loc[0, "1TLP1.INT"])
    assert df_faltas_est.loc[0, "1TT.43"] == 4
    assert "1TT.43" in disc_est


def test_processar_transito_estradas_recusa_final_com_bimestral():
    df_tt_final = mapa_final_sintetico(
        curso="TÉCNICO EM TRÂNSITO",
        turma="TRA.1A",
        disciplinas={"1TT.009": "PLANEJAMENTO DE TRANSPORTES"},
    )
    df_est_b1 = mapa_sintetico(
        curso="TÉCNICO EM ESTRADAS",
        bimestre=1,
        turma="EST.1A",
        disciplinas={"1MAT.006": "MATEMÁTICA - 1ª SÉRIE"},
    )

    with pytest.raises(ArquivoInvalidoError) as exc_info:
        processar_transito_estradas(df_tt_final, df_est_b1, aceitar_mapa_final=True)

    assert "cobrem bimestres diferentes" in str(exc_info.value)
