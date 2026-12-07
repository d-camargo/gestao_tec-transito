"""Testes unitários para o cálculo do resultado final anual (Resolução CEPE-013/2022)."""

import math
import numpy as np
import pandas as pd
import pytest

import core.resultado_final as rf
from core.manipulacao import processar_mapa_final
from core.resultado_final import (
    FREQUENCIA_MINIMA,
    MAX_DISCIPLINAS_ABAIXO_PISO,
    MAX_DISCIPLINAS_RECUPERACAO,
    PISO_RECUPERACAO_ANUAL,
    PONTOS_APROVACAO_ANUAL,
    ROTULOS_SITUACAO,
    calcular_resultado_final,
    resultado_final_do_aluno,
    texto_aviso_resultado_final,
)
from tests.conftest import mapa_final_sintetico


DISCIPLINAS_6 = {
    "1ZED.001": "Zootecnia Aplicada",
    "1MAT.006": "Matemática",
    "1POR.001": "Língua Portuguesa",
    "1FIS.001": "Física",
    "1QUI.001": "Química",
    "1BIO.001": "Biologia",
}


def _montar_dfs(disciplinas, registros):
    """Monta ``(df_notas, df_faltas)`` sintéticos a partir de uma lista de registros.

    Cada item de ``registros`` é ``(matricula, nome, notas_dict, faltas_dict)``.
    Disciplinas omitidas em ``notas_dict`` recebem ``np.nan``; em ``faltas_dict``, ``0``.
    """
    codigos = list(disciplinas.keys())
    linhas_n = []
    linhas_f = []
    for matricula, nome, notas, faltas in registros:
        ln = {"matricula": matricula, "nome": nome}
        lf = {"matricula": matricula, "nome": nome}
        for cod in codigos:
            ln[cod] = notas.get(cod, np.nan)
            lf[cod] = faltas.get(cod, 0)
        linhas_n.append(ln)
        linhas_f.append(lf)
    return pd.DataFrame(linhas_n), pd.DataFrame(linhas_f)


def _notas_todas(disciplinas, valor):
    return {cod: valor for cod in disciplinas}


def test_constantes_normativas_e_ausencia_de_piso_individual():
    assert PONTOS_APROVACAO_ANUAL == 60
    assert PISO_RECUPERACAO_ANUAL == 40
    assert MAX_DISCIPLINAS_ABAIXO_PISO == 2
    assert MAX_DISCIPLINAS_RECUPERACAO == 4
    assert FREQUENCIA_MINIMA == 0.75
    assert not hasattr(rf, "NOTA_MINIMA_RECUPERACAO")


def test_nota_60_aprovado_e_59_9_abaixo_de_60():
    discs = {"D1": "Matemática", "D2": "Física"}
    df_n, df_f = _montar_dfs(
        discs,
        [
            ("20260000001", "Ana", {"D1": 60.0, "D2": 60.0}, {"D1": 0, "D2": 0}),
            ("20260000002", "Bruno", {"D1": 59.9, "D2": 60.0}, {"D1": 0, "D2": 0}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, discs)
    por_aluno = res["por_aluno"].set_index("nome")

    assert por_aluno.loc["Ana", "situacao"] == "Aprovado"
    assert por_aluno.loc["Ana", "n_aprovado"] == 2
    assert por_aluno.loc["Ana", "n_abaixo_60"] == 0
    assert por_aluno.loc["Ana", "n_abaixo_40"] == 0

    assert por_aluno.loc["Bruno", "situacao"] == "Recuperação"
    assert por_aluno.loc["Bruno", "n_aprovado"] == 1
    assert por_aluno.loc["Bruno", "n_abaixo_60"] == 1
    assert por_aluno.loc["Bruno", "n_abaixo_40"] == 0

    rec = res["recuperacao"]
    assert len(rec) == 1
    assert rec.iloc[0]["nome"] == "Bruno"
    assert rec.iloc[0]["codigo"] == "D1"
    assert rec.iloc[0]["nota"] == pytest.approx(59.9)
    assert rec.iloc[0]["pontos_faltantes"] == pytest.approx(0.1)


def test_nan_sem_nota_fora_de_todas_as_contagens_e_aluno_so_com_nan():
    discs = {"D1": "Matemática", "D2": "Física", "D3": "Química"}
    df_n, df_f = _montar_dfs(
        discs,
        [
            ("20260000001", "Alice", {"D1": 80.0, "D2": np.nan, "D3": np.nan}, {}),
            ("20260000002", "Carlos", {"D1": np.nan, "D2": np.nan, "D3": np.nan}, {}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, discs)
    por_aluno = res["por_aluno"].set_index("nome")

    # Alice tem 1 aprovada e 2 NaN → NaN não conta em <60 nem <40
    assert por_aluno.loc["Alice", "situacao"] == "Aprovado"
    assert por_aluno.loc["Alice", "n_aprovado"] == 1
    assert por_aluno.loc["Alice", "n_abaixo_60"] == 0
    assert por_aluno.loc["Alice", "n_abaixo_40"] == 0
    assert por_aluno.loc["Alice", "n_sem_nota"] == 2
    assert por_aluno.loc["Alice", "media_final"] == pytest.approx(80.0)

    # Carlos só tem NaN → Sem notas lançadas
    assert por_aluno.loc["Carlos", "situacao"] == "Sem notas lançadas"
    assert por_aluno.loc["Carlos", "n_aprovado"] == 0
    assert por_aluno.loc["Carlos", "n_abaixo_60"] == 0
    assert por_aluno.loc["Carlos", "n_abaixo_40"] == 0
    assert por_aluno.loc["Carlos", "n_sem_nota"] == 3
    assert math.isnan(por_aluno.loc["Carlos", "media_final"])

    assert res["recuperacao"].empty
    assert res["reprovacoes_diretas"].empty
    assert res["quadro"]["sem_notas"] == 1
    assert res["quadro"]["aprovados"] == 1


def test_duas_disciplinas_abaixo_40_recuperacao_e_tres_reprova_direto():
    cods = list(DISCIPLINAS_6.keys())
    notas_2_ab40 = _notas_todas(DISCIPLINAS_6, 70.0)
    notas_2_ab40[cods[0]] = 25.0
    notas_2_ab40[cods[1]] = 39.9

    notas_3_ab40 = _notas_todas(DISCIPLINAS_6, 70.0)
    notas_3_ab40[cods[0]] = 10.0
    notas_3_ab40[cods[1]] = 20.0
    notas_3_ab40[cods[2]] = 39.9

    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            ("20260000001", "Beatriz", notas_2_ab40, {}),
            ("20260000002", "Daniel", notas_3_ab40, {}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6)
    por_aluno = res["por_aluno"].set_index("nome")

    # 2 < 40 → Recuperação; as duas entram em recuperacao (sem piso individual)
    assert por_aluno.loc["Beatriz", "situacao"] == "Recuperação"
    assert por_aluno.loc["Beatriz", "n_abaixo_40"] == 2
    assert por_aluno.loc["Beatriz", "n_abaixo_60"] == 2

    rec = res["recuperacao"]
    assert list(rec["nome"]) == ["Beatriz", "Beatriz"]
    assert list(rec["codigo"]) == [cods[0], cods[1]]
    assert list(rec["nota"]) == pytest.approx([25.0, 39.9])
    assert list(rec["pontos_faltantes"]) == pytest.approx([35.0, 20.1])

    # 3 < 40 → Reprovado por nota (< 40 em mais de 2 disciplinas), fora de recuperacao
    assert (
        por_aluno.loc["Daniel", "situacao"]
        == "Reprovado por nota (< 40 em mais de 2 disciplinas)"
    )
    assert por_aluno.loc["Daniel", "n_abaixo_40"] == 3
    assert por_aluno.loc["Daniel", "n_abaixo_60"] == 3
    assert "Daniel" not in set(rec["nome"])
    assert list(res["reprovacoes_diretas"]["nome"]) == ["Daniel"]


def test_quatro_abaixo_60_recuperacao_e_cinco_abaixo_60_reprova_direto():
    cods = list(DISCIPLINAS_6.keys())
    notas_4_ab60 = _notas_todas(DISCIPLINAS_6, 75.0)
    for c, v in zip(cods[:4], [55.0, 42.0, 58.0, 40.0]):
        notas_4_ab60[c] = v

    notas_5_ab60 = _notas_todas(DISCIPLINAS_6, 75.0)
    for c, v in zip(cods[:5], [40.0, 45.0, 50.0, 55.0, 59.9]):
        notas_5_ab60[c] = v

    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            ("20260000001", "Eduardo", notas_4_ab60, {}),
            ("20260000002", "Fernanda", notas_5_ab60, {}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6)
    por_aluno = res["por_aluno"].set_index("nome")

    # 4 < 60 → Recuperação com 4 linhas
    assert por_aluno.loc["Eduardo", "situacao"] == "Recuperação"
    assert por_aluno.loc["Eduardo", "n_abaixo_60"] == 4
    assert por_aluno.loc["Eduardo", "n_abaixo_40"] == 0
    rec_edu = res["recuperacao"][res["recuperacao"]["nome"] == "Eduardo"]
    assert len(rec_edu) == 4
    assert list(rec_edu["nota"]) == pytest.approx([40.0, 42.0, 55.0, 58.0])
    assert list(rec_edu["pontos_faltantes"]) == pytest.approx([20.0, 18.0, 5.0, 2.0])

    # 5 < 60 (todas >= 40) → Reprovado por nota (< 60 em mais de 4 disciplinas)
    assert (
        por_aluno.loc["Fernanda", "situacao"]
        == "Reprovado por nota (< 60 em mais de 4 disciplinas)"
    )
    assert por_aluno.loc["Fernanda", "n_abaixo_60"] == 5
    assert por_aluno.loc["Fernanda", "n_abaixo_40"] == 0
    assert "Fernanda" not in set(res["recuperacao"]["nome"])


def test_precedencia_criterio_b_sobre_c():
    cods = list(DISCIPLINAS_6.keys())
    # 3 < 40 e 5 < 60 → cai em (b), que precede (c)
    notas = {
        cods[0]: 15.0,
        cods[1]: 25.0,
        cods[2]: 35.0,
        cods[3]: 45.0,
        cods[4]: 55.0,
        cods[5]: 80.0,
    }
    df_n, df_f = _montar_dfs(DISCIPLINAS_6, [("20260000001", "Gabriel", notas, {})])

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6)
    linha = res["por_aluno"].iloc[0]

    assert linha["n_abaixo_40"] == 3
    assert linha["n_abaixo_60"] == 5
    assert linha["situacao"] == "Reprovado por nota (< 40 em mais de 2 disciplinas)"
    assert res["recuperacao"].empty
    assert res["quadro"]["reprovados_nota_40"] == 1
    assert res["quadro"]["reprovados_nota_60"] == 0


def test_frequencia_limite_25_vs_26_e_precedencia_sobre_nota():
    cods = list(DISCIPLINAS_6.keys())
    notas_ok = _notas_todas(DISCIPLINAS_6, 80.0)
    # Aluno com 3 < 40 e 5 < 60, mas também 26 faltas em CH=100 → (a) precede (b)/(c)
    notas_ruins = {
        cods[0]: 10.0,
        cods[1]: 20.0,
        cods[2]: 30.0,
        cods[3]: 45.0,
        cods[4]: 50.0,
        cods[5]: 70.0,
    }
    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            # 25 faltas em CH=100 → 75% exatos → não infrequente
            ("20260000001", "Helena", notas_ok, {cods[0]: 10, cods[1]: 15}),
            # 26 faltas em CH=100 → 74% → Reprovado por infrequência (mesmo com notas boas)
            ("20260000002", "Igor", notas_ok, {cods[0]: 20, cods[1]: 6}),
            # 26 faltas + reprovado por (b) e (c) → (a) precede (b)/(c)
            ("20260000003", "Julia", notas_ruins, {cods[0]: 26}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6, ch_anual=100)
    assert res["criterios"]["ch_anual"] == 100
    assert res["criterios"]["limite_faltas"] == 25
    assert (
        res["criterios"]["fonte"]
        == "Resolução CEPE-013/2022 (Normas Acadêmicas EPTNM do CEFET-MG)"
    )

    por_aluno = res["por_aluno"].set_index("nome")
    assert por_aluno.loc["Helena", "total_faltas"] == 25
    assert por_aluno.loc["Helena", "frequencia"] == pytest.approx(0.75)
    assert por_aluno.loc["Helena", "situacao"] == "Aprovado"

    assert por_aluno.loc["Igor", "total_faltas"] == 26
    assert por_aluno.loc["Igor", "frequencia"] == pytest.approx(0.74)
    assert por_aluno.loc["Igor", "situacao"] == "Reprovado por infrequência"

    assert por_aluno.loc["Julia", "total_faltas"] == 26
    assert por_aluno.loc["Julia", "frequencia"] == pytest.approx(0.74)
    assert por_aluno.loc["Julia", "situacao"] == "Reprovado por infrequência"
    assert "Julia" not in set(res["recuperacao"]["nome"])


@pytest.mark.parametrize("ch_invalida", [None, 0, -50])
def test_ch_anual_none_ou_nao_positiva_nao_avalia_infrequencia(ch_invalida):
    discs = {"D1": "Matemática", "D2": "Física"}
    df_n, df_f = _montar_dfs(
        discs,
        [
            ("20260000001", "Lucas", {"D1": 80.0, "D2": 90.0}, {"D1": 200, "D2": 100}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, discs, ch_anual=ch_invalida)

    assert res["criterios"]["ch_anual"] is None
    assert res["criterios"]["limite_faltas"] is None
    assert res["quadro"]["reprovados_infrequencia"] == 0
    assert res["por_aluno"].iloc[0]["situacao"] == "Aprovado"
    assert res["por_aluno"].iloc[0]["total_faltas"] == 300
    assert res["por_aluno"].iloc[0]["frequencia"] is None


def test_ordenacoes_reprovados_recuperacao_por_aluno_e_por_disciplina():
    cods = list(DISCIPLINAS_6.keys())
    # Nomes fora de ordem alfabética de propósito
    notas_rec_zeca = _notas_todas(DISCIPLINAS_6, 70.0)
    notas_rec_zeca[cods[0]] = 55.0
    notas_rec_zeca[cods[1]] = 30.0
    notas_rec_zeca[cods[2]] = 45.0

    notas_rec_ana = _notas_todas(DISCIPLINAS_6, 70.0)
    notas_rec_ana[cods[0]] = 58.0
    notas_rec_ana[cods[1]] = 50.0

    notas_rep60 = {c: 50.0 for c in cods[:5]} | {cods[5]: 70.0}
    notas_rep40 = {c: 30.0 for c in cods[:3]} | {c: 70.0 for c in cods[3:]}
    notas_ok = _notas_todas(DISCIPLINAS_6, 85.0)

    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            ("20260000001", "Zeca", notas_rec_zeca, {cods[0]: 2}),
            ("20260000002", "Vitor", notas_rep60, {cods[0]: 1}),
            ("20260000003", "Bruno", notas_rep40, {cods[0]: 1}),
            ("20260000004", "Pedro", notas_ok, {cods[0]: 30}),
            ("20260000005", "Carla", notas_ok, {cods[0]: 35}),
            ("20260000006", "Ana", notas_rec_ana, {cods[0]: 2}),
            ("20260000007", "Marcos", notas_rep40, {cods[0]: 1}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6, ch_anual=100)

    # por_aluno ordenado por nome
    assert list(res["por_aluno"]["nome"]) == [
        "Ana",
        "Bruno",
        "Carla",
        "Marcos",
        "Pedro",
        "Vitor",
        "Zeca",
    ]

    # recuperacao ordenado por nome, depois nota crescente; reprovados fora
    rec = res["recuperacao"]
    assert list(rec["nome"]) == ["Ana", "Ana", "Zeca", "Zeca", "Zeca"]
    assert list(rec["nota"]) == pytest.approx([50.0, 58.0, 30.0, 45.0, 55.0])
    assert list(rec["pontos_faltantes"]) == pytest.approx([10.0, 2.0, 30.0, 15.0, 5.0])

    # reprovacoes_diretas ordenado por situacao, depois nome
    rep = res["reprovacoes_diretas"]
    assert list(zip(rep["situacao"], rep["nome"])) == [
        ("Reprovado por infrequência", "Carla"),
        ("Reprovado por infrequência", "Pedro"),
        ("Reprovado por nota (< 40 em mais de 2 disciplinas)", "Bruno"),
        ("Reprovado por nota (< 40 em mais de 2 disciplinas)", "Marcos"),
        ("Reprovado por nota (< 60 em mais de 4 disciplinas)", "Vitor"),
    ]

    # por_disciplina preserva exatamente a ordem de disciplinas_dict (1ZED primeiro!)
    assert list(res["por_disciplina"]["codigo"]) == list(DISCIPLINAS_6.keys())
    assert list(res["por_disciplina"]["disciplina"]) == list(DISCIPLINAS_6.values())


def test_por_disciplina_metricas_e_disciplina_sem_nota():
    discs = {
        "MAT": "Matemática",
        "FIS": "Física",
        "SEM": "Disciplina Sem Nota",
    }
    df_n, df_f = _montar_dfs(
        discs,
        [
            ("20260000001", "A1", {"MAT": 80.0, "FIS": 60.0, "SEM": np.nan}, {"MAT": 2, "FIS": 4, "SEM": 0}),
            ("20260000002", "A2", {"MAT": 50.0, "FIS": 30.0, "SEM": np.nan}, {"MAT": 6, "FIS": 8, "SEM": 0}),
            ("20260000003", "A3", {"MAT": 30.0, "FIS": np.nan, "SEM": np.nan}, {"MAT": 4, "FIS": 0, "SEM": 0}),
            ("20260000004", "A4", {"MAT": 80.0, "FIS": 90.0, "SEM": np.nan}, {"MAT": 8, "FIS": 0, "SEM": 0}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, discs)
    por_disc = res["por_disciplina"].set_index("codigo")

    # MAT: 80, 50, 30, 80 → n=4, media=60, aprov=2, <60=2, <40=1, pct=50.0, faltas media=5.0
    assert por_disc.loc["MAT", "n_com_nota"] == 4
    assert por_disc.loc["MAT", "media"] == pytest.approx(60.0)
    assert por_disc.loc["MAT", "n_aprovado"] == 2
    assert por_disc.loc["MAT", "n_abaixo_60"] == 2
    assert por_disc.loc["MAT", "n_abaixo_40"] == 1
    assert por_disc.loc["MAT", "pct_aprovado"] == pytest.approx(50.0)
    assert por_disc.loc["MAT", "media_faltas"] == pytest.approx(5.0)

    # FIS: 60, 30, NaN, 90 → n=3, media=60, aprov=2, <60=1, <40=1, pct=66.666..., faltas media=3.0
    assert por_disc.loc["FIS", "n_com_nota"] == 3
    assert por_disc.loc["FIS", "media"] == pytest.approx(60.0)
    assert por_disc.loc["FIS", "n_aprovado"] == 2
    assert por_disc.loc["FIS", "n_abaixo_60"] == 1
    assert por_disc.loc["FIS", "n_abaixo_40"] == 1
    assert por_disc.loc["FIS", "pct_aprovado"] == pytest.approx(200.0 / 3.0)
    assert por_disc.loc["FIS", "media_faltas"] == pytest.approx(3.0)

    # SEM: n_com_nota=0 → media e pct_aprovado são NaN
    assert por_disc.loc["SEM", "n_com_nota"] == 0
    assert math.isnan(por_disc.loc["SEM", "media"])
    assert por_disc.loc["SEM", "n_aprovado"] == 0
    assert por_disc.loc["SEM", "n_abaixo_60"] == 0
    assert por_disc.loc["SEM", "n_abaixo_40"] == 0
    assert math.isnan(por_disc.loc["SEM", "pct_aprovado"])


def test_soma_do_quadro_igual_total_alunos_com_todas_situacoes():
    cods = list(DISCIPLINAS_6.keys())
    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            # Aprovado
            ("20260000001", "A1", _notas_todas(DISCIPLINAS_6, 70.0), {cods[0]: 5}),
            # Recuperação
            ("20260000002", "A2", _notas_todas(DISCIPLINAS_6, 70.0) | {cods[0]: 50.0}, {cods[0]: 5}),
            # Reprovado por infrequência
            ("20260000003", "A3", _notas_todas(DISCIPLINAS_6, 70.0), {cods[0]: 30}),
            # Reprovado por nota (< 40 em > 2)
            ("20260000004", "A4", _notas_todas(DISCIPLINAS_6, 70.0) | {cods[0]: 10.0, cods[1]: 20.0, cods[2]: 30.0}, {cods[0]: 5}),
            # Reprovado por nota (< 60 em > 4)
            ("20260000005", "A5", {c: 50.0 for c in cods[:5]} | {cods[5]: 70.0}, {cods[0]: 5}),
            # Sem notas lançadas
            ("20260000006", "A6", {}, {cods[0]: 0}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6, ch_anual=100)
    quadro = res["quadro"]

    assert quadro == {
        "total_alunos": 6,
        "aprovados": 1,
        "recuperacao": 1,
        "reprovados_infrequencia": 1,
        "reprovados_nota_40": 1,
        "reprovados_nota_60": 1,
        "sem_notas": 1,
    }
    soma_situacoes = (
        quadro["aprovados"]
        + quadro["recuperacao"]
        + quadro["reprovados_infrequencia"]
        + quadro["reprovados_nota_40"]
        + quadro["reprovados_nota_60"]
        + quadro["sem_notas"]
    )
    assert soma_situacoes == quadro["total_alunos"]
    assert all(isinstance(v, int) for v in quadro.values())


def test_faltas_nan_contadas_como_zero_e_integracao_com_mapa_final_sintetico():
    discs = {"D1": "Matemática", "D2": "Física"}
    df_n, df_f = _montar_dfs(
        discs,
        [
            ("20260000001", "A1", {"D1": 70.0, "D2": 80.0}, {"D1": np.nan, "D2": 10}),
        ],
    )
    res_nan = calcular_resultado_final(df_n, df_f, discs, ch_anual=100)
    assert res_nan["por_aluno"].iloc[0]["total_faltas"] == 10
    assert res_nan["por_aluno"].iloc[0]["frequencia"] == pytest.approx(0.90)

    # Integração com a saída de processar_mapa_final(mapa_final_sintetico())
    df_notas, df_faltas, disciplinas_dict, _ = processar_mapa_final(
        mapa_final_sintetico()
    )
    res_sint = calcular_resultado_final(df_notas, df_faltas, disciplinas_dict)
    q = res_sint["quadro"]
    assert q["total_alunos"] == 3
    assert q["aprovados"] == 2
    assert q["recuperacao"] == 1
    assert (
        q["aprovados"]
        + q["recuperacao"]
        + q["reprovados_infrequencia"]
        + q["reprovados_nota_40"]
        + q["reprovados_nota_60"]
        + q["sem_notas"]
        == q["total_alunos"]
    )


def test_disciplinas_abaixo_60_inclui_reprovado_direto_e_deriva_recuperacao():
    cods = list(DISCIPLINAS_6.keys())
    # Beatriz (Recuperação): 1 nota < 40, 1 nota == 40.0 (não é < 40), 1 nota 55.0
    notas_rec = _notas_todas(DISCIPLINAS_6, 70.0) | {
        cods[0]: 55.0,
        cods[1]: 40.0,
        cods[2]: 35.0,
    }
    # Daniel (Reprovado direto por 3 < 40)
    notas_rep40 = _notas_todas(DISCIPLINAS_6, 70.0) | {
        cods[0]: 39.9,
        cods[1]: 10.0,
        cods[2]: 25.0,
    }
    # Ana (Aprovada): não entra em disciplinas_abaixo_60
    notas_ok = _notas_todas(DISCIPLINAS_6, 80.0)

    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            ("20260000001", "Daniel", notas_rep40, {}),
            ("20260000002", "Beatriz", notas_rec, {}),
            ("20260000003", "Ana", notas_ok, {}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6)
    ab60 = res["disciplinas_abaixo_60"]
    rec = res["recuperacao"]

    assert list(ab60.columns) == [
        "matricula",
        "nome",
        "codigo",
        "disciplina",
        "nota",
        "pontos_faltantes",
        "abaixo_40",
    ]
    # Ordenado por nome, depois nota crescente
    assert list(ab60["nome"]) == [
        "Beatriz",
        "Beatriz",
        "Beatriz",
        "Daniel",
        "Daniel",
        "Daniel",
    ]

    # Daniel (reprovado direto com 3 < 40) tem as 3 em disciplinas_abaixo_60 e nenhuma em recuperacao
    ab60_daniel = ab60[ab60["nome"] == "Daniel"]
    assert len(ab60_daniel) == 3
    assert list(ab60_daniel["nota"]) == pytest.approx([10.0, 25.0, 39.9])
    assert list(ab60_daniel["pontos_faltantes"]) == pytest.approx([50.0, 35.0, 20.1])
    assert list(ab60_daniel["abaixo_40"]) == [True, True, True]
    assert "Daniel" not in set(rec["nome"])

    # Beatriz (Recuperação): abaixo_40 True só para 35.0 (40.0 é False)
    ab60_bia = ab60[ab60["nome"] == "Beatriz"]
    assert list(ab60_bia["nota"]) == pytest.approx([35.0, 40.0, 55.0])
    assert list(ab60_bia["abaixo_40"]) == [True, False, False]

    # recuperacao igual à de antes para aluno em Recuperação (sem a coluna abaixo_40)
    assert list(rec.columns) == [
        "matricula",
        "nome",
        "codigo",
        "disciplina",
        "nota",
        "pontos_faltantes",
    ]
    assert list(rec["nome"]) == ["Beatriz", "Beatriz", "Beatriz"]
    assert list(rec["nota"]) == pytest.approx([35.0, 40.0, 55.0])
    assert list(rec["pontos_faltantes"]) == pytest.approx([25.0, 20.0, 5.0])


def test_resultado_final_do_aluno_todas_as_seis_situacoes():
    cods = list(DISCIPLINAS_6.keys())
    df_n, df_f = _montar_dfs(
        DISCIPLINAS_6,
        [
            # 1. Aprovado (com 1 disciplina sem nota para testar n_sem_nota)
            (
                "20260000001",
                "A1 Aprovado",
                {c: 80.0 for c in cods[:5]} | {cods[5]: np.nan},
                {cods[0]: 10},
            ),
            # 2. Recuperação (3 notas fora de ordem: 55, 30, 45)
            (
                "20260000002",
                "A2 Recuperacao",
                _notas_todas(DISCIPLINAS_6, 70.0)
                | {cods[0]: 55.0, cods[1]: 30.0, cods[2]: 45.0},
                {cods[0]: 5},
            ),
            # 3. Reprovado por infrequência (26 faltas em CH=100, e 1 nota < 60)
            (
                "20260000003",
                "A3 Infrequente",
                _notas_todas(DISCIPLINAS_6, 70.0) | {cods[0]: 52.0},
                {cods[0]: 26},
            ),
            # 4. Reprovado por nota (< 40 em > 2)
            (
                "20260000004",
                "A4 Nota40",
                _notas_todas(DISCIPLINAS_6, 70.0)
                | {cods[0]: 38.0, cods[1]: 15.0, cods[2]: 25.0},
                {cods[0]: 4},
            ),
            # 5. Reprovado por nota (< 60 em > 4, todas >= 40)
            (
                "20260000005",
                "A5 Nota60",
                {
                    cods[0]: 58.0,
                    cods[1]: 42.0,
                    cods[2]: 50.0,
                    cods[3]: 40.0,
                    cods[4]: 55.0,
                    cods[5]: 75.0,
                },
                {cods[0]: 2},
            ),
            # 6. Sem notas lançadas
            ("20260000006", "A6 SemNotas", {}, {cods[0]: 0}),
        ],
    )

    res = calcular_resultado_final(df_n, df_f, DISCIPLINAS_6, ch_anual=100)
    assert len(ROTULOS_SITUACAO) == 6

    # 1. Aprovado
    r1 = resultado_final_do_aluno(res, "20260000001")
    assert r1["encontrado"] is True
    assert r1["criterios"] is res["criterios"]
    assert r1["situacao"] == rf.SITUACAO_APROVADO
    assert r1["rotulo"] == "Aprovado"
    assert "Art. 58" in r1["fundamento"]
    assert r1["n_aprovado"] == 5
    assert r1["n_abaixo_60"] == 0
    assert r1["n_abaixo_40"] == 0
    assert r1["n_sem_nota"] == 1
    assert r1["total_faltas"] == 10
    assert r1["frequencia"] == pytest.approx(0.90)
    assert r1["media_final"] == pytest.approx(80.0)
    assert r1["disciplinas_abaixo_60"].empty
    assert list(r1["disciplinas_abaixo_60"].columns) == [
        "codigo",
        "disciplina",
        "nota",
        "pontos_faltantes",
        "abaixo_40",
    ]

    # 2. Recuperação
    r2 = resultado_final_do_aluno(res, "20260000002")
    assert r2["encontrado"] is True
    assert r2["situacao"] == rf.SITUACAO_RECUPERACAO
    assert r2["rotulo"] == "Direito à recuperação"
    assert "Art. 59, parágrafo único" in r2["fundamento"]
    assert r2["n_aprovado"] == 3
    assert r2["n_abaixo_60"] == 3
    assert r2["n_abaixo_40"] == 1
    assert r2["n_sem_nota"] == 0
    assert list(r2["disciplinas_abaixo_60"]["nota"]) == pytest.approx([30.0, 45.0, 55.0])
    assert list(r2["disciplinas_abaixo_60"]["pontos_faltantes"]) == pytest.approx(
        [30.0, 15.0, 5.0]
    )
    assert list(r2["disciplinas_abaixo_60"]["abaixo_40"]) == [True, False, False]

    # 3. Reprovado por infrequência
    r3 = resultado_final_do_aluno(res, "20260000003")
    assert r3["encontrado"] is True
    assert r3["situacao"] == rf.SITUACAO_REPROVADO_INFREQUENCIA
    assert r3["rotulo"] == "Reprovado direto — infrequência"
    assert "Art. 61, III" in r3["fundamento"]
    assert r3["total_faltas"] == 26
    assert r3["frequencia"] == pytest.approx(0.74)
    assert list(r3["disciplinas_abaixo_60"]["nota"]) == pytest.approx([52.0])
    assert list(r3["disciplinas_abaixo_60"]["pontos_faltantes"]) == pytest.approx([8.0])

    # 4. Reprovado por nota (< 40 em > 2)
    r4 = resultado_final_do_aluno(res, "20260000004")
    assert r4["encontrado"] is True
    assert r4["situacao"] == rf.SITUACAO_REPROVADO_NOTA_40
    assert r4["rotulo"] == "Reprovado direto — nota"
    assert "Art. 61, II" in r4["fundamento"]
    assert r4["n_abaixo_40"] == 3
    assert r4["n_abaixo_60"] == 3
    assert list(r4["disciplinas_abaixo_60"]["nota"]) == pytest.approx([15.0, 25.0, 38.0])
    assert list(r4["disciplinas_abaixo_60"]["pontos_faltantes"]) == pytest.approx(
        [45.0, 35.0, 22.0]
    )
    assert list(r4["disciplinas_abaixo_60"]["abaixo_40"]) == [True, True, True]

    # 5. Reprovado por nota (< 60 em > 4)
    r5 = resultado_final_do_aluno(res, "20260000005")
    assert r5["encontrado"] is True
    assert r5["situacao"] == rf.SITUACAO_REPROVADO_NOTA_60
    assert r5["rotulo"] == "Reprovado direto — nota"
    assert "Art. 61, I" in r5["fundamento"]
    assert r5["n_abaixo_60"] == 5
    assert r5["n_abaixo_40"] == 0
    assert list(r5["disciplinas_abaixo_60"]["nota"]) == pytest.approx(
        [40.0, 42.0, 50.0, 55.0, 58.0]
    )
    assert list(r5["disciplinas_abaixo_60"]["pontos_faltantes"]) == pytest.approx(
        [20.0, 18.0, 10.0, 5.0, 2.0]
    )
    assert list(r5["disciplinas_abaixo_60"]["abaixo_40"]) == [False] * 5

    # 6. Sem notas lançadas
    r6 = resultado_final_do_aluno(res, "20260000006")
    assert r6["encontrado"] is True
    assert r6["situacao"] == rf.SITUACAO_SEM_NOTAS
    assert r6["rotulo"] == "Sem notas lançadas"
    assert "Nenhuma nota anual" in r6["fundamento"]
    assert r6["n_aprovado"] == 0
    assert r6["n_abaixo_60"] == 0
    assert r6["n_abaixo_40"] == 0
    assert r6["n_sem_nota"] == 6
    assert math.isnan(r6["media_final"])
    assert r6["disciplinas_abaixo_60"].empty


def test_resultado_final_do_aluno_matricula_espacos_int_e_ausente():
    discs = {"D1": "Matemática", "D2": "Física"}
    df_n, df_f = _montar_dfs(
        discs,
        [("  20260000099 ", "Clara", {"D1": 50.0, "D2": 75.0}, {"D1": 2, "D2": 0})],
    )
    res = calcular_resultado_final(df_n, df_f, discs)

    # Casa com espaços extras e com inteiro
    com_espacos = resultado_final_do_aluno(res, "  20260000099\t")
    com_int = resultado_final_do_aluno(res, 20260000099)
    for r in (com_espacos, com_int):
        assert r["encontrado"] is True
        assert r["situacao"] == rf.SITUACAO_RECUPERACAO
        assert r["frequencia"] is None
        assert list(r["disciplinas_abaixo_60"]["codigo"]) == ["D1"]
        assert list(r["disciplinas_abaixo_60"]["pontos_faltantes"]) == pytest.approx([10.0])

    # Matrícula ausente → exatamente {'encontrado': False, 'criterios': ...}
    ausente = resultado_final_do_aluno(res, "99999999999")
    assert ausente == {"encontrado": False, "criterios": res["criterios"]}


def test_texto_aviso_resultado_final():
    aviso_sem_ch = texto_aviso_resultado_final(None)
    assert "Resolução CEPE-013/2022" in aviso_sem_ch
    assert "não avaliada: carga horária não informada" in aviso_sem_ch

    aviso_com_ch = texto_aviso_resultado_final(1200)
    assert "Resolução CEPE-013/2022" in aviso_com_ch
    assert "1200 h/a" in aviso_com_ch
    assert "não avaliada" not in aviso_com_ch
