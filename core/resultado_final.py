"""Cálculo do resultado final anual a partir do Mapa Final do SIGAA.

Módulo de regras puras (sem dependência de Streamlit nem ReportLab) baseado nas
Normas Acadêmicas da Educação Profissional Técnica de Nível Médio do CEFET-MG —
Resolução CEPE-013/2022:

- Aprovação (Art. 58): nota anual (NA) >= 60 em cada disciplina e frequência
  global >= 75% da carga horária total efetivamente ministrada na série/módulo.
- Reprovação direta por infrequência (Arts. 59 e 61, III): frequência global
  < 75%, sem direito à recuperação.
- Reprovação direta por nota — piso global (Art. 61, II): NA < 40 em mais de
  2 disciplinas (3 ou mais). Não existe piso individual por disciplina.
- Reprovação direta por nota — teto de recuperação (Art. 61, I): NA < 60 em
  mais de 4 disciplinas (5 ou mais).
- Recuperação (Art. 59, parágrafo único): nas disciplinas com NA < 60, até o
  máximo de 4 disciplinas (incluindo aquelas com NA < 40, desde que sejam no
  máximo 2).

Limitação conhecida (P4): o Mapa de Turma exportado pelo SIGAA (bimestral ou
final) não informa a carga horária total efetivamente ministrada. Por isso, a
avaliação de frequência e de reprovação por infrequência (Art. 61, III) só é
realizada quando ``ch_anual`` positiva é informada; sem ela, apenas os critérios
por nota são avaliados e ``frequencia`` permanece ``None``.

Decisão de implementação para notas ausentes: células vazias (``NaN``)
representam disciplinas sem nota lançada e não entram nas contagens de
``NA < 60`` nem de ``NA < 40``.
"""

import math
import numpy as np
import pandas as pd


PONTOS_APROVACAO_ANUAL = 60        # Art. 58 da Resolução CEPE-013/2022: aprovação com NA >= 60
PISO_RECUPERACAO_ANUAL = 40        # Art. 61, II da Resolução CEPE-013/2022: NA < 40 em mais de 2 disciplinas reprova direto
MAX_DISCIPLINAS_ABAIXO_PISO = 2    # Art. 61, II da Resolução CEPE-013/2022: limite de disciplinas com NA < 40 sem reprovação direta
MAX_DISCIPLINAS_RECUPERACAO = 4    # Art. 59, parágrafo único, e Art. 61, I da Resolução CEPE-013/2022: máximo de 4 disciplinas em recuperação
FREQUENCIA_MINIMA = 0.75           # Art. 58, Art. 59 e Art. 61, III da Resolução CEPE-013/2022: frequência global >= 75%

FONTE_NORMA = "Resolução CEPE-013/2022 (Normas Acadêmicas EPTNM do CEFET-MG)"

SITUACAO_REPROVADO_INFREQUENCIA = "Reprovado por infrequência"
SITUACAO_REPROVADO_NOTA_40 = "Reprovado por nota (< 40 em mais de 2 disciplinas)"
SITUACAO_REPROVADO_NOTA_60 = "Reprovado por nota (< 60 em mais de 4 disciplinas)"
SITUACAO_RECUPERACAO = "Recuperação"
SITUACAO_SEM_NOTAS = "Sem notas lançadas"
SITUACAO_APROVADO = "Aprovado"

ROTULOS_SITUACAO = {
    SITUACAO_APROVADO: (
        "Aprovado",
        "Art. 58: nota anual ≥ 60 em todas as disciplinas com nota",
    ),
    SITUACAO_RECUPERACAO: (
        "Direito à recuperação",
        "Art. 59, parágrafo único: recuperação nas disciplinas com nota anual < 60, no máximo 4",
    ),
    SITUACAO_REPROVADO_INFREQUENCIA: (
        "Reprovado direto — infrequência",
        "Art. 61, III: frequência global < 75% da carga horária informada",
    ),
    SITUACAO_REPROVADO_NOTA_40: (
        "Reprovado direto — nota",
        "Art. 61, II: nota anual < 40 em mais de 2 disciplinas",
    ),
    SITUACAO_REPROVADO_NOTA_60: (
        "Reprovado direto — nota",
        "Art. 61, I: nota anual < 60 em mais de 4 disciplinas",
    ),
    SITUACAO_SEM_NOTAS: (
        "Sem notas lançadas",
        "Nenhuma nota anual lançada no mapa final",
    ),
}

_COLUNAS_POR_ALUNO = [
    "matricula",
    "nome",
    "media_final",
    "n_aprovado",
    "n_abaixo_60",
    "n_abaixo_40",
    "n_sem_nota",
    "total_faltas",
    "frequencia",
    "situacao",
]

_COLUNAS_RECUPERACAO = [
    "matricula",
    "nome",
    "codigo",
    "disciplina",
    "nota",
    "pontos_faltantes",
]

_COLUNAS_ABAIXO_60 = _COLUNAS_RECUPERACAO + ["abaixo_40"]

_COLUNAS_ABAIXO_60_ALUNO = [
    "codigo",
    "disciplina",
    "nota",
    "pontos_faltantes",
    "abaixo_40",
]

_COLUNAS_POR_DISCIPLINA = [
    "codigo",
    "disciplina",
    "n_com_nota",
    "media",
    "n_aprovado",
    "n_abaixo_60",
    "n_abaixo_40",
    "pct_aprovado",
    "media_faltas",
]


def _normalizar_ch_anual(ch_anual):
    """Normaliza ``ch_anual`` para inteiro positivo ou ``None`` (se <= 0/None)."""
    if ch_anual is None or pd.isna(ch_anual):
        return None
    if ch_anual <= 0:
        return None
    return int(ch_anual)


def _classificar_situacao_aluno(
    n_aprovado,
    n_abaixo_60,
    n_abaixo_40,
    total_faltas,
    ch_valida,
    limite_faltas,
):
    """Classifica o aluno na ordem normativa (a)–(f) da Resolução CEPE-013/2022."""
    # (a) Art. 58, 59 e 61, III: frequência < 75% (75% exatos aprovam)
    if ch_valida is not None and total_faltas > limite_faltas:
        return SITUACAO_REPROVADO_INFREQUENCIA
    # (b) Art. 61, II: NA < 40 em mais de 2 disciplinas
    if n_abaixo_40 > MAX_DISCIPLINAS_ABAIXO_PISO:
        return SITUACAO_REPROVADO_NOTA_40
    # (c) Art. 61, I: NA < 60 em mais de 4 disciplinas
    if n_abaixo_60 > MAX_DISCIPLINAS_RECUPERACAO:
        return SITUACAO_REPROVADO_NOTA_60
    # (d) Art. 59, parágrafo único: 1 a 4 disciplinas com NA < 60
    if n_abaixo_60 >= 1:
        return SITUACAO_RECUPERACAO
    # (e) Todas as disciplinas sem nota lançada
    if n_aprovado == 0:
        return SITUACAO_SEM_NOTAS
    # (f) Art. 58: aprovado
    return SITUACAO_APROVADO


def _mapa_total_faltas(df_faltas, cols_faltas):
    """Soma as faltas por aluno (``NaN`` contado como 0), indexadas por matrícula."""
    if df_faltas is None or df_faltas.empty or not cols_faltas:
        return {}, None
    df_f = df_faltas[cols_faltas].apply(pd.to_numeric, errors="coerce")
    totais = df_f.sum(axis=1)
    if "matricula" in df_faltas.columns:
        por_matricula = {
            str(mat): int(round(total))
            for mat, total in zip(df_faltas["matricula"], totais)
        }
        return por_matricula, None
    return {}, [int(round(total)) for total in totais]


def calcular_resultado_final(df_notas, df_faltas, disciplinas_dict, ch_anual=None):
    """Calcula o resultado final anual de uma turma segundo a Resolução CEPE-013/2022.

    Aplica os critérios das Normas Acadêmicas da EPTNM do CEFET-MG (Resolução
    CEPE-013/2022, Arts. 58, 59 e 61) sobre os DataFrames de notas anuais
    (escala 0–100) e faltas acumuladas do mapa final (``Nota Anual (1+2+3+4B)``).

    Ordem de classificação por aluno (o primeiro critério que casar prevalece):
        (a) ``ch_anual`` informada e ``total_faltas > floor(0,25 * ch_anual)``
            (frequência global < 75%, Art. 61, III) → ``Reprovado por infrequência``;
        (b) ``n_abaixo_40 > 2`` (Art. 61, II) →
            ``Reprovado por nota (< 40 em mais de 2 disciplinas)``;
        (c) ``n_abaixo_60 > 4`` (Art. 61, I) →
            ``Reprovado por nota (< 60 em mais de 4 disciplinas)``;
        (d) ``n_abaixo_60 >= 1`` (Art. 59, parágrafo único) → ``Recuperação``
            (todas as disciplinas < 60 entram, inclusive as < 40);
        (e) todas as disciplinas sem nota (``NaN``) → ``Sem notas lançadas``;
        (f) caso contrário (Art. 58) → ``Aprovado``.

    Limitação (P4):
        O mapa do SIGAA não inclui a carga horária total efetivamente ministrada.
        Quando ``ch_anual`` é ``None`` ou ``<= 0``, o critério (a) não é avaliado,
        ``limite_faltas`` e ``frequencia`` ficam ``None`` e apenas os critérios
        por nota são aplicados.

    Parâmetros:
        df_notas: DataFrame com ``matricula``, ``nome`` e colunas de notas anuais.
        df_faltas: DataFrame com ``matricula``, ``nome`` e colunas de faltas
            acumuladas (``NaN`` contado como 0 em ``total_faltas``).
        disciplinas_dict: Dicionário ordenado ``{codigo: nome_disciplina}``.
        ch_anual: Carga horária total efetivamente ministrada na série/módulo
            (h/a), opcional. Valores ``<= 0`` equivalem a ``None``.

    Retorna:
        dict com as chaves ``criterios``, ``por_aluno``, ``disciplinas_abaixo_60``,
        ``recuperacao``, ``reprovacoes_diretas``, ``por_disciplina`` e ``quadro``.
    """
    ch_valida = _normalizar_ch_anual(ch_anual)
    limite_faltas = (
        int(math.floor((1.0 - FREQUENCIA_MINIMA) * ch_valida))
        if ch_valida is not None
        else None
    )

    criterios = {
        "pontos_aprovacao": PONTOS_APROVACAO_ANUAL,
        "piso_recuperacao": PISO_RECUPERACAO_ANUAL,
        "max_disciplinas_abaixo_piso": MAX_DISCIPLINAS_ABAIXO_PISO,
        "max_disciplinas_recuperacao": MAX_DISCIPLINAS_RECUPERACAO,
        "frequencia_minima": FREQUENCIA_MINIMA,
        "ch_anual": ch_valida,
        "limite_faltas": limite_faltas,
        "fonte": FONTE_NORMA,
    }

    codigos = list(disciplinas_dict.keys())
    cols_notas_presentes = [c for c in codigos if c in df_notas.columns]
    notas_numericas = (
        df_notas[cols_notas_presentes].apply(pd.to_numeric, errors="coerce")
        if cols_notas_presentes
        else pd.DataFrame(index=df_notas.index)
    )

    cols_faltas = (
        [c for c in codigos if c in df_faltas.columns]
        if df_faltas is not None and not df_faltas.empty
        else []
    )
    faltas_por_mat, faltas_posicional = _mapa_total_faltas(df_faltas, cols_faltas)

    linhas_alunos = []
    linhas_abaixo_60 = []

    for pos, idx in enumerate(df_notas.index):
        matricula = df_notas.at[idx, "matricula"]
        nome = df_notas.at[idx, "nome"]

        n_aprovado = 0
        n_abaixo_60 = 0
        n_abaixo_40 = 0
        n_sem_nota = 0
        notas_validas = []
        pendencias = []

        for cod in codigos:
            if cod in notas_numericas.columns:
                nota = notas_numericas.at[idx, cod]
            else:
                nota = np.nan

            if pd.isna(nota):
                n_sem_nota += 1
            else:
                nota_f = float(nota)
                notas_validas.append(nota_f)
                if nota_f >= PONTOS_APROVACAO_ANUAL:
                    n_aprovado += 1
                else:
                    n_abaixo_60 += 1
                    if nota_f < PISO_RECUPERACAO_ANUAL:
                        n_abaixo_40 += 1
                    pendencias.append((cod, disciplinas_dict[cod], nota_f))

        media_final = float(np.mean(notas_validas)) if notas_validas else float("nan")

        if faltas_posicional is not None:
            total_faltas = (
                faltas_posicional[pos] if pos < len(faltas_posicional) else 0
            )
        else:
            total_faltas = faltas_por_mat.get(str(matricula), 0)

        frequencia = (
            1.0 - (total_faltas / ch_valida) if ch_valida is not None else None
        )

        situacao = _classificar_situacao_aluno(
            n_aprovado=n_aprovado,
            n_abaixo_60=n_abaixo_60,
            n_abaixo_40=n_abaixo_40,
            total_faltas=total_faltas,
            ch_valida=ch_valida,
            limite_faltas=limite_faltas,
        )

        linhas_alunos.append(
            {
                "matricula": matricula,
                "nome": nome,
                "media_final": media_final,
                "n_aprovado": n_aprovado,
                "n_abaixo_60": n_abaixo_60,
                "n_abaixo_40": n_abaixo_40,
                "n_sem_nota": n_sem_nota,
                "total_faltas": total_faltas,
                "frequencia": frequencia,
                "situacao": situacao,
            }
        )

        for cod, nome_disc, nota_f in pendencias:
            linhas_abaixo_60.append(
                {
                    "matricula": matricula,
                    "nome": nome,
                    "codigo": cod,
                    "disciplina": nome_disc,
                    "nota": nota_f,
                    "pontos_faltantes": round(
                        float(PONTOS_APROVACAO_ANUAL - nota_f), 6
                    ),
                    "abaixo_40": bool(nota_f < PISO_RECUPERACAO_ANUAL),
                }
            )

    if linhas_alunos:
        por_aluno = (
            pd.DataFrame(linhas_alunos, columns=_COLUNAS_POR_ALUNO)
            .sort_values(by="nome", ascending=True, kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        por_aluno = pd.DataFrame(columns=_COLUNAS_POR_ALUNO)

    if linhas_abaixo_60:
        disciplinas_abaixo_60 = (
            pd.DataFrame(linhas_abaixo_60, columns=_COLUNAS_ABAIXO_60)
            .sort_values(by=["nome", "nota"], ascending=[True, True], kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        disciplinas_abaixo_60 = pd.DataFrame(columns=_COLUNAS_ABAIXO_60)

    if not disciplinas_abaixo_60.empty:
        mats_recuperacao = set(
            por_aluno.loc[
                por_aluno["situacao"] == SITUACAO_RECUPERACAO, "matricula"
            ].map(lambda m: str(m).strip())
        )
        mascara_rec = disciplinas_abaixo_60["matricula"].map(
            lambda m: str(m).strip()
        ).isin(mats_recuperacao)
        recuperacao = (
            disciplinas_abaixo_60.loc[mascara_rec, _COLUNAS_RECUPERACAO]
            .reset_index(drop=True)
        )
    else:
        recuperacao = pd.DataFrame(columns=_COLUNAS_RECUPERACAO)

    if not por_aluno.empty:
        reprovacoes_diretas = (
            por_aluno[por_aluno["situacao"].str.startswith("Reprovado")]
            .sort_values(
                by=["situacao", "nome"], ascending=[True, True], kind="mergesort"
            )
            .reset_index(drop=True)
        )
    else:
        reprovacoes_diretas = pd.DataFrame(columns=_COLUNAS_POR_ALUNO)

    linhas_disciplinas = []
    for cod, nome_disc in disciplinas_dict.items():
        if cod in notas_numericas.columns:
            serie_n = notas_numericas[cod].dropna()
        else:
            serie_n = pd.Series(dtype=float)

        n_com_nota = int(len(serie_n))
        if n_com_nota > 0:
            media = float(serie_n.mean())
            n_aprov = int((serie_n >= PONTOS_APROVACAO_ANUAL).sum())
            n_ab_60 = int((serie_n < PONTOS_APROVACAO_ANUAL).sum())
            n_ab_40 = int((serie_n < PISO_RECUPERACAO_ANUAL).sum())
            pct_aprov = float(100.0 * n_aprov / n_com_nota)
        else:
            media = float("nan")
            n_aprov = 0
            n_ab_60 = 0
            n_ab_40 = 0
            pct_aprov = float("nan")

        if (
            df_faltas is not None
            and not df_faltas.empty
            and cod in df_faltas.columns
        ):
            serie_f = pd.to_numeric(df_faltas[cod], errors="coerce").dropna()
            media_faltas = float(serie_f.mean()) if len(serie_f) > 0 else float("nan")
        else:
            media_faltas = float("nan")

        linhas_disciplinas.append(
            {
                "codigo": cod,
                "disciplina": nome_disc,
                "n_com_nota": n_com_nota,
                "media": media,
                "n_aprovado": n_aprov,
                "n_abaixo_60": n_ab_60,
                "n_abaixo_40": n_ab_40,
                "pct_aprovado": pct_aprov,
                "media_faltas": media_faltas,
            }
        )

    por_disciplina = pd.DataFrame(linhas_disciplinas, columns=_COLUNAS_POR_DISCIPLINA)

    contagens = por_aluno["situacao"].value_counts().to_dict() if not por_aluno.empty else {}
    quadro = {
        "total_alunos": int(len(por_aluno)),
        "aprovados": int(contagens.get(SITUACAO_APROVADO, 0)),
        "recuperacao": int(contagens.get(SITUACAO_RECUPERACAO, 0)),
        "reprovados_infrequencia": int(
            contagens.get(SITUACAO_REPROVADO_INFREQUENCIA, 0)
        ),
        "reprovados_nota_40": int(contagens.get(SITUACAO_REPROVADO_NOTA_40, 0)),
        "reprovados_nota_60": int(contagens.get(SITUACAO_REPROVADO_NOTA_60, 0)),
        "sem_notas": int(contagens.get(SITUACAO_SEM_NOTAS, 0)),
    }

    return {
        "criterios": criterios,
        "por_aluno": por_aluno,
        "disciplinas_abaixo_60": disciplinas_abaixo_60,
        "recuperacao": recuperacao,
        "reprovacoes_diretas": reprovacoes_diretas,
        "por_disciplina": por_disciplina,
        "quadro": quadro,
    }


def resultado_final_do_aluno(resultado_final, matricula):
    """Recorta o resultado final anual para um único aluno pela matrícula.

    Compara matrículas por ``str(...).strip()``. Sempre devolve um dict com
    ``encontrado`` (bool) e ``criterios``; quando o aluno consta em
    ``por_aluno``, inclui situação, rótulo e fundamento normativo, contagens,
    média, faltas, frequência e o DataFrame ``disciplinas_abaixo_60`` ordenado
    por nota crescente.
    """
    criterios = resultado_final["criterios"]
    por_aluno = resultado_final.get("por_aluno")
    if matricula is None or por_aluno is None or por_aluno.empty:
        return {"encontrado": False, "criterios": criterios}

    chave = str(matricula).strip()
    mascara_aluno = por_aluno["matricula"].map(lambda m: str(m).strip()) == chave
    encontrados = por_aluno.loc[mascara_aluno]
    if encontrados.empty:
        return {"encontrado": False, "criterios": criterios}

    linha = encontrados.iloc[0]
    situacao = linha["situacao"]
    rotulo, fundamento = ROTULOS_SITUACAO.get(situacao, (situacao, ""))

    df_ab60 = resultado_final.get("disciplinas_abaixo_60")
    if df_ab60 is not None and not df_ab60.empty:
        mascara_disc = df_ab60["matricula"].map(lambda m: str(m).strip()) == chave
        disc_aluno = (
            df_ab60.loc[mascara_disc, _COLUNAS_ABAIXO_60_ALUNO]
            .sort_values(by="nota", ascending=True, kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        disc_aluno = pd.DataFrame(columns=_COLUNAS_ABAIXO_60_ALUNO)

    media_val = linha["media_final"]
    media_final = float(media_val) if pd.notna(media_val) else float("nan")
    freq_val = linha["frequencia"]
    frequencia = None if (freq_val is None or pd.isna(freq_val)) else float(freq_val)

    return {
        "encontrado": True,
        "criterios": criterios,
        "situacao": situacao,
        "rotulo": rotulo,
        "fundamento": fundamento,
        "media_final": media_final,
        "n_aprovado": int(linha["n_aprovado"]),
        "n_abaixo_60": int(linha["n_abaixo_60"]),
        "n_abaixo_40": int(linha["n_abaixo_40"]),
        "n_sem_nota": int(linha["n_sem_nota"]),
        "total_faltas": int(linha["total_faltas"]),
        "frequencia": frequencia,
        "disciplinas_abaixo_60": disc_aluno,
    }


def texto_aviso_resultado_final(ch_anual=None):
    """Monta o texto da caixa de aviso normativa do Resultado Final do Ano.

    Retorna texto pronto para ``Paragraph`` (com ``&lt;`` e ``<b>``), usado
    tanto no relatório PDF da turma quanto no relatório individual do aluno.
    """
    ch_valida = _normalizar_ch_anual(ch_anual)
    if ch_valida is not None:
        freq_aviso = f"avaliada com carga horária informada de {ch_valida} h/a"
    else:
        freq_aviso = "<b>não avaliada: carga horária não informada</b>"
    return (
        "Quadro de acompanhamento calculado a partir do mapa final do SIGAA. "
        "Não substitui o resultado oficial (SIGAA/conselho de classe). "
        "Critérios das Normas Acadêmicas da EPTNM do CEFET-MG (Resolução CEPE-013/2022): "
        "aprovação com nota anual ≥ 60 em cada disciplina e frequência ≥ 75% da carga "
        "horária total efetivamente ministrada (Art. 58); reprovação direta, sem direito "
        "à recuperação, com nota anual &lt; 40 em mais de 2 disciplinas (Art. 61, II), "
        "&lt; 60 em mais de 4 disciplinas (Art. 61, I) ou frequência &lt; 75% (Art. 61, III); "
        "recuperação nas disciplinas com nota &lt; 60, no máximo 4 (Art. 59, parágrafo único). "
        f"Frequência {freq_aviso}. "
        "Disciplinas sem nota lançada não entram nas contagens."
    )
