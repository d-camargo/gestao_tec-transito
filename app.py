"""Gestão Acadêmica EPTNM — CEFET-MG.

App web (Streamlit) para coordenadores dos cursos técnicos de nível médio (EPTNM).
O coordenador informa seu e-mail institucional, faz o upload do(s) Mapa(s) de
Turma (.xls) — de 1 a 4 mapas bimestrais (um por bimestre) e, opcionalmente,
o mapa final do ano (`Nota Anual (1+2+3+4B)`) — e recebe o relatório de
acompanhamento acadêmico (PDF) por e-mail.

Caso especial: o Curso integrado **Trânsito + Estradas (1ª série)** exige os
mapas de Trânsito e de Estradas (de 1 a 4 bimestrais por lado, pareados por
bimestre, mais o mapa final opcional de ambos os lados) e produz **2 PDFs**,
um para cada curso.
"""
import os
import re
import subprocess

import streamlit as st

# Versão "humana" do app. Incremente ao publicar mudanças relevantes; o commit
# do Git (mostrado ao lado) é o identificador exato do que está no ar.
APP_VERSION = "2.4.0"

from core import relatorios
from core.email_sender import DOMINIO_INSTITUCIONAL, email_valido, enviar_relatorio
from core.manipulacao import (
    ArquivoInvalidoError,
    processar_mapa_final,
    processar_multiplos_bimestres,
    processar_multiplos_bimestres_transito_estradas,
    processar_transito_estradas,
    separar_mapa_final,
    validar_mapa_final,
)
from core.relatorio_aluno import (
    comparar_aluno_turma,
    consolidar_bimestres,
    criar_relatorio_aluno_pdf,
    evolucao_aluno_turma,
    listar_alunos,
)
from core.resultado_final import calcular_resultado_final, resultado_final_do_aluno
from core.usage_tracker import registrar_uso

st.set_page_config(
    page_title="Gestão Acadêmica EPTNM — CEFET-MG",
    page_icon="🎓",
    layout="centered",
)

LOGO_PATH = os.path.join(os.path.dirname(__file__), "assets", "logo_cefet.png")
MAX_ALUNOS_INDIVIDUAIS = 20


def _secret(nome, default=""):
    """Lê um segredo de st.secrets e, em fallback, da variável de ambiente."""
    try:
        if nome in st.secrets:
            return st.secrets[nome]
    except Exception:
        pass
    return os.environ.get(nome, default)


def _slug(texto, default='curso'):
    return re.sub(r'\W+', '_', (texto or '').strip().lower()).strip('_') or default


@st.cache_data(show_spinner=False)
def _build_info():
    """Identifica o build em execução (commit + data) para conferir o deploy.

    Lê do Git no diretório do app — funciona no Streamlit Cloud, que publica a
    partir de um clone do repositório. Retorna ('', '') se o Git não estiver
    disponível (ex.: execução fora de um repositório)."""
    base = os.path.dirname(os.path.abspath(__file__))

    def _git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=base,
                stderr=subprocess.DEVNULL, text=True, timeout=3,
            ).strip()
        except Exception:
            return ""

    commit = _git("rev-parse", "--short", "HEAD")
    data_commit = _git("show", "-s", "--format=%cd", "--date=short", "HEAD")
    return commit, data_commit


def _versao_label():
    """Monta o rótulo de versão exibido na página."""
    commit, data_commit = _build_info()
    partes = [f"Versão {APP_VERSION}"]
    if commit:
        partes.append(f"commit `{commit}`")
    if data_commit:
        partes.append(data_commit)
    return " · ".join(partes)


# --------------------------------
# Cabeçalho
# --------------------------------
st.title("🎓 Gestão Acadêmica EPTNM — CEFET-MG")
st.caption("Educação Profissional Técnica de Nível Médio · Centro Federal de "
           "Educação Tecnológica de Minas Gerais")
st.caption(f"🏷️ {_versao_label()}")
st.markdown(
    "Informe seu e-mail institucional e envie o(s) **Mapa(s) de Turma** (`.xls`). "
    "O relatório de acompanhamento acadêmico será gerado e **enviado para o seu "
    f"e-mail `@{DOMINIO_INSTITUCIONAL}`**."
)

# --------------------------------
# Barra lateral — configurações do curso
# --------------------------------
with st.sidebar:
    st.header("⚙️ Configurações")
    usar_ia = st.toggle(
        "Incluir análise por IA (OpenAI)",
        value=False,
        help="Adiciona um comentário analítico ao relatório. Requer a chave "
             "OPENAI_API_KEY configurada.",
    )
    if usar_ia:
        st.caption("🔒 Os **nomes e as notas individuais dos alunos não são "
                   "enviados à IA** — apenas estatísticas agregadas por disciplina.")

    st.divider()
    st.subheader("🔒 Privacidade e LGPD")
    st.warning(
        "Os **nomes dos alunos não são entregues à IA**. Quando a análise por IA "
        "está ativa, apenas **estatísticas agregadas por disciplina** (médias, "
        "medianas, desvios, mín./máx.) são enviadas à OpenAI — **sem nomes e sem "
        "notas individuais**."
    )
    with st.expander("Saiba mais sobre o tratamento dos dados"):
        st.markdown(
            "- **Nomes e notas** são *dados pessoais* protegidos pela **LGPD**. "
            "Notas escolares **não** são *dados sensíveis* no sentido legal "
            "(art. 5º, II), mas seguem protegidas como dados pessoais.\n"
            "- Esses dados ficam apenas no **processamento interno** e no **PDF** "
            "enviado à sua caixa institucional `@cefetmg.br`.\n"
            "- O mapa de turma e o PDF são processados **em memória** e **não são "
            "armazenados** no servidor.\n"
            "- Pela política da **API da OpenAI**, os dados enviados **não são "
            "usados para treinar** os modelos — ainda assim, por isso, **nenhum "
            "nome ou nota individual** é compartilhado."
        )

    st.divider()
    st.caption(f"🏷️ {_versao_label()}")

# --------------------------------
# Formulário
# --------------------------------
email = st.text_input(
    f"📧 Seu e-mail institucional (@{DOMINIO_INSTITUCIONAL})",
    placeholder=f"seu.nome@{DOMINIO_INSTITUCIONAL}",
)

_MODO_INTEGRADO = "Curso integrado Trânsito + Estradas (1ª série)"
modo_curso = st.radio(
    "Modo",
    ["Curso único (qualquer curso do EPTNM)", _MODO_INTEGRADO],
    index=0,
    help="Escolha o integrado se você é coordenador(a) da 1ª série de "
         "Trânsito ou Estradas. Esse modo requer os dois mapas e gera dois "
         "relatórios (um para cada curso) no mesmo e-mail.",
)
eh_transito_estradas = modo_curso == _MODO_INTEGRADO

_MSG_FINAL_SEM_BIMESTRAL = (
    "O **mapa final do ano** (Nota Anual) não gera relatório sozinho. "
    "Envie-o no mesmo campo junto com ao menos um mapa bimestral "
    "(1º, 2º, 3º ou 4º bimestre)."
)


def _separar_e_validar_campo(arquivos, rotulo_curso=""):
    """Separa mapas bimestrais e mapa final de um campo de upload e aplica limites + D2."""
    bimestrais, finais = separar_mapa_final(arquivos)
    sufixo = f" de {rotulo_curso}" if rotulo_curso else ""
    if len(finais) > 1:
        raise ArquivoInvalidoError(
            f"Envie no máximo 1 mapa final do ano (Nota Anual){sufixo}."
        )
    if len(bimestrais) > 4:
        raise ArquivoInvalidoError(
            f"Envie no máximo 4 mapas bimestrais{sufixo} (um por bimestre)."
        )
    if finais and not bimestrais:
        raise ArquivoInvalidoError(_MSG_FINAL_SEM_BIMESTRAL)
    return bimestrais, finais


def _processar_arquivos_unico(arquivos):
    """Separa, valida e processa os mapas do modo curso único."""
    bimestrais, finais = _separar_e_validar_campo(arquivos)
    conjuntos = processar_multiplos_bimestres(bimestrais)
    conjuntos_validos = [c for c in conjuntos if not c[0].empty]

    conjunto_final = None
    if finais:
        arq_final = finais[0]
        if hasattr(arq_final, "seek"):
            arq_final.seek(0)
        conjunto_final = processar_mapa_final(arq_final)
        validar_mapa_final(conjunto_final, conjuntos)
        if conjunto_final[0].empty:
            conjunto_final = None

    return conjuntos_validos, conjunto_final


def _processar_arquivos_integrado(arquivos_tt, arquivos_est):
    """Separa, valida e processa os mapas do modo integrado Trânsito + Estradas."""
    bimestrais_tt, finais_tt = _separar_e_validar_campo(arquivos_tt, "Trânsito")
    bimestrais_est, finais_est = _separar_e_validar_campo(arquivos_est, "Estradas")

    if bool(finais_tt) != bool(finais_est):
        if finais_tt:
            raise ArquivoInvalidoError(
                "O mapa final do ano (Nota Anual) de Trânsito não possui o par "
                "correspondente em Estradas. Envie o mapa final de ambos os cursos."
            )
        raise ArquivoInvalidoError(
            "O mapa final do ano (Nota Anual) de Estradas não possui o par "
            "correspondente em Trânsito. Envie o mapa final de ambos os cursos."
        )

    conjuntos_tt, conjuntos_est = processar_multiplos_bimestres_transito_estradas(
        bimestrais_tt, bimestrais_est
    )
    conjuntos_tt_validos = [c for c in conjuntos_tt if not c[0].empty]
    conjuntos_est_validos = [c for c in conjuntos_est if not c[0].empty]

    conj_final_tt = None
    conj_final_est = None
    if finais_tt and finais_est:
        arq_tt_final = finais_tt[0]
        arq_est_final = finais_est[0]
        if hasattr(arq_tt_final, "seek"):
            arq_tt_final.seek(0)
        if hasattr(arq_est_final, "seek"):
            arq_est_final.seek(0)
        conj_final_tt, conj_final_est = processar_transito_estradas(
            arq_tt_final, arq_est_final, aceitar_mapa_final=True
        )
        validar_mapa_final(conj_final_tt, conjuntos_tt)
        validar_mapa_final(conj_final_est, conjuntos_est)
        if conj_final_tt[0].empty:
            conj_final_tt = None
        if conj_final_est[0].empty:
            conj_final_est = None

    return conjuntos_tt_validos, conjuntos_est_validos, conj_final_tt, conj_final_est


with st.sidebar:
    st.divider()
    if eh_transito_estradas:
        st.info("Modo **Trânsito + Estradas**: envie de 1 a 4 mapas bimestrais de "
                "Trânsito **e** de 1 a 4 de Estradas (pareados por bimestre; o de "
                "Estradas traz as notas do ensino médio). Opcionalmente, envie "
                "também o mapa final do ano (`Nota Anual (1+2+3+4B)`) de ambos os "
                "cursos para incluir o capítulo de Resultado Final. Você receberá "
                "dois relatórios.")
    else:
        st.info("Envie de **1 a 4 mapas bimestrais** (um por bimestre) e, "
                "opcionalmente, **1 mapa final do ano** (`Nota Anual (1+2+3+4B)`) "
                "no mesmo campo para incluir o capítulo de Resultado Final. "
                "Funciona para qualquer curso técnico do EPTNM.")

if eh_transito_estradas:
    c1, c2 = st.columns(2)
    with c1:
        arquivo_transito = st.file_uploader(
            "📄 Mapa(s) — Trânsito (.xls) — 1 a 4 bimestrais (+ final opcional)",
            type=["xls"], key="up_transito", accept_multiple_files=True)
    with c2:
        arquivo_estradas = st.file_uploader(
            "📄 Mapa(s) — Estradas (.xls) — 1 a 4 bimestrais (+ final opcional)",
            type=["xls"], key="up_estradas", accept_multiple_files=True)
    arquivos_ok = bool(arquivo_transito and arquivo_estradas)
else:
    arquivo_unico = st.file_uploader(
        "📄 Mapa(s) de Turma (.xls) — 1 a 4 bimestrais (+ final opcional)",
        type=["xls"], key="up_unico", accept_multiple_files=True)
    arquivos_ok = bool(arquivo_unico)

st.caption("ℹ️ O nome do curso e a etapa são lidos automaticamente do cabeçalho "
           "de cada arquivo. **Envie de 1 a 4 mapas bimestrais** (com 2 ou mais, "
           "o relatório inclui a Análise Multibimestral) e, opcionalmente, **+ 1 "
           "mapa final do ano (`Nota Anual (1+2+3+4B)`)** no mesmo campo para "
           "incluir o capítulo de Resultado Final.")

with st.expander("⏱️ Carga horária anual — opcional (usada com o Mapa Final)"):
    st.caption(
        "O Mapa Final do SIGAA não informa a carga horária efetivamente ministrada. "
        "Informe a CH anual total (em horas-aula) para avaliar também a reprovação "
        "por infrequência (< 75%, Art. 61, III da Resolução CEPE-013/2022). "
        "Deixe em branco para avaliar apenas os critérios por nota."
    )
    if eh_transito_estradas:
        c_ch1, c_ch2 = st.columns(2)
        with c_ch1:
            ch_anual_transito = st.number_input(
                "CH anual — Trânsito (h/a)",
                min_value=1,
                max_value=5000,
                value=None,
                step=1,
                placeholder="Opcional (ex.: 1200)",
                key="ch_anual_transito",
            )
        with c_ch2:
            ch_anual_estradas = st.number_input(
                "CH anual — Estradas (h/a)",
                min_value=1,
                max_value=5000,
                value=None,
                step=1,
                placeholder="Opcional (ex.: 1200)",
                key="ch_anual_estradas",
            )
        ch_anual_unico = None
    else:
        ch_anual_unico = st.number_input(
            "CH anual da turma (h/a)",
            min_value=1,
            max_value=5000,
            value=None,
            step=1,
            placeholder="Opcional (ex.: 1200)",
            key="ch_anual_unico",
        )
        ch_anual_transito = None
        ch_anual_estradas = None

gerar_aluno = st.checkbox("📄 Gerar também relatório(s) individual(is) (aluno × turma)")
matriculas_alunos = []
nomes_alunos = {}
if gerar_aluno and arquivos_ok:
    if eh_transito_estradas:
        todos_arquivos = (arquivo_transito or []) + (arquivo_estradas or [])
    else:
        todos_arquivos = arquivo_unico or []
    alunos = []
    try:
        for f in todos_arquivos:
            f.seek(0)
        if eh_transito_estradas:
            c_tt_validos, c_est_validos, _, _ = _processar_arquivos_integrado(
                arquivo_transito, arquivo_estradas
            )
            grupos_listagem = []
            if c_tt_validos:
                grupos_listagem.append(c_tt_validos)
            if c_est_validos:
                grupos_listagem.append(c_est_validos)
        else:
            c_validos, _ = _processar_arquivos_unico(arquivo_unico)
            grupos_listagem = [c_validos] if c_validos else []

        alunos = listar_alunos(grupos_listagem)
    except ArquivoInvalidoError as e:
        st.warning(str(e))
    except Exception as e:
        st.warning(f"Não foi possível listar os alunos: {e}")
    finally:
        for f in todos_arquivos:
            f.seek(0)

    if alunos:
        nomes_alunos = {mat: nome for mat, nome in alunos}
        matriculas_alunos = st.multiselect(
            "Alunos",
            options=[mat for mat, _ in alunos],
            max_selections=MAX_ALUNOS_INDIVIDUAIS,
            placeholder="Escolha um ou mais alunos",
            format_func=lambda m: f"{nomes_alunos[m]} ({m})" if nomes_alunos.get(m) else str(m),
        )
        if not matriculas_alunos:
            st.caption("Nenhum aluno escolhido — só o(s) relatório(s) da turma será(ão) enviado(s).")

enviar = st.button("📨 Gerar e enviar relatório por e-mail", type="primary")


# --------------------------------
# Processamento
# --------------------------------
def _fmt_bimestres(bimestres):
    """Formata a lista de bimestres enviados para nome de arquivo/uso (ex.: '1-3')."""
    validos = sorted({b for b in bimestres if b is not None})
    if not validos:
        return "X"
    if len(validos) == 1:
        return str(validos[0])
    if validos == list(range(validos[0], validos[-1] + 1)):
        return f"{validos[0]}-{validos[-1]}"
    return ",".join(str(b) for b in validos)


def _gerar_pdf_para_conjunto(
    conjunto,
    usar_ia,
    api_key,
    estatisticas_multibimestre=None,
    bimestres_grupo=None,
    resultado_final=None,
):
    """Gera (nome_arquivo, pdf_buffer, nome_curso, estat) para um conjunto (df, df, disc, meta)."""
    df_notas, df_faltas, disciplinas_dict, metadados = conjunto
    nome_curso = metadados.get('curso_amigavel') or metadados.get('curso') or 'Curso'

    estat = relatorios.calcular_estatisticas(
        df_notas, disciplinas_dict, df_faltas=df_faltas, metadados=metadados)
    if usar_ia:
        estat['comentario_ia'] = relatorios.gerar_comentario_ia(
            estat, nome_curso, api_key)
    figuras = relatorios.gerar_todos_graficos(
        df_notas, nome_curso, disciplinas_dict, estat, df_faltas=df_faltas)
    logo = LOGO_PATH if os.path.exists(LOGO_PATH) else None
    pdf_buffer = relatorios.criar_relatorio_pdf(
        nome_curso,
        estat,
        figuras,
        logo_path=logo,
        estatisticas_multibimestre=estatisticas_multibimestre,
        resultado_final=resultado_final,
    )

    bim = _fmt_bimestres(bimestres_grupo) if bimestres_grupo else (metadados.get('bimestre_num') or 'X')
    serie = metadados.get('serie')
    serie_tag = f"_{serie}aserie" if serie else ""
    final_tag = "_final" if resultado_final is not None else ""
    nome_arquivo = f"relatorio_{_slug(nome_curso)}{serie_tag}_bim{bim}{final_tag}.pdf"
    return nome_arquivo, pdf_buffer, nome_curso, estat


def _gerar_pdf_aluno(grupo, conjunto_recente, estat, matricula, resultado_final=None):
    """Gera (nome_arquivo, pdf_buffer) do relatório individual se a matrícula estiver no conjunto recente."""
    df_notas, df_faltas, disciplinas_dict, metadados = conjunto_recente
    if df_notas is None or df_notas.empty or 'matricula' not in df_notas.columns:
        return None
    str_mat = str(matricula).strip()
    mats = df_notas['matricula'].astype(str).str.strip().values
    if str_mat not in mats:
        return None

    nome_curso = metadados.get('curso_amigavel') or metadados.get('curso') or 'Curso'
    try:
        if len(grupo) >= 2:
            df_n, df_f, disc, estat_rel = consolidar_bimestres(grupo)
        else:
            df_n, df_f, disc, estat_rel = df_notas, df_faltas, disciplinas_dict, estat
        comp = comparar_aluno_turma(df_n, df_f, disc, estat_rel, str_mat)
    except ValueError:
        return None

    evolucao = evolucao_aluno_turma(grupo, str_mat)
    rf_aluno = (
        resultado_final_do_aluno(resultado_final, str_mat)
        if resultado_final is not None
        else None
    )
    logo = LOGO_PATH if os.path.exists(LOGO_PATH) else None
    pdf_buffer = criar_relatorio_aluno_pdf(
        nome_curso,
        comp,
        estat_rel,
        evolucao=evolucao,
        logo_path=logo,
        resultado_final_aluno=rf_aluno,
    )

    nome_aluno = (comp.get('aluno') or {}).get('nome') or ''
    slug_nome = _slug(nome_aluno, default='')
    nome_tag = f"_{slug_nome}" if slug_nome else ""
    bimestres_grupo = [c[3].get('bimestre_num') for c in grupo]
    bim = _fmt_bimestres(bimestres_grupo) if bimestres_grupo else (metadados.get('bimestre_num') or 'X')
    serie = metadados.get('serie')
    serie_tag = f"_{serie}aserie" if serie else ""
    final_tag = "_final" if resultado_final is not None else ""
    nome_arquivo = (
        f"relatorio_aluno_{str_mat}{nome_tag}_{_slug(nome_curso)}{serie_tag}_bim{bim}{final_tag}.pdf"
    )
    return nome_arquivo, pdf_buffer


def processar_e_enviar():
    if not email_valido(email):
        st.error(f"Informe um e-mail válido terminado em `@{DOMINIO_INSTITUCIONAL}`. "
                 "Só professores do CEFET-MG podem usar este serviço.")
        return
    if not arquivos_ok:
        st.error("Envie o(s) arquivo(s) `.xls` necessário(s).")
        return

    remetente = _secret("GMAIL_USER")
    senha_app = _secret("GMAIL_APP_PASSWORD")
    if not remetente or not senha_app:
        st.error("O envio de e-mail ainda não foi configurado pelo administrador "
                 "(GMAIL_USER / GMAIL_APP_PASSWORD).")
        return

    api_key = _secret("OPENAI_API_KEY") if usar_ia else ""

    # 1. Processa dados
    try:
        with st.spinner("Processando o(s) mapa(s) de turma..."):
            if eh_transito_estradas:
                (
                    conjuntos_tt_validos,
                    conjuntos_est_validos,
                    conj_final_tt,
                    conj_final_est,
                ) = _processar_arquivos_integrado(arquivo_transito, arquivo_estradas)

                grupos_processar = []
                if conjuntos_tt_validos:
                    grupos_processar.append(
                        (conjuntos_tt_validos, conj_final_tt, ch_anual_transito)
                    )
                if conjuntos_est_validos:
                    grupos_processar.append(
                        (conjuntos_est_validos, conj_final_est, ch_anual_estradas)
                    )
            else:
                conjuntos_validos, conjunto_final = _processar_arquivos_unico(arquivo_unico)

                grupos_processar = []
                if conjuntos_validos:
                    grupos_processar.append(
                        (conjuntos_validos, conjunto_final, ch_anual_unico)
                    )
    except ArquivoInvalidoError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Erro ao processar os arquivos: {e}")
        return

    if not grupos_processar:
        st.error("Nenhum aluno válido foi encontrado no arquivo. Verifique o mapa de turma.")
        return

    # 2. Gera PDFs
    try:
        with st.spinner("Gerando o(s) relatório(s)..."):
            anexos = []
            cursos = []
            bimestres_enviados = []
            qtd_relatorios_alunos = 0
            matriculas_geradas = set()
            incluiu_resultado_final = False
            for grupo, conjunto_final, ch_anual in grupos_processar:
                # O relatório principal é gerado para o bimestre mais recente (o último do grupo ordenado)
                conjunto_recente = grupo[-1]
                bimestres_grupo = [c[3].get('bimestre_num') for c in grupo]
                bimestres_enviados.extend(bimestres_grupo)

                # Estatísticas multibimestres (calculadas usando todos os bimestres do grupo)
                estatisticas_multibimestre = relatorios.calcular_estatisticas_multibimestre(grupo)

                resultado_final = None
                if conjunto_final is not None:
                    df_n_final, df_f_final, disc_final, _meta_final = conjunto_final
                    resultado_final = calcular_resultado_final(
                        df_n_final, df_f_final, disc_final, ch_anual=ch_anual
                    )
                    incluiu_resultado_final = True

                nome_arquivo, pdf_buffer, nome_curso, estat = _gerar_pdf_para_conjunto(
                    conjunto_recente, usar_ia, api_key,
                    estatisticas_multibimestre=estatisticas_multibimestre,
                    bimestres_grupo=bimestres_grupo,
                    resultado_final=resultado_final,
                )
                anexos.append((nome_arquivo, pdf_buffer))
                cursos.append(nome_curso)

                for mat in matriculas_alunos:
                    res_aluno = _gerar_pdf_aluno(
                        grupo,
                        conjunto_recente,
                        estat,
                        mat,
                        resultado_final=resultado_final,
                    )
                    if res_aluno:
                        anexos.append(res_aluno)
                        qtd_relatorios_alunos += 1
                        matriculas_geradas.add(str(mat).strip())
    except Exception as e:
        st.error(f"Erro ao gerar o(s) relatório(s): {e}")
        return

    nao_gerados = [m for m in matriculas_alunos if str(m).strip() not in matriculas_geradas]

    # 3. Envia por e-mail
    try:
        with st.spinner(f"Enviando para {email}..."):
            enviar_relatorio(
                destinatario=email.strip(),
                remetente=remetente,
                senha_app=senha_app,
                anexos=anexos,
                cursos=cursos,
            )
    except Exception as e:
        st.error(f"Não foi possível enviar o e-mail: {e}")
        return

    bim = _fmt_bimestres(bimestres_enviados) if bimestres_enviados else None
    if bim and incluiu_resultado_final:
        bim = f"{bim}+final"
    registrar_uso(cursos, bim, email.strip(), st.secrets)

    cursos_fmt = " e ".join(f"**{c}**" for c in cursos)
    msg_sucesso = f"✅ Relatório(s) — {cursos_fmt} — enviado(s) para **{email.strip()}**."
    if qtd_relatorios_alunos == 1:
        msg_sucesso += "\n\n1 relatório individual de aluno também foi incluído."
    elif qtd_relatorios_alunos > 1:
        msg_sucesso += (
            f"\n\n{qtd_relatorios_alunos} relatórios individuais de alunos também foram incluídos."
        )
    st.success(msg_sucesso)
    if nao_gerados:
        rotulos = [
            f"{nomes_alunos[m]} ({m})" if nomes_alunos.get(m) else str(m)
            for m in nao_gerados
        ]
        st.warning(
            f"Não foi possível gerar o relatório individual para {len(nao_gerados)} "
            f"aluno(s) selecionado(s): {', '.join(rotulos)}."
        )
    st.info("Verifique sua caixa de entrada (e a pasta de spam). "
            "Nenhum arquivo fica armazenado nesta página.")


if enviar:
    processar_e_enviar()
