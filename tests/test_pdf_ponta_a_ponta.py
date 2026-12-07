"""Teste ponta a ponta do PDF (Passo 11): 1 bimestre (sem 5.x) e 3 bimestres
(com 5.1-5.4), conferindo que o buffer não é vazio e que as seções removidas
da reestruturação não aparecem no relatório.

A checagem de texto usa PyMuPDF (`fitz`), que **não está instalado neste
venv** — por isso vem atrás de `pytest.importorskip('fitz')` e é pulada aqui.
O que roda sempre (sem depender de lib de extração de texto) é a checagem de
tamanho do buffer nos dois cenários.
"""

import unittest

import pandas as pd
import pytest

from core.manipulacao import (
    processar_mapa_final,
    processar_multiplos_bimestres,
    separar_mapa_final,
    validar_mapa_final,
)
from core.relatorio_aluno import (
    comparar_aluno_turma,
    criar_relatorio_aluno_pdf,
)
from core.relatorios import (
    calcular_estatisticas,
    calcular_estatisticas_multibimestre,
    criar_relatorio_pdf,
    gerar_todos_graficos,
)
from core.resultado_final import calcular_resultado_final, resultado_final_do_aluno
from tests.conftest import mapa_final_sintetico, mapa_sintetico

DISCIPLINAS = {
    'MAT': 'MATEMÁTICA - 2ª SÉRIE',
    'FIS': 'FÍSICA - 2ª SÉRIE',
    'QUI': 'QUÍMICA - 2ª SÉRIE',
}

# Seções que a reestruturação de 2026-08-24/25 removeu do relatório —
# nenhuma delas pode aparecer no texto extraído do PDF.
SECOES_REMOVIDAS = [
    'Risco de Repetência',
    'Situação Geral do Aluno',
    'Menor Desempenho',
    'Análise de Frequência',
    'Evolução das Médias',
    'Top 10',
    'Reprovação matemática',
]


def _turma(bim_num, seed=0):
    """5 alunos com notas/faltas plausíveis para o bimestre `bim_num`,
    variando um pouco por `seed` para simular evolução entre bimestres."""
    max_pts = {1: 20, 2: 30, 3: 20, 4: 30}[bim_num]
    nomes = ['Ana', 'Beto', 'Caio', 'Duda', 'Elis']
    matriculas = [f'2026000000{i}' for i in range(1, 6)]
    base = [0.90, 0.75, 0.60, 0.45, 0.30]
    df_notas = pd.DataFrame({
        'matricula': matriculas,
        'nome': nomes,
        'MAT': [round(max_pts * max(0.05, min(0.98, b + 0.03 * seed)), 1) for b in base],
        'FIS': [round(max_pts * max(0.05, min(0.98, b + 0.05 * seed)), 1) for b in base],
        'QUI': [round(max_pts * max(0.05, min(0.98, b - 0.02 * seed)), 1) for b in base],
    })
    df_faltas = pd.DataFrame({
        'matricula': matriculas,
        'nome': nomes,
        'MAT': [0, 1, 2, 3, 4],
        'FIS': [1, 0, 2, 4, 5],
        'QUI': [0, 0, 1, 2, 3],
    })
    metadados = {'bimestre_num': bim_num, 'turma': 'TRA.2A', 'periodo_letivo': '2026/1'}
    return df_notas, df_faltas, DISCIPLINAS, metadados


class TestPdfUmBimestre(unittest.TestCase):
    """1 bimestre: sem `estatisticas_multibimestre` — os itens 5.x não entram."""

    def test_buffer_nao_vazio(self):
        df_notas, df_faltas, disciplinas, metadados = _turma(1)
        stats = calcular_estatisticas(
            df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados)
        figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
        buf = criar_relatorio_pdf('Trânsito', stats, figuras)
        conteudo = buf.getvalue()
        self.assertIsNotNone(conteudo)
        self.assertGreater(len(conteudo), 1000)


class TestPdfTresBimestres(unittest.TestCase):
    """3 bimestres: com `estatisticas_multibimestre` — itens 5.1 a 5.4 entram."""

    def _gerar(self):
        conjuntos = [_turma(1, seed=0), _turma(2, seed=1), _turma(3, seed=2)]
        estatisticas_multibimestre = calcular_estatisticas_multibimestre(conjuntos)
        df_notas, df_faltas, disciplinas, metadados = conjuntos[-1]  # bimestre mais recente
        stats = calcular_estatisticas(
            df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados)
        figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
        buf = criar_relatorio_pdf(
            'Trânsito', stats, figuras,
            estatisticas_multibimestre=estatisticas_multibimestre)
        return buf

    def test_buffer_nao_vazio(self):
        buf = self._gerar()
        conteudo = buf.getvalue()
        self.assertIsNotNone(conteudo)
        self.assertGreater(len(conteudo), 1000)

    def test_buffer_maior_que_o_de_um_bimestre(self):
        """Com as seções 5.1-5.4 a mais, o PDF de 3 bimestres tem que ser
        sensivelmente maior que o de 1 bimestre só."""
        df_notas, df_faltas, disciplinas, metadados = _turma(1)
        stats = calcular_estatisticas(
            df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados)
        figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
        buf_1 = criar_relatorio_pdf('Trânsito', stats, figuras)

        buf_3 = self._gerar()
        self.assertGreater(len(buf_3.getvalue()), len(buf_1.getvalue()))


class TestSecoesRemovidasNaoAparecem(unittest.TestCase):
    """Checagem de texto — só roda se `fitz` (PyMuPDF) estiver instalado."""

    def _extrair_texto(self, buf):
        fitz = pytest.importorskip('fitz')
        doc = fitz.open(stream=buf.getvalue(), filetype='pdf')
        try:
            return '\n'.join(pagina.get_text() for pagina in doc)
        finally:
            doc.close()

    def test_secoes_removidas_ausentes_em_um_bimestre(self):
        df_notas, df_faltas, disciplinas, metadados = _turma(1)
        stats = calcular_estatisticas(
            df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados)
        figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
        buf = criar_relatorio_pdf('Trânsito', stats, figuras)
        texto = self._extrair_texto(buf)
        for secao in SECOES_REMOVIDAS:
            self.assertNotIn(secao, texto)
        # Sanidade: seções que DEVEM existir num bimestre único.
        self.assertIn('Alunos com Média Abaixo do Limiar', texto)
        self.assertIn('Desempenho e Frequência por Aluno', texto)
        self.assertNotIn('Análise Multibimestral', texto)

    def test_secoes_removidas_ausentes_em_tres_bimestres(self):
        conjuntos = [_turma(1, seed=0), _turma(2, seed=1), _turma(3, seed=2)]
        estatisticas_multibimestre = calcular_estatisticas_multibimestre(conjuntos)
        df_notas, df_faltas, disciplinas, metadados = conjuntos[-1]
        stats = calcular_estatisticas(
            df_notas, disciplinas, df_faltas=df_faltas, metadados=metadados)
        figuras = gerar_todos_graficos(df_notas, 'Trânsito', disciplinas, stats, df_faltas)
        buf = criar_relatorio_pdf(
            'Trânsito', stats, figuras,
            estatisticas_multibimestre=estatisticas_multibimestre)
        texto = self._extrair_texto(buf)
        for secao in SECOES_REMOVIDAS:
            self.assertNotIn(secao, texto)
        # Sanidade: seções que DEVEM existir com 3 bimestres.
        self.assertIn('Análise Multibimestral', texto)
        self.assertIn('Probabilidade de Reprovação', texto)
        self.assertIn('Índice de Desempenho do Aluno', texto)


class TestPdfBimestralComMapaFinal(unittest.TestCase):
    """Fluxo ponta a ponta com 1 mapa bimestral + 1 mapa final (Nota Anual)."""

    def test_pipeline_bimestral_mais_mapa_final_inclui_capitulo_no_pdf(self):
        df_b1 = mapa_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            bimestre=1,
            turma="TRA.1A",
        )
        df_final = mapa_final_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            turma="TRA.1A",
        )

        bimestrais, finais = separar_mapa_final([df_final, df_b1])
        self.assertEqual(len(bimestrais), 1)
        self.assertEqual(len(finais), 1)

        conjuntos = processar_multiplos_bimestres(bimestrais)
        conjunto_final = processar_mapa_final(finais[0])
        validar_mapa_final(conjunto_final, conjuntos)

        df_n_final, df_f_final, disc_final, _meta_final = conjunto_final
        resultado_final = calcular_resultado_final(
            df_n_final, df_f_final, disc_final, ch_anual=None
        )

        df_n, df_f, disc, meta = conjuntos[-1]
        nome_curso = meta.get('curso_amigavel') or meta.get('curso') or 'Trânsito'
        stats = calcular_estatisticas(df_n, disc, df_faltas=df_f, metadados=meta)
        figuras = gerar_todos_graficos(df_n, nome_curso, disc, stats, df_f)
        buf = criar_relatorio_pdf(
            nome_curso, stats, figuras, resultado_final=resultado_final
        )

        conteudo = buf.getvalue()
        self.assertIsNotNone(conteudo)
        self.assertGreater(len(conteudo), 1000)

        fitz = pytest.importorskip('fitz')
        doc = fitz.open(stream=conteudo, filetype='pdf')
        try:
            texto = '\n'.join(pagina.get_text() for pagina in doc)
        finally:
            doc.close()

        self.assertIn('Resultado Final do Ano', texto)
        self.assertIn('Quadro Geral do Ano', texto)
        self.assertIn('Resolução CEPE-013/2022', texto)
        self.assertNotIn('Análise Multibimestral', texto)
        for secao in SECOES_REMOVIDAS:
            self.assertNotIn(secao, texto)

    def test_pipeline_bimestral_mais_mapa_final_inclui_secao_no_pdf_aluno(self):
        df_b1 = mapa_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            bimestre=1,
            turma="TRA.1A",
        )
        df_final = mapa_final_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            turma="TRA.1A",
        )

        bimestrais, finais = separar_mapa_final([df_final, df_b1])
        self.assertEqual(len(bimestrais), 1)
        self.assertEqual(len(finais), 1)

        conjuntos = processar_multiplos_bimestres(bimestrais)
        conjunto_final = processar_mapa_final(finais[0])
        validar_mapa_final(conjunto_final, conjuntos)

        df_n_final, df_f_final, disc_final, _meta_final = conjunto_final
        resultado_final = calcular_resultado_final(
            df_n_final, df_f_final, disc_final, ch_anual=None
        )
        rf_aluno = resultado_final_do_aluno(resultado_final, "20260000002")
        self.assertTrue(rf_aluno["encontrado"])

        df_n, df_f, disc, meta = conjuntos[-1]
        nome_curso = meta.get('curso_amigavel') or meta.get('curso') or 'Trânsito'
        stats = calcular_estatisticas(df_n, disc, df_faltas=df_f, metadados=meta)
        comp = comparar_aluno_turma(df_n, df_f, disc, stats, "20260000002")
        buf = criar_relatorio_aluno_pdf(
            nome_curso,
            comp,
            stats,
            resultado_final_aluno=rf_aluno,
        )

        conteudo = buf.getvalue()
        self.assertIsNotNone(conteudo)
        self.assertGreater(len(conteudo), 1000)

        fitz = pytest.importorskip('fitz')
        doc = fitz.open(stream=conteudo, filetype='pdf')
        try:
            texto = '\n'.join(pagina.get_text() for pagina in doc)
        finally:
            doc.close()

        self.assertIn('Resultado Final do Ano', texto)
        self.assertIn('Resolução CEPE-013/2022', texto)

    def test_pipeline_lote_dois_alunos_com_mapa_final(self):
        disciplinas_bim = {
            "MAT": "Matemática I",
            "POR": "Língua Portuguesa I",
            "TRA01": "Legislação de Trânsito",
        }
        disciplinas_fin = {
            "1MAT.006": "MATEMÁTICA - 1ª SÉRIE",
            "1TLP1.INT": "LÍNGUA PORTUGUESA - 1ª SÉRIE",
            "1TT.009": "PLANEJAMENTO DE TRANSPORTES",
        }
        df_b1 = mapa_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            bimestre=1,
            turma="TRA.1A",
            disciplinas=disciplinas_bim,
            alunos=[
                (
                    "20260000001",
                    "Ana Silva",
                    {"MAT": 17.0, "POR": 16.0, "TRA01": 18.0},
                    {"MAT": 1, "POR": 0, "TRA01": 1},
                ),
                (
                    "20260000002",
                    "Bruno Costa",
                    {"MAT": 10.0, "POR": 13.0, "TRA01": 14.0},
                    {"MAT": 3, "POR": 2, "TRA01": 1},
                ),
            ],
        )
        df_final = mapa_final_sintetico(
            curso="TÉCNICO EM TRÂNSITO",
            turma="TRA.1A",
            disciplinas=disciplinas_fin,
            alunos=[
                (
                    "20260000001",
                    "Ana Silva",
                    {"1MAT.006": 78.0, "1TLP1.INT": 82.0, "1TT.009": 86.0},
                    {"1MAT.006": 4, "1TLP1.INT": 6, "1TT.009": 2},
                ),
                (
                    "20260000002",
                    "Bruno Costa",
                    {"1MAT.006": 52.0, "1TLP1.INT": 68.0, "1TT.009": 71.0},
                    {"1MAT.006": 10, "1TLP1.INT": 8, "1TT.009": 6},
                ),
            ],
        )

        bimestrais, finais = separar_mapa_final([df_final, df_b1])
        self.assertEqual(len(bimestrais), 1)
        self.assertEqual(len(finais), 1)

        conjuntos = processar_multiplos_bimestres(bimestrais)
        conjunto_final = processar_mapa_final(finais[0])
        validar_mapa_final(conjunto_final, conjuntos)

        df_n_final, df_f_final, disc_final, _meta_final = conjunto_final
        resultado_final = calcular_resultado_final(
            df_n_final, df_f_final, disc_final, ch_anual=None
        )

        df_n, df_f, disc, meta = conjuntos[-1]
        nome_curso = meta.get('curso_amigavel') or meta.get('curso') or 'Trânsito'
        stats = calcular_estatisticas(df_n, disc, df_faltas=df_f, metadados=meta)

        buffers = {}
        for mat in ["20260000001", "20260000002"]:
            rf_aluno = resultado_final_do_aluno(resultado_final, mat)
            self.assertTrue(rf_aluno["encontrado"])
            comp = comparar_aluno_turma(df_n, df_f, disc, stats, mat)
            buf = criar_relatorio_aluno_pdf(
                nome_curso,
                comp,
                stats,
                resultado_final_aluno=rf_aluno,
            )
            conteudo = buf.getvalue()
            self.assertIsNotNone(conteudo)
            self.assertGreater(len(conteudo), 1000)
            buffers[mat] = conteudo

        self.assertNotEqual(buffers["20260000001"], buffers["20260000002"])

        fitz = pytest.importorskip('fitz')
        textos = {}
        for mat, conteudo in buffers.items():
            doc = fitz.open(stream=conteudo, filetype="pdf")
            try:
                # Normaliza espaços: colunas estreitas quebram frases em várias linhas.
                textos[mat] = ' '.join('\n'.join(pagina.get_text() for pagina in doc).split())
            finally:
                doc.close()

        texto_ana = textos["20260000001"]
        texto_bruno = textos["20260000002"]

        self.assertIn("Ana Silva", texto_ana)
        self.assertIn("20260000001", texto_ana)
        self.assertNotIn("Bruno Costa", texto_ana)
        self.assertNotIn("20260000002", texto_ana)

        self.assertIn("Bruno Costa", texto_bruno)
        self.assertIn("20260000002", texto_bruno)
        self.assertNotIn("Ana Silva", texto_bruno)
        self.assertNotIn("20260000001", texto_bruno)

        self.assertIn("Resultado Final do Ano", texto_ana)
        trecho_rf_ana = texto_ana[texto_ana.index("Resultado Final do Ano"):]
        self.assertIn("Resolução CEPE-013/2022", trecho_rf_ana)
        self.assertIn("Aprovado", trecho_rf_ana)
        self.assertIn("Nenhuma disciplina com nota anual abaixo de 60", trecho_rf_ana)
        self.assertNotIn("Direito à recuperação", trecho_rf_ana)

        self.assertIn("Resultado Final do Ano", texto_bruno)
        trecho_rf_bruno = texto_bruno[texto_bruno.index("Resultado Final do Ano"):]
        self.assertIn("Resolução CEPE-013/2022", trecho_rf_bruno)
        self.assertIn("Direito à recuperação", trecho_rf_bruno)
        self.assertIn("52,0", trecho_rf_bruno)
        self.assertIn("8,0", trecho_rf_bruno)
        self.assertNotIn("Nenhuma disciplina com nota anual abaixo de 60", trecho_rf_bruno)


if __name__ == "__main__":
    unittest.main()
