"""Gera os notebooks do Google Colab a partir dos módulos de src/.

O código de cada módulo vira células (uma por função/classe); os módulos de apoio
(config, avaliacao, comites.comum, ...) são importados do repositório clonado.

    python notebooks/gerar_notebooks.py
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
SAIDA = PROJ / "notebooks"
REPO_URL = "https://github.com/daniloas80/smurfing-serie-temporal.git"
COLAB_URL = "https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/"

SETUP_MD = f"""## Preparação do ambiente

A célula abaixo, no Colab:
1. monta o Google Drive e clona o repositório em `MyDrive/smurfing-serie-temporal` (ou atualiza com `git pull`);
2. instala as versões fixadas em `requirements.txt`;
3. coloca o repositório no `sys.path`, para que `from src import ...` funcione.

Os dados processados ficam no Drive, assim cada notebook continua do ponto em que o anterior parou.
**Atenção ao espaço:** a reprodução completa ocupa cerca de 12 GB em `data_processed/`
(≈2,4 GB de scores da Etapa C e ≈8,4 GB dos comitês).

Se a instalação avisar que versões de `numpy`/`pandas`/`tensorflow` mudaram, use
*Ambiente de execução → Reiniciar sessão* e rode esta célula de novo (a segunda vez é rápida).
Fora do Colab (Jupyter local, a partir da pasta `notebooks/`), a célula só ajusta o caminho."""

SETUP = f'''import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REPO_URL = "{REPO_URL}"
NO_COLAB = "google.colab" in sys.modules

if NO_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    REPO = Path("/content/drive/MyDrive/smurfing-serie-temporal")
    if (REPO / ".git").exists():
        subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
    else:
        subprocess.run(["git", "clone", REPO_URL, str(REPO)], check=True)
    pacotes = [l.strip() for l in (REPO / "requirements.txt").read_text().splitlines()
               if l.strip() and l.split("==")[0] not in {{"jupyter", "ipykernel", "nbconvert"}}]
    def versoes():
        v = {{}}
        for p in ("numpy", "pandas", "scipy", "tensorflow", "keras"):
            try:
                v[p] = metadata.version(p)
            except metadata.PackageNotFoundError:
                v[p] = None
        return v
    antes = versoes()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pacotes], check=True)
    if versoes() != antes:
        print("Pacotes base foram atualizados: reinicie a sessão e rode esta célula de novo.")
else:
    REPO = Path.cwd().resolve().parent

os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
print("Repositório:", REPO)'''

UTIL = '''from IPython.display import Image, Markdown, display

from src import config


def mostrar_figuras(*nomes):
    for nome in nomes:
        p = config.FIGURAS_DIR / nome
        if p.exists():
            display(Markdown(f"**{nome}**"), Image(filename=str(p)))
        else:
            print("figura não encontrada:", p)


def mostrar_relatorio(nome):
    display(Markdown((config.RELATORIOS_DIR / nome).read_text(encoding="utf-8")))'''

DADOS_MD = """## Dataset IBM AMLworld (HI-Small)

Se `data_links/HI-Small_Trans.csv` e `data_links/HI-Small_Patterns.txt` não existirem, a célula baixa os dois
arquivos do Kaggle com `kagglehub` e os copia para o Drive (≈450 MB, só na primeira vez).
Se o download pedir autenticação, cadastre `KAGGLE_USERNAME` e `KAGGLE_KEY` em *Secrets* (ícone de chave no Colab)
ou envie os dois arquivos manualmente para `MyDrive/smurfing-serie-temporal/data_links/`."""

DADOS = '''import shutil

config.DATA_LINKS_DIR.mkdir(parents=True, exist_ok=True)
faltando = [p for p in (config.TRANS_CSV, config.PATTERNS_TXT) if not p.exists()]
if faltando:
    if NO_COLAB:
        from google.colab import userdata
        for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                os.environ[k] = userdata.get(k)
            except Exception:
                pass
    import kagglehub
    for p in faltando:
        origem = kagglehub.dataset_download("ealtman2019/ibm-transactions-for-anti-money-laundering-aml", path=p.name)
        shutil.copy(origem, p)
for p in (config.TRANS_CSV, config.PATTERNS_TXT):
    print(p.name, f"{p.stat().st_size / 1e6:.0f} MB")'''


def reescrever_imports(src: str, pacote: str) -> str:
    pai = pacote.rsplit(".", 1)[0]
    src = re.sub(r"(?m)^(\s*)from \.\. import ", rf"\1from {pai} import ", src)
    src = re.sub(r"(?m)^(\s*)from \.\.(\w)", rf"\1from {pai}.\2", src)
    src = re.sub(r"(?m)^(\s*)from \. import ", rf"\1from {pacote} import ", src)
    return re.sub(r"(?m)^(\s*)from \.(\w)", rf"\1from {pacote}.\2", src)


def eh_main(no: ast.stmt) -> bool:
    return (isinstance(no, ast.If) and isinstance(no.test, ast.Compare)
            and isinstance(no.test.left, ast.Name) and no.test.left.id == "__name__")


def celulas_do_modulo(rel: str) -> list[dict]:
    caminho = PROJ / rel
    texto = caminho.read_text(encoding="utf-8")
    linhas = texto.splitlines()
    arvore = ast.parse(texto)
    pacote = ".".join(Path(rel).with_suffix("").parts[:-1])
    corpo = arvore.body
    doc = ast.get_docstring(arvore)
    if doc:
        corpo = corpo[1:]
    blocos: list[list[str]] = []
    inicio = arvore.body[0].end_lineno if doc else 0
    anterior_def = True
    for no in corpo:
        if eh_main(no):
            break
        fim = no.end_lineno
        trecho = linhas[inicio:fim]
        eh_def = isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if eh_def or anterior_def or not blocos:
            blocos.append(trecho)
        else:
            blocos[-1].extend(trecho)
        anterior_def = eh_def
        inicio = fim
    cel = [md(f"## `{rel}`\n\n" + (doc or ""))]
    for b in blocos:
        s = "\n".join(b).strip("\n")
        if s.strip():
            cel.append(code(reescrever_imports(s, pacote)))
    return cel


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": linhas_fonte(s)}


def code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": linhas_fonte(s)}


def linhas_fonte(s: str) -> list[str]:
    ls = s.strip("\n").split("\n")
    return [l + "\n" for l in ls[:-1]] + [ls[-1]]


def executar(titulo: str, codigo: str) -> list[dict]:
    return [md(f"### Execução: {titulo}"), code(codigo)]


def notebook(nome: str, titulo: str, intro: str, corpo: list[dict]) -> None:
    cabecalho = md(f"# {titulo}\n\n[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
                   f"({COLAB_URL}{nome})\n\n{intro}")
    nb = {"cells": [cabecalho, md(SETUP_MD), code(SETUP), code(UTIL), *corpo],
          "metadata": {"colab": {"provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    (SAIDA / nome).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("gerado", nome)


ORDEM = ("Os notebooks devem ser executados em ordem (01 → 05); cada um lê do Drive o que o anterior gravou. "
         "Deixe o ambiente em CPU: as sementes são fixadas por modelo, e a GPU pode introduzir pequenas "
         "diferenças numéricas.")


def main() -> None:
    notebook(
        "01_dados_e_pipeline.ipynb", "01 · Dados, EDA, pipeline e base de janelas",
        f"Lê o HI-Small, estuda os padrões de fan-out, faz a análise exploratória, monta a grade conta × bloco de 6h "
        f"(`data_processed/grid.parquet`) e a base de janelas com split temporal (`data_processed/base.npz`).\n\n{ORDEM}",
        [md(DADOS_MD), code(DADOS),
         *celulas_do_modulo("src/patterns.py"), *executar("padrões", "main()"),
         *celulas_do_modulo("src/eda.py"), *executar("EDA", "main()"),
         code('mostrar_figuras("fig_serie_agregada_por_hora.png", "fig_moedas.png", "fig_hubs.png")\n'
              'mostrar_relatorio("relatorio_eda.md")'),
         *celulas_do_modulo("src/pipeline.py"), *executar("grade conta × bloco de 6h", "main()"),
         *celulas_do_modulo("src/dataset.py"), *executar("base de janelas", "main()")])

    notebook(
        "02_modelos_tabulares_e_dtw.ipynb", "02 · Baselines, modelos tabulares e 1-NN DTW",
        f"Baselines ingênuos, Árvore de Decisão e XGBoost nas variantes de pré-processamento (ablação), "
        f"repetição do XGBoost com sementes 1, 2 e 3, e o 1-NN com DTW numa amostra.\n\n{ORDEM}",
        [*celulas_do_modulo("src/exp_tabulares.py"),
         *executar("todas as variantes (semente padrão)", "main()"),
         *executar("XGBoost no dado bruto com sementes 1, 2 e 3",
                   'main(variantes=("bruto",), seeds=(1, 2, 3), so={"xgboost"})'),
         *celulas_do_modulo("src/exp_dtw.py"), *executar("1-NN DTW", "main()")])

    notebook(
        "03_modelos_profundos.ipynb", "03 · Modelos profundos",
        f"CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, híbrido Conv1D+GRU e DLinear em todas as variantes, "
        f"e a repetição no dado bruto com sementes 1, 2 e 3. É o notebook mais demorado.\n\n{ORDEM}",
        [*celulas_do_modulo("src/exp_profundos.py"),
         *executar("todas as variantes (semente padrão)", "main(list(MODELOS))"),
         *executar("dado bruto com sementes 1, 2 e 3",
                   'main(list(MODELOS), variantes=("bruto",), seeds=(1, 2, 3))')])

    notebook(
        "04_consolidacao_etapa_c.ipynb", "04 · Consolidação dos resultados (Etapa C)",
        f"Junta os resultados de `resultados/`, gera as tabelas do relatório e as figuras de ablação, "
        f"horizonte e curvas de aprendizado.\n\n{ORDEM}",
        [*celulas_do_modulo("src/consolidar.py"), *executar("consolidação", "main()"),
         code('mostrar_figuras("fig_ablacao_pr_auc.png", "fig_horizonte.png", "fig_curvas_aprendizado.png")\n'
              'mostrar_relatorio("relatorio_etapa_c.md")')])

    notebook(
        "05_comites.ipynb", "05 · Comitês de máquinas",
        f"Via 2 (os 9 modelos da Etapa C, individuais e com bagging), Via 3 (10 famílias novas sobre o vetor "
        f"achatado), comitês heterogêneos (votação e stacking) e o quadro comparativo final. "
        f"Cada módulo é definido e executado em sequência, porque `bagging` e `main` se repetem entre eles.\n\n{ORDEM}",
        [*celulas_do_modulo("src/comites/via2.py"),
         *executar("Via 2 — modelos individuais", "ctx = Ctx()\nverificar_equivalencia(ctx)\nbase(ctx)"),
         *executar("Via 2 — bagging", "ctx = Ctx()\nverificar_equivalencia(ctx)\nbagging(ctx)"),
         *celulas_do_modulo("src/comites/via3.py"),
         *executar("Via 3 — modelos individuais", "ctx = Ctx()\nindividuais(ctx)"),
         *executar("Via 3 — bagging", "ctx = Ctx()\nbagging(ctx)"),
         *celulas_do_modulo("src/comites/heterogeneos.py"),
         *executar("comitês heterogêneos e stacking", "main()"),
         *celulas_do_modulo("src/comites/consolidar.py"),
         *executar("quadro comparativo", "main()"),
         code('mostrar_figuras("fig_comites_tamanho.png", "fig_comites_correlacao.png", "fig_comites_quadro.png")\n'
              'mostrar_relatorio("relatorio_comites.md")')])


if __name__ == "__main__":
    main()
