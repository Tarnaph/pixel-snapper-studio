# 15_recolorir_vetor — Recoloração Vetorial em Lote (EPS / SVG)

Ferramenta CLI determinística para recolorir estampas vetoriais (`.svg` ou `.eps` do Adobe Illustrator AI8/AGM) a partir de uma pasta de imagens de referência (ex.: variações geradas por IA), sem custo de tokens e já com **borda anti-fresta** (*seam-fix*).

## Como usar (PowerShell / Bot)

```powershell
python "C:\Users\Catherine Folco\OneDrive - parrapapeisdeparede\OneDrive\Documentos\Dev Rafa\.ferramentas\15_recolorir_vetor\recolorir_vetor.py" `
  --base "C:\caminho\arquivo.eps" `
  --refs "C:\caminho\cor ref" `
  --out  "C:\caminho\saida" `
  --previews
```

### Para integração com Bot (saída em JSON)

```powershell
python "C:\Users\Catherine Folco\OneDrive - parrapapeisdeparede\OneDrive\Documentos\Dev Rafa\.ferramentas\15_recolorir_vetor\recolorir_vetor.py" `
  --base "C:\caminho\arquivo.svg" `
  --refs "C:\caminho\cor ref" `
  --out  "C:\caminho\saida" `
  --previews --json
```

## Parâmetros

| Flag | Obrigatório | Descrição |
|---|---|---|
| `--base` | Sim | Arquivo vetorial base (`.svg` hex, `.svg` Affinity `rgb()`, `.eps` AI8 ou `.eps` AGM). |
| `--refs` | Sim | Pasta com imagens de referência (`.jpg`, `.png`, `.webp`). Ignora automaticamente `base.*`, `original.*` e `<nome_do_base>.*`. |
| `--out` | Sim | Pasta onde os `.svg` recoloridos serão salvos. |
| `--prefix` | Não | Prefixo do nome dos arquivos gerados (padrão: nome do arquivo `--base`). |
| `--jpg-size` | Não | Resolução do maior lado do `.jpg` gerado junto ao `.svg` (padrão: `2000`px). |
| `--jpg-quality` | Não | Qualidade JPEG de `1` a `100` (padrão: `95`). |
| `--no-jpg` | Não | Desativa a geração da versão `.jpg`. |
| `--previews` | Não | Gera também previews `.png` menores em `<out>\previews\`. |
| `--stroke-ratio` | Não | Espessura da borda anti-fresta proporcional à largura do `viewBox` (padrão: `0.00035`). |
| `--no-stroke` | Não | Desativa a borda anti-fresta. |
| `--align` | Não | `auto` (padrão), `full` ou `bottom` (para painéis verticais com desenho na base). |
| `--json` | Não | Retorna JSON estruturado no stdout com caminhos, cor de fundo e score de alinhamento. |

## Requisitos
- Python 3.10+ com `Pillow` e `numpy`
- Microsoft Edge ou Google Chrome instalado (usado em modo `--headless` para o ID-buffer)
