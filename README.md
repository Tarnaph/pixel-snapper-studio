# Pixel Snapper Studio

Aplicativo desktop (**GUI em `eframe`/`egui`**) e ferramenta **CLI** em Rust para **super-resolução e remoção de fundo com IA ONNX** (DirectML GPU / CPU), criação de **patterns contínuos (*seamless*)**, **recoloração HD (Sanzo Wada)**, **Pixel Art / Vetorização Pro (Bézier)**, **projetos salvos `.pss` com histórico completo** e exportação profissional com **gerenciamento de cores ICC (RGB & CMYK para gráfica)**.

---

## Principais Recursos

### 0. Pattern (Estamparia & Texturas Sem Emenda)
- Geração offline de padrões repetíveis nos eixos **Horizontal**, **Vertical** ou **Ambos (H + V)**.
- Métodos: **Costura Inteligente (`SmartQuilt`)**, **Fusão Suave (`CrossBlend`)**, **Espelho (`Mirror`)**, **Tijolo (`BrickH`)**, **Meio-Passo (`HalfDropV`)** e **Só Quadrantes (`OffsetOnly`)**.
- Equalização de iluminação, troca rápida de quadrantes `50%` e preview ao vivo lado a lado (**Tile + Mosaico Repetido**).

### 1. Cores (Recoloração HD & Paletas Sanzo Wada)
- Extração perceptual de grupos de cores com proteção automática de fundos claros/papel, conta-gotas direto na imagem e presets das combinações de cores **Sanzo Wada**.

### 2. IA (HD): Super-Resolução & Remoção de Fundo (ONNX + GPU DirectML / CPU)
- **Nitidez Rápida Nativa (1x, sem IA):** filtro `UnsharpMask` paralelo direto em Rust (no Studio, em Lote e via `--unsharp` no CLI) para dar nitidez em poucos segundos mantendo o tamanho original (inclusive 8K).
- **Super-Resolução:** processamento por blocos (*tiles*) configuráveis (`128`–`512 px`) com sobreposição suave, descoberta automática de modelos `.onnx` em `models/` (ou `%LOCALAPPDATA%\PixelSnapperStudio\models`) e download integrado em 1 clique (`Nomos2 HQ`, `NMKD Siax`, `ClearReality V1`, `UltraSharp V2`, `PurePhoto`, `Remacri`, `RealESRGAN`, `Upscayl Digital Art`). Ajustes pós-IA ao vivo: força de mistura, nitidez, brilho, contraste e saturação.
- **Remoção de Fundo com IA:** download em 1 clique de modelos curados (**BiRefNet Lite**, **RMBG 1.4**, **BiRefNet Full**), recorte em resolução cheia e ajuste fino das bordas ao vivo em **HD 1:1** (*Encolher/Expandir*, *Feather*, *Corte Firme*, *Descontaminar Borda*, *Inverter máscara*) com fundo de preview configurável e exportação direta em PNG transparente.

### 3. Pixel Art & Vetorização Pro (Curvas Bézier)
- **Modo Foto → Pixel Art & Snapper:** quantização perceptual em **Oklab**, dithering (`Bayer 2×2 / 4×4 / 8×8`, `Floyd-Steinberg`), limpeza de ruído (*despeckle*), paletas retrô ou edição livre de paleta, e detecção automática de grade para corrigir pixel art desalinhada.
- **Vetorização Pro:** traçado em curvas Bézier cúbicas com detecção automática e presets (*Logo/Flat*, *Ilustração*, *Line Art*, *Foto/Poster*), preview wireframe e exportação **SVG / PDF**.

### 4. Projetos `.pss`, Fluxo Não Destrutivo, Lote & CMYK ICC
- **Salvar & Reabrir Projetos (`.pss`):** botão **Salvar Projeto** (`Ctrl+Shift+S`) empacota em um único arquivo `.pss` a imagem original (inclusive colada via `Ctrl+V`), **todas as etapas do Histórico Não Destrutivo**, **todas as versões de IA geradas**, a máscara do **Remover Fundo** e todos os ajustes de todas as abas. Reabre via **Abrir...** (`Ctrl+O`) ou **Arrastar e Soltar**.
- **Formatos suportados:** **PNG**, **JPEG**, **WebP** (leitura), **SVG**, **PDF vetorial**, **TIFF lossless** e **Projetos `.pss`**.
- **Exportação TIFF CMYK (`CMYK8 LZW`, `300 DPI`)** com perfil ICC embutido (tag `34675`) via motor puro em Rust (`moxcms`):
  - Perfis oficiais integrados: **FOGRA39 (`ISO Coated v2 300%`)** e **SWOP v2 (`CGATS001`)**, além de suporte a arquivos **`.icc` / `.icm`** personalizados com validação imediata.
  - Conversão em **Colorimétrico Relativo + BPC** (*Black Point Compensation*) ou **Perceptual**, com achatamento de transparência na cor do papel.
  - Leitura nativa de arquivos **TIFF CMYK** no Studio, Lote e CLI.
- **Soft-Proofing CMYK em tempo real:** simulação na tela das cores impressas e destaque visual de áreas **Fora de Gama** (*Out-of-Gamut*).
- **Fluxo completo no Studio:** tema automático **Claro / Escuro**, visualizador **HD 1:1 (até 4096 px)**, rodapé fixo **⚡ Exportar Rápido** em 1 clique (`PNG`, `JPG`, `TIFF` / `TIFF CMYK`, `SVG`), histórico não destrutivo (`Ctrl+Z`/`Ctrl+Y`), comparação **A/B (`B`)**, **1ª Foto (`F`)**, `Ctrl+V`/`Ctrl+C`, recorte, rotação `90°`, repetição de tile (`1×1`, `2×2`, `3×3`) e processamento em **Lote**.

---

## Instalação (Windows)

Baixe o instalador na página de [Releases](https://github.com/Tarnaph/pixel-snapper-studio/releases) (`PixelSnapperStudio-Setup-1.2.1.exe`), que instala o **Pixel Snapper Studio**, o **CLI**, `DirectML.dll` e os modelos `.onnx` configurados.

---

## Compilando do Código-Fonte

Requer [Rust](https://www.rust-lang.org/) (`cargo` 1.85+).

```powershell
git clone https://github.com/Tarnaph/pixel-snapper-studio.git
cd pixel-snapper-studio
cargo build --release
```

Binários gerados em `target/release/`:
- `spritefusion-pixel-snapper-studio.exe` (Interface Desktop)
- `spritefusion-pixel-snapper.exe` (CLI)

Para rodar os testes automatizados:

```powershell
cargo test
```

---

## Uso pelo Terminal (CLI)

```text
spritefusion-pixel-snapper <ENTRADA> <SAÍDA> [CORES] [OPÇÕES]
```

`<ENTRADA>` e `<SAÍDA>` aceitam arquivo único ou diretórios inteiros para processamento em lote.

### Exemplo: IA 4x + Reconstrução Pixel/Foto + Exportação TIFF CMYK (FOGRA39)

```powershell
spritefusion-pixel-snapper.exe `
  "C:\caminho\entrada" `
  "C:\caminho\saida_cmyk" `
  --ai-upscale 4x-ClearRealityV1-fp32-opset17.onnx `
  --ai-tile 192 --ai-overlap 24 --ai-strength 1.0 --ai-sharpen 1.0 `
  --photo --size 3684 --all-colors --dither none `
  --sharpness 0.40 --smooth 0.20 --contrast 1.00 --saturation 1.00 --despeckle 0 `
  --svg-style squares --format tif --scale 1 `
  --cmyk --cmyk-profile fogra39 --cmyk-intent relative
```

Consulte todas as flags disponíveis com:

```powershell
spritefusion-pixel-snapper.exe --help
spritefusion-pixel-snapper.exe --list-models
```

---

## Contribuidores

- [@Tarnaph](https://github.com/Tarnaph)
- [@parrababydecor-commits](https://github.com/parrababydecor-commits) (Parra Baby)

---

## Licença

MIT License — veja o arquivo [LICENSE](LICENSE).
