# Pixel Snapper Studio — 6-Pillar UI Review

**Audited:** 2026-11-29  
**Baseline:** Abstract 6-pillar UI standards (`egui` / `eframe` desktop audit — no `UI-SPEC.md` in repo)  
**Screenshots:** Not captured (no running GUI window handle attached at audit time; code-level + static metric audit of `src/bin/studio.rs`)

---

## Pillar Scores

| Pillar | Score | Key Finding |
|--------|-------|-------------|
| 1. Copywriting | 2/4 | Copys desatualizadas na abertura/estado vazio (`PNG/JPG` omitindo `TIFF`), inconsistência de rótulos rápidos e excesso de emojis Unicode misturados ao texto |
| 2. Visuals | 2/4 | `top_bar` superlotada (~19 controles quebrando em 2-3 linhas em `960-1320px`) e banners flutuantes com offset fixo `[175.0, 52.0]` colidindo com rótulos do viewport |
| 3. Color | 2/4 | `89` chamadas `Color32::from_rgb*` hardcoded espalhadas sem paleta semântica (`Surface`, `Accent`, `Success`, `Warning`, `Danger`) e fundos de cards variando (`24,34,42` vs `28,30,40` vs `30,33,42`) |
| 4. Typography | 3/4 | Hierarquia funcional (`55x .strong()`, `33x .small()`), mas mistura `FontId::proportional(11/13/14)` avulsos sem escala centralizada no tema |
| 5. Spacing | 2/4 | `75` chamadas manuais de layout com escalas conflitantes (`add_space(2/3/4/6/8/60)`, `rounding(5/6/8)`, 6 valores distintos de `inner_margin`) |
| 6. Experience Design | 3/4 | Boa cobertura de carregamento, cancelamento IA/Lote e `catch_unwind`, porém sem validação imediata ao escolher `.icc/.icm` externo e erro de Soft-Proof escondido na `top_bar` |

**Overall: 14/24**

---

## Top Priority Fixes

1. **Desafogar a `top_bar` em 2 camadas claras (Ação/Arquivo vs Visualização/Zoom)** (`WARNING` — `src/bin/studio.rs:2898-3114`)  
   - **Impacto:** Em larguras de `960px` a `1320px`, ~19 controles no mesmo `horizontal_wrapped` quebram de forma imprevisível e roubam altura do canvas principal.  
   - **Correção concreta:** Separar em barra superior compacta (Abrir, Colar, Copiar, Undo/Redo, A/B, Histórico) + barra fina acoplada ao viewport para Visualização (`Comparar`, `Lado a Lado`, `Prova CMYK`, `Gama`, `Zoom`, `Resetar`).

2. **Extrair tokens semânticos de Cor, Tipografia e Espaçamento** (`WARNING` — `src/bin/studio.rs` global + `configure_style:6741-6745`)  
   - **Impacto:** `89` cores `Color32::from_rgb*` avulsas e `75` medidas manuais deixam os cards (`24,34,42` no Pattern, `28,30,40` no CMYK, `30,33,42` no Resumo) visualmente desalinhados e difíceis de manter.  
   - **Correção concreta:** Criar módulo/struct `ThemeTokens` (`CARD_BG`, `CARD_ALT_BG`, `TEXT_MUTED`, `ACCENT_*`, `SPACE_SM=4`, `SPACE_MD=8`, `SPACE_LG=12`, `RADIUS_SM=4`, `RADIUS_MD=6`) aplicado via `configure_style`.

3. **Atualizar copywriting desatualizado e validar `.icc` no momento da escolha** (`WARNING` — `src/bin/studio.rs:2904, 3276, 5444-5453, 5783`)  
   - **Impacto:** O usuário novo vê apenas `"PNG, JPEG, WebP"` / `"PNG/JPG"` apesar do app suportar **TIFF** e **TIFF CMYK**; e escolher um `.icc` não-CMYK só falha depois ao ativar Soft-Proof ou exportar.  
   - **Correção concreta:** Atualizar os textos para `"PNG, JPG, WebP, TIFF"`, padronizar `"⚡ Salvar Foto IA TIFF CMYK"`, e validar o arquivo `.icc/.icm` imediatamente via `CmykOptions::validate` ao sair do diálogo `rfd`, exibindo toast claro.

---

## Detailed Findings

### Pillar 1: Copywriting (2/4)
- **WARNING — Formatos desatualizados nos convites de entrada (`src/bin/studio.rs:2904`, `3276`):**  
  - Linha `2904`: tooltip `"Ctrl+O (PNG, JPEG, WebP)"` omite `TIFF / CMYK`.  
  - Linha `3276`: estado vazio `"Arraste uma foto (PNG/JPG) para cá"` omite `WebP/TIFF`.
- **WARNING — Inconsistência de verbos na Exportação Rápida (`src/bin/studio.rs:5753-5793`):**  
  - Usa `"⚡ Salvar Foto IA PNG"` ao lado de `"⚡ Foto IA TIFF CMYK"` (verbo omitido).
- **WARNING — Densidade de emojis em rótulos curtos:**  
  - Uso simultâneo de `📋`, `⚖`, `🖼`, `📜`, `🖨`, `⚠`, `📦`, `⚡`, `🗂` nos botões principais aumenta poluição visual e largura mínima em fontes bitmap/sistema do Windows.

### Pillar 2: Visuals (2/4)
- **WARNING — Superlotação na barra superior (`src/bin/studio.rs:2898-3114`):**  
  - 19 controles concorrem por uma única linha horizontal (`Heading` até `Resetar Zoom`). Controles de *documento* (Abrir/Copiar/Histórico) misturam-se com controles de *canvas* (Estilo/Visualização/Prova CMYK/Zoom).
- **WARNING — Posicionamento frágil dos banners flutuantes (`src/bin/studio.rs:3730-3765`):**  
  - `first_loaded_banner` e `ab_mode_banner` usam offset rígido `.anchor(egui::Align2::CENTER_TOP, [175.0, 52.0])`, desalinhando quando o usuário redimensiona o `SidePanel` (`resizable(true)`) e sobrepondo o texto de cabeçalho de `draw_split_compare_pane` (`lines 5852-5864`).

### Pillar 3: Color (2/4)
- **WARNING — Proliferação de cores hardcoded (`89` ocorrências de `Color32::from_rgb*`):**  
  - Superfícies de card usam 3 tons quase idênticos em abas vizinhas: `(24, 34, 42)` em Pattern (`line 4028`), `(28, 30, 40)` em CMYK (`line 5402`) e `(30, 33, 42)` no Resumo de Exportação (`line 5261`).  
  - Azul/verde/âmbar de status aparecem em múltiplos tons próximos (`135,225,165` vs `135,225,180`; `150,200,255` vs `155,205,255` vs `145,205,255`).
- **Sem 60/30/10 formal no tema:** `configure_style` (`line 6741`) usa `Visuals::dark()` padrão sem definir `panel_fill`, `window_fill` ou `widgets.inactive.bg_fill` unificados.

### Pillar 4: Typography (3/4)
- **WARNING — Escala mista:**  
  - Uso consistente de `.strong()` (`55`) e `.small()` (`33`) para hierarquia básica, mas `FontId::proportional(11.0)`, `(13.0)` e `(14.0)` aparecem hardcoded no painter (`5` ocorrências) sem sincronia com `ctx.style().text_styles`.

### Pillar 5: Spacing (2/4)
- **WARNING — Falta de escala fixa (`75` chamadas manuais):**  
  - Espaçamentos misturam `2.0`, `3.0`, `4.0`, `6.0`, `8.0` e `60.0`; arredondamentos variam entre `5.0`, `6.0` e `8.0`; `inner_margin` varia entre `(6,5)`, `(8,5)`, `(8,6)`, `(10,5)` e `12.0`.  
  - Sidebar padrão `375px` (`min_width 330px`) aperta combos e grupos de 5 botões na aba `3. Export`.

### Pillar 6: Experience Design (3/4)
- **Pontos fortes verificados:**  
  - Feedback de progresso para IA (`Bloco X / Y` + `Cancelar IA`), Lote (`Progress` + `Cancelar Lote`), Exportação (`spinner` + `toast`), `catch_unwind` em todas as threads worker e suporte Drag & Drop + Clipboard.
- **WARNING — Lacunas de interação:**  
  1. `Carregar .icc / .icm...` (`lines 5444-5453`) aceita qualquer arquivo no diálogo e só descobre se o perfil é inválido/não-CMYK quando `CmykConverter::new` roda depois.  
  2. `self.soft_proof_error` é renderizado dentro da `top_bar` já lotada (`line 3090`), correndo risco de truncar fora da tela em janelas menores.  
  3. Falta aviso no tooltip ou proteção na Exportação Rápida (`1 Clique`) indicando sobrescrita direta de arquivo existente.
  4. `34` controles entre `.button`/`.selectable_value`/`.checkbox` não possuem `.on_hover_text` (`74` widgets vs `40` tooltips).

---

## Files Audited
- `src/bin/studio.rs` (linhas 1-6762 — análise estática completa e leitura direta das seções `top_bar`, `status_bar`, `controls_panel`, `CentralPanel`, `render_history_window`, `render_pattern_tab`, `render_export_tab`, `configure_style` e `main`).
