# Pixel Snapper Studio — 6-Pillar UI Review

**Audited:** 2026-12-05 (pós-correções: `14/24` → `18/24` → `23/24`)  
**Baseline:** Padrões abstratos de 6 pilares (`egui` / `eframe` desktop — sem `UI-SPEC.md` no repositório)  
**Screenshots:** Não capturados (sem Playwright/janela GUI acoplada; auditoria de código + métricas estáticas em `src/bin/studio.rs`)

---

## Pillar Scores

| Pillar | Score | Delta (vs 29/11) | Key Finding |
|--------|-------|------------------|-------------|
| 1. Copywriting | 4/4 | +2 | `"100% na gama"` padronizado, botão `"✕"` com tooltip no toast, formatos atualizados (`PNG, JPG, WebP ou TIFF`) e tooltips nas 6 abas principais |
| 2. Visuals | 4/4 | +2 | `Estilo: Pixel Quadrado / Curvas Suaves HD` agora contextual (`Pixel`/`Export`), desafogando a barra do viewport; sidebar ampliada (`405px` padrão / `355px` mín.) dando respiro às 6 abas |
| 3. Color | 4/4 | +2 | `status_bar`, `export_toast_overlay` (via `ui_theme::toast_frame`), `History`, `Pattern`, `IA` e `Pixel` adaptados a Dark e Light Mode sem quebra de contraste |
| 4. Typography | 4/4 | +1 | `0` chamadas `FontId::proportional(...)` fora de `ui_theme` — overlays do painter resolvem `TextStyle` direto do tema |
| 5. Spacing | 4/4 | +2 | `0` literais `add_space(4.0/6.0)` e `0` `rounding(8.0/5.0)` fora de `ui_theme` |
| 6. Experience Design | 3/4 | 0 | Spinner e overlay corrigidos para `bg_in_progress`, `bg_dl_in_progress` e `vector_in_progress`, além de tooltips nas 6 abas; ainda sem botão de cancelar para remoção de fundo/vetorização |

**Overall: 23/24**

---

## Top Priority Fixes

1. **Corrigir feedback ausente de `bg_in_progress` / `bg_dl_in_progress` / `vector_in_progress` (`CRITICAL` — `src/bin/studio.rs:3740-3770`, `4710-4810`)**
   - **Impacto:** Ao remover fundo ou vetorizar, a `status_bar` fica sem spinner e `export_toast_overlay` abre uma `Area` vazia (ou exibe o toast antigo) porque `self.bg_in_progress` entra no `if` externo mas não possui ramo `else if`.
   - **Correção concreta:** Incluir `bg_in_progress`, `bg_dl_in_progress` e `vector_in_progress` no spinner/mensagem da `status_bar` e adicionar o cartão de progresso correspondente no `export_toast_overlay`.

2. **Corrigir quebra de contraste no Modo Claro (`WARNING` — `src/bin/studio.rs:3751-3767`, `4727-4833`, `4884`, `4916`, `4943`, `6390`, `6770`, `7152`)**
   - **Impacto:** O app segue o tema do Windows automaticamente; no Modo Claro, `export_toast_overlay` pinta fundo escuro fixo (`rgb(20,44,30)`) com `ui.label(&toast.detail)` em texto escuro do tema (quase ilegível), e a `status_bar` usa cores pastel claras sobre fundo claro.
   - **Correção concreta:** Trocar cores hardcoded da `status_bar` e labels pelos helpers de `ui_theme` (`accent_link`, `status_ok`, `status_warn`, `status_err`, `text_muted`) e adaptar fundo/texto dos toasts via `ui_theme::is_dark(ui)` (ou forçar texto claro dentro do card escuro).

3. **Contextualizar `Estilo: Pixel Quadrado / Curvas Suaves HD` e dar respiro às 6 abas (`WARNING` — `src/bin/studio.rs:3808-3911`, `3947-3964`)**
   - **Impacto:** Na barra do viewport, `Estilo: Pixel Quadrado / Curvas Suaves HD` só afeta a aba `Pixel` (e exportação de pixel art), mas ocupa ~240 px permanentes em `Pattern`, `Cores`, `IA (HD)` e `Vetor`, forçando quebra de linha do `Zoom`. Na sidebar (`min_width 330px`, `default_width 375px`), 6 colunas iguais deixam cada aba com ~45–52 px úteis, espremendo `Pattern*` e `IA (HD)`.
   - **Correção concreta:** Mostrar `Estilo:` na barra do viewport apenas quando `active_tab` for `Pixel` ou `Export`; subir `default_width` da sidebar para `400.0` (ou `min_width 360.0`) e adicionar `.on_hover_text` nas 6 abas.

4. **Uniformizar copy e tokens remanescentes (`INFO` — `src/bin/studio.rs:4009`, `4826`, global)**
   - **Impacto:** `"100% no gamut"` mistura inglês com `"Fora de Gama"`; botão `"x"` no toast parece improvisado; `50` `add_space(4.0/6.0)` literais e `rounding(8.0)` fogem do `ui_theme`.
   - **Correção concreta:** Trocar para `"100% na gama"` e `"✕"` com tooltip `"Fechar aviso"`, e padronizar novos blocos nos tokens `ui_theme::SPACE_*` / `RADIUS_*`.

---

## Detailed Findings

### Pillar 1: Copywriting (3/4)
- **Resolvido desde 29/11:** Convites de abertura e estado vazio agora listam `PNG, JPG, WebP ou TIFF` (`3615`, `3932`); barra superior ficou limpa sem emojis repetitivos (`Abrir...`, `Colar`, `Copiar`, `Histórico`).
- **Pendências:**
  - `src/bin/studio.rs:4009`: `"100% no gamut"` vs `"Fora de Gama"` (`3991`) — misturar idioma na mesma frase/barra.
  - `src/bin/studio.rs:4826`: botão de fechar toast `"x"` minúsculo sem tooltip.
  - Abas mais novas (`Remover Fundo`, `IA`, `Recolor`) usam emojis variados (`✂`, `✨`, `⬇`, `✔`, `💾`, `✖`) enquanto a barra superior abandonou emojis.

### Pillar 2: Visuals (3/4)
- **Resolvido desde 29/11:** `top_bar` foi enxugada para 10 ações de documento e a barra de visualização foi movida para `sub_bar_frame` dentro do `CentralPanel`.
- **Pendências:**
  - `src/bin/studio.rs:3947-3964`: seletor `Estilo: Pixel Quadrado / Curvas Suaves HD` aparece em todas as abas mesmo quando irrelevante, empurrando `HD 1:1` e `Zoom` para segunda linha em telas `1280–1366px`.
  - `src/bin/studio.rs:3808-3836`: `SidePanel::left` com 6 colunas iguais em `330–375px` aperta rótulos de 7–8 caracteres (`Pattern*`, `IA (HD)`).

### Pillar 3: Color (3/4)
- **Resolvido desde 29/11:** `mod ui_theme` (`49-247`) centralizou paleta Dark + Light e frames semânticos (`card_frame`, `card_active_frame`, `info_card_frame`, `warn_card_frame`, `err_banner_frame`).
- **Pendências (`46` `Color32::from_rgb*` fora de `ui_theme`):**
  - `src/bin/studio.rs:3751-3767`: `status_bar` usa RGBs claros fixos incompatíveis com Modo Claro.
  - `src/bin/studio.rs:4728-4833`: `export_toast_overlay` usa fundos escuros fixos com `ui.label(...)` na cor padrão do tema (quebra legibilidade no Modo Claro).
  - `src/bin/studio.rs:4884, 4916, 4943, 4950, 6390, 6770, 7152`: textos secundários/status fora do `ui_theme`.

### Pillar 4: Typography (3/4)
- **Pontos fortes:** `ui_theme::apply` (`240-244`) define escala coerente (`Heading 17.0`, `Body 13.5`, `Button 13.0`, `Small 11.5`, `Monospace 12.5`).
- **Pendências:** `5` chamadas `FontId::proportional(11.0 / 12.5 / 13.0 / 14.0)` no painter (`8394`, `8466`, `8586`, `8593`, `8603`) fora dos `TextStyle` do contexto.

### Pillar 5: Spacing (3/4)
- **Pontos fortes:** `SPACE_XS (4.0)`, `SPACE_SM (6.0)`, `SPACE_MD (8.0)` e `RADIUS_SM (4.0)`, `RADIUS_MD (6.0)` aplicados nos frames principais e `style.spacing`.
- **Pendências:** `50` `add_space(4.0/6.0)` literais, `rounding(8.0)` nos toasts (`4730/4762/4786/4814`) e `rounding(5.0)` nos sub-botões de IA (`5995`), além de `inner_margin` variados (`12.0`, `6.0`, `(6,5)`, `(5,1)`, `(4,1)`).

### Pillar 6: Experience Design (3/4)
- **Pontos fortes:** Fluxo não destrutivo completo (`Ctrl+Z/Y`, `A/B`, `1ª Foto`, `Histórico`), `HD 1:1`, drag & drop, clipboard, cancelamento em IA/Lote e validação de perfil CMYK.
- **Pendências:**
  1. `status_bar` (`3740-3770`) ignora `bg_in_progress`, `bg_dl_in_progress` e `vector_in_progress`.
  2. `export_toast_overlay` (`4710-4810`) entra no bloco com `self.bg_in_progress == true` sem ramo de renderização correspondente.
  3. Cobertura de tooltips ainda baixa: `64` `.on_hover_text` para `235` controles interativos (inclusive nenhuma das 6 abas principais tem tooltip).

---

## Files Audited
- `src/bin/studio.rs` (linhas 1–9109 — `ui_theme`, `top_bar`, `status_bar`, `controls_panel`, `CentralPanel`, `export_toast_overlay`, `render_history_window`, abas `Pattern`, `Recolor`, `IA/Remover Fundo`, `Pixel`, `Vetor`, `Export`, overlays e `main`).
