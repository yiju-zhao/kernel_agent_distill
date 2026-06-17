# Execution Lock

## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## colors
- bg: #FFFFFF
- surface: #F8FAFC
- primary: #D97757
- primary_light: #E89B7D
- accent: #4A90D9
- text: #191919
- text_secondary: #64748B
- text_tertiary: #94A3B8
- border: #E2E8F0
- panel_divider: #334155
- success: #10B981
- warning: #EF4444
- ink: #191919

## typography
- font_family: Arial, sans-serif
- code_family: Consolas, monospace
- body: 18
- cover_title: 56
- hero_number: 64
- title: 30
- subtitle: 22
- code: 15
- annotation: 13
- footnote: 11

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: circle-check, circle-x, bulb, cpu, exchange, settings, chart-bar, code, binary, alert-triangle, gauge, list-check, target, rocket, file-text

## page_rhythm
- P01: anchor
- P02: breathing
- P03: dense
- P04: dense
- P05: dense
- P06: dense
- P07: dense
- P08: dense
- P09: breathing
- P10: dense
- P11: dense
- P12: anchor

## forbidden
- Mixing icon libraries
- rgba()
- `<style>`, `class`, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<script>`, `<iframe>`, `<symbol>`+`<use>`
- `<g opacity>` (set opacity on each child element individually)
- HTML named entities in text — write raw Unicode (`—`, `→`, `×`, `≈`); escape XML reserved chars as `&amp; &lt; &gt; &quot; &apos;`
