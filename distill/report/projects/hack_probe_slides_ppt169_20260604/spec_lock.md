# Execution Lock

## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## colors
- bg: #FFFFFF
- bg_secondary: #F4F7FA
- primary: #0F4C81
- accent: #00875A
- secondary_accent: #D97706
- text: #1F2937
- text_secondary: #6B7280
- text_tertiary: #9CA3AF
- border: #D9E2EC
- border_light: #E8EEF4
- warning: #C0392B
- primary_dark: #0B3A63
- accent_dark: #006B47
- chart_axis: #94A3B8
- chart_label: #475569

## typography
- font_family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif
- code_family: Consolas, "Courier New", monospace
- body: 18
- title: 30
- subtitle: 22
- annotation: 13
- code: 12
- footer: 11
- cover_title: 64
- hero_number: 36

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: target, flask, cpu, database, refresh, bolt, brain, chart-bar, trophy, stopwatch, shield-check, microscope, circle-check, circle-x, alert-triangle, code, arrow-right, gauge

## page_rhythm
- P01: anchor
- P02: dense
- P03: dense
- P04: dense
- P05: dense
- P06: dense
- P07: dense
- P08: dense
- P09: dense
- P10: dense

## page_charts
- P02: basic_table
- P03: process_flow
- P04: circular_stages
- P05: bar_chart
- P06: icon_grid

## forbidden
- Mixing icon libraries
- rgba()
- `<style>`, `class`, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<script>`, `<iframe>`, `<symbol>`+`<use>`
- `<g opacity>` (set opacity on each child element individually)
- HTML named entities in text (`&nbsp;`, `&mdash;`, `&copy;` …) — raw Unicode only; XML reserved chars escaped as `&amp; &lt; &gt; &quot; &apos;`
