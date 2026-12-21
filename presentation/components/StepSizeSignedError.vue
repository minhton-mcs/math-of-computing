<script setup lang="ts">
// P03: along the steepest direction (λ = L = 20) each GD step multiplies the error by 1 − 20η.
const cases = [
  { eta: 0.08, cls: 'quad-stable' },
  { eta: 0.1, cls: 'quad-edge' },
  { eta: 0.11, cls: 'quad-unstable' },
].map((c) => ({ ...c, values: Array.from({ length: 9 }, (_, k) => (1 - 20 * c.eta) ** k) }))

const W = 500
const H = 300
const L = 48
const R = 12
const T = 12
const B = 46
const pw = W - L - R
const ph = H - T - B
const yMin = -4
const yMax = 6
const X = (k: number) => L + 14 + (k / 8) * (pw - 28)
const Y = (v: number) => T + (1 - (v - yMin) / (yMax - yMin)) * ph
const f = (n: number) => n.toFixed(1)
const path = (values: number[]) => values.map((v, k) => `${k ? 'L' : 'M'}${f(X(k))} ${f(Y(v))}`).join(' ')
const xTicks = [0, 1, 2, 3, 4, 5, 6, 7, 8]
const yTicks = [-4, -2, 0, 2, 4, 6]
</script>

<template>
  <svg
    class="eos-chart"
    :viewBox="`0 0 ${W} ${H}`"
    role="img"
    aria-label="Signed error along the steepest direction over 8 GD steps. With η = 0.08 it alternates in sign and shrinks toward 0. With η = 0.10 it alternates between +1 and −1. With η = 0.11 it alternates and grows, reaching 4.3 at step 8."
  >
    <line v-for="t in yTicks" :key="`g${t}`" :x1="L" :x2="L + pw" :y1="Y(t)" :y2="Y(t)" class="eos-grid" />
    <g fill="none" stroke-linejoin="round">
      <g v-for="c in cases" :key="c.eta" :class="c.cls">
        <path :d="path(c.values)" />
        <circle v-for="(v, k) in c.values" :key="k" :cx="X(k)" :cy="Y(v)" r="3.5" />
      </g>
    </g>

    <line :x1="L" :x2="L + pw" :y1="T + ph" :y2="T + ph" class="eos-axis" />
    <line :x1="L" :x2="L" :y1="T" :y2="T + ph" class="eos-axis" />
    <text v-for="t in xTicks" :key="`x${t}`" :x="X(t)" :y="T + ph + 20" text-anchor="middle">{{ t }}</text>
    <text :x="L + pw / 2" :y="H - 4" text-anchor="middle" class="eos-muted">iteration</text>
    <text v-for="t in yTicks" :key="`y${t}`" :x="L - 8" :y="Y(t) + 6" text-anchor="end">{{ t }}</text>
    <text :transform="`translate(12 ${T + ph / 2}) rotate(-90)`" text-anchor="middle" class="eos-muted">signed error</text>

    <g v-for="(c, i) in cases" :key="`l${c.eta}`" :class="c.cls" :transform="`translate(${L + 40 + i * 145} ${T + 14})`">
      <line x1="0" x2="26" y1="0" y2="0" />
      <circle cx="13" cy="0" r="3.5" />
      <text x="34" y="6" stroke="none">η = {{ c.eta.toFixed(2) }}</text>
    </g>
  </svg>
</template>
