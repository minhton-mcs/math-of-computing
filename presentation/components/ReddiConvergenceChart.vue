<script setup lang="ts">
import seedZero from '../../results/p11-experiment-seed-0.json'

const lastStep = 120
const { adam, amsgrad } = seedZero[0].metrics.traces
const adamIterates = adam.iterates.slice(0, lastStep + 1)
const amsgradIterates = amsgrad.iterates.slice(0, lastStep + 1)

const W = 500
const H = 282
const L = 58
const R = 76
const T = 16
const B = 44
const pw = W - L - R
const ph = H - T - B
const yMin = -1.14
const yMax = 1.14
const X = (step: number) => L + (step / lastStep) * pw
const Y = (val: number) => T + ((yMax - val) / (yMax - yMin)) * ph
const f = (n: number) => n.toFixed(1)
const path = (values: number[]) =>
  values.map((v, i) => `${i ? 'L' : 'M'}${f(X(i))} ${f(Y(v))}`).join(' ')

const xTicks = [0, 30, 60, 90, 120]
const yTicks = [-1, -0.5, 0, 0.5, 1]
</script>

<template>
  <svg
    class="eos-chart"
    :viewBox="`0 0 ${W} ${H}`"
    role="img"
    aria-label="Iterate x_t over the first 120 steps (40 cycles) of P11 seed 0. Bias-corrected Adam dips briefly on each spike and immediately rebounds to the worst boundary x = +1. AMSGrad moves steadily downward, hitting the true optimum x* = -1 at step 37 and staying near -1."
  >
    <defs>
      <clipPath id="reddi-plot"><rect :x="L" :y="T" :width="pw" :height="ph" /></clipPath>
    </defs>

    <!-- Target band near x* = -1 -->
    <rect :x="L" :y="Y(-0.9)" :width="pw" :height="Y(-1.06) - Y(-0.9)" class="eos-band" />

    <!-- Horizontal gridlines -->
    <line v-for="t in yTicks" :key="`g${t}`" :x1="L" :x2="L + pw" :y1="Y(t)" :y2="Y(t)" class="eos-grid" />

    <!-- Reference boundaries: +1 (worst) and -1 (optimum) -->
    <line :x1="L" :x2="L + pw" :y1="Y(1)" :y2="Y(1)" class="eos-limit" />
    <line :x1="L" :x2="L + pw" :y1="Y(-1)" :y2="Y(-1)" class="eos-limit" />

    <g clip-path="url(#reddi-plot)" fill="none" stroke-linejoin="round">
      <path :d="path(adamIterates)" class="eos-gd" />
      <path :d="path(amsgradIterates)" class="eos-rms" />
    </g>

    <!-- Axes and ticks -->
    <line :x1="L" :x2="L + pw" :y1="T + ph" :y2="T + ph" class="eos-axis" />
    <text v-for="t in xTicks" :key="`x${t}`" :x="X(t)" :y="T + ph + 19" text-anchor="middle">{{ t }}</text>
    <text :x="L + pw / 2" :y="H - 3" text-anchor="middle" class="eos-muted">online round t (first 40 cycles)</text>
    <text v-for="t in yTicks" :key="`y${t}`" :x="L - 8" :y="Y(t) + 6" text-anchor="end">{{ t > 0 ? `+${t}` : t }}</text>
    <text :transform="`translate(14 ${T + ph / 2}) rotate(-90)`" text-anchor="middle" class="eos-muted">iterate xₜ</text>

    <!-- Direct non-overlapping labels -->
    <text :x="L + pw + 8" :y="Y(1) + 4">+1</text>
    <text :x="L + pw + 8" :y="Y(1) + 21" class="eos-muted">worst</text>
    <text :x="L + pw + 8" :y="Y(-1) - 3">x* = −1</text>
    <text :x="L + pw + 8" :y="Y(-1) + 14" class="eos-muted">opt</text>

    <text :x="X(58)" :y="Y(0.66)">Adam</text>
    <text :x="X(58)" :y="Y(-0.62)">AMSGrad</text>
  </svg>
</template>
