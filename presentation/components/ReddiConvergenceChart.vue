<script setup lang="ts">
// P11 seed 0 iterate trajectories x_t for steps t = 0..120 (40 complete 3-step cycles)
// from results/p11-experiment-seed-0.json: C = 8.733, alpha = 0.604, beta1 = 0,
// beta2 = 1 / (1 + C^2), eps = 1e-8, x_1 = +1.0 on F = [-1, 1] with true optimum x* = -1.
// Bias-corrected Adam (WP B) rebounds to +1 on every cycle; original Reddi AMSGrad (WP C)
// reaches -1 by step 37 and stays at -0.996 through step 993.
const adam = [
  1.0, 0.396, 0.701, 1.0, 0.696, 0.889, 1.0, 0.77, 0.923, 1.0, 0.808, 0.938, 1.0, 0.831, 0.947,
  1.0, 0.848, 0.953, 1.0, 0.861, 0.957, 1.0, 0.87, 0.96, 1.0, 0.878, 0.963, 1.0, 0.885, 0.965,
  1.0, 0.891, 0.967, 1.0, 0.896, 0.969, 1.0, 0.9, 0.97, 1.0, 0.904, 0.971, 1.0, 0.907, 0.972,
  1.0, 0.91, 0.973, 1.0, 0.913, 0.974, 1.0, 0.916, 0.975, 1.0, 0.918, 0.976, 1.0, 0.92, 0.976,
  1.0, 0.922, 0.977, 1.0, 0.924, 0.978, 1.0, 0.926, 0.978, 1.0, 0.927, 0.979, 1.0, 0.929, 0.979,
  1.0, 0.93, 0.979, 1.0, 0.932, 0.98, 1.0, 0.933, 0.98, 1.0, 0.934, 0.981, 1.0, 0.935, 0.981,
  1.0, 0.936, 0.981, 1.0, 0.937, 0.982, 1.0, 0.938, 0.982, 1.0, 0.939, 0.982, 1.0, 0.94, 0.982,
  1.0, 0.941, 0.983, 1.0, 0.942, 0.983, 1.0, 0.943, 0.983, 1.0, 0.943, 0.983, 1.0, 0.944, 0.984,
  1.0,
]

const ams = [
  1.0, 0.392, 0.441, 0.482, 0.178, 0.209, 0.237, 0.007, 0.032, 0.055, -0.137, -0.116, -0.096,
  -0.265, -0.246, -0.228, -0.38, -0.363, -0.347, -0.486, -0.471, -0.455, -0.585, -0.57, -0.556,
  -0.678, -0.664, -0.651, -0.766, -0.753, -0.74, -0.849, -0.837, -0.825, -0.929, -0.917, -0.906,
  -1.0, -0.989, -0.978, -1.0, -0.989, -0.978, -1.0, -0.99, -0.979, -1.0, -0.99, -0.98, -1.0,
  -0.99, -0.98, -1.0, -0.99, -0.981, -1.0, -0.991, -0.981, -1.0, -0.991, -0.982, -1.0, -0.991,
  -0.982, -1.0, -0.991, -0.983, -1.0, -0.992, -0.983, -1.0, -0.992, -0.984, -1.0, -0.992, -0.984,
  -1.0, -0.992, -0.984, -1.0, -0.992, -0.984, -1.0, -0.992, -0.985, -1.0, -0.992, -0.985, -1.0,
  -0.993, -0.985, -1.0, -0.993, -0.986, -1.0, -0.993, -0.986, -1.0, -0.993, -0.986, -1.0, -0.993,
  -0.986, -1.0, -0.993, -0.986, -1.0, -0.993, -0.987, -1.0, -0.993, -0.987, -1.0, -0.993, -0.987,
  -1.0, -0.994, -0.987, -1.0, -0.994, -0.987,
]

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
const X = (step: number) => L + (step / 120) * pw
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
    aria-label="Iterate x_t over the first 120 steps (40 cycles) of Reddi’s sequence, seed 0. Bias-corrected Adam dips briefly on each spike and immediately rebounds to the worst boundary x = +1. AMSGrad moves steadily downward, hitting the true optimum x* = -1 at step 37 and staying near -1."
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
      <path :d="path(adam)" class="eos-gd" />
      <path :d="path(ams)" class="eos-rms" />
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
