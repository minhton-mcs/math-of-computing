<script setup lang="ts">
// P02 seed 0: GD with η = 2/(μ + L) and Polyak heavy-ball with optimal η, β on H = diag(1, 100),
// same initial iterate, zero initial velocity, 80 updates. Losses from
// results/PACKAGE_A_EXPERIMENTS_LOCAL.json, rounded to 4 significant digits.
const gd = [0.8805, 0.846, 0.8128, 0.7809, 0.7503, 0.7209, 0.6926, 0.6655, 0.6394, 0.6143, 0.5902, 0.5671, 0.5448, 0.5235, 0.5029, 0.4832, 0.4643, 0.4461, 0.4286, 0.4118, 0.3956, 0.3801, 0.3652, 0.3509, 0.3371, 0.3239, 0.3112, 0.299, 0.2873, 0.276, 0.2652, 0.2548, 0.2448, 0.2352, 0.226, 0.2171, 0.2086, 0.2004, 0.1926, 0.185, 0.1778, 0.1708, 0.1641, 0.1577, 0.1515, 0.1455, 0.1398, 0.1343, 0.1291, 0.124, 0.1192, 0.1145, 0.11, 0.1057, 0.1015, 0.09755, 0.09373, 0.09005, 0.08652, 0.08313, 0.07987, 0.07674, 0.07373, 0.07084, 0.06806, 0.06539, 0.06283, 0.06036, 0.058, 0.05572, 0.05354, 0.05144, 0.04942, 0.04748, 0.04562, 0.04383, 0.04211, 0.04046, 0.03888, 0.03735, 0.03589]
const hb = [0.8805, 4.647, 8.412, 10.91, 12, 11.95, 11.14, 9.908, 8.506, 7.104, 5.803, 4.656, 3.68, 2.872, 2.217, 1.695, 1.285, 0.9674, 0.7235, 0.5379, 0.3979, 0.2929, 0.2147, 0.1568, 0.114, 0.08268, 0.05977, 0.04308, 0.03097, 0.02221, 0.01589, 0.01135, 0.008084, 0.005749, 0.004081, 0.002893, 0.002047, 0.001446, 0.00102, 0.000719, 0.0005059, 0.0003556, 0.0002496, 0.0001751, 0.0001226, 8.582e-05, 6e-05, 4.191e-05, 2.925e-05, 2.039e-05, 1.421e-05, 9.892e-06, 6.881e-06, 4.783e-06, 3.323e-06, 2.307e-06, 1.6e-06, 1.109e-06, 7.687e-07, 5.323e-07, 3.684e-07, 2.548e-07, 1.762e-07, 1.217e-07, 8.408e-08, 5.804e-08, 4.005e-08, 2.762e-08, 1.904e-08, 1.312e-08, 9.039e-09, 6.223e-09, 4.283e-09, 2.947e-09, 2.027e-09, 1.393e-09, 9.576e-10, 6.579e-10, 4.518e-10, 3.102e-10, 2.129e-10]

const W = 500
const H = 300
const L = 62
const R = 12
const T = 12
const B = 46
const pw = W - L - R
const ph = H - T - B
const logMin = -10.5
const logMax = 1.5
const X = (k: number) => L + 10 + (k / 80) * (pw - 20)
const Y = (v: number) => T + (1 - (Math.log10(v) - logMin) / (logMax - logMin)) * ph
const f = (n: number) => n.toFixed(1)
const path = (values: number[]) => values.map((v, k) => `${k ? 'L' : 'M'}${f(X(k))} ${f(Y(v))}`).join(' ')
const xTicks = [0, 10, 20, 30, 40, 50, 60, 70, 80]
const yExps = [-10, -8, -6, -4, -2, 0]
const peak = Math.max(...hb)
</script>

<template>
  <svg
    class="eos-chart"
    :viewBox="`0 0 ${W} ${H}`"
    role="img"
    :aria-label="`Loss on a log scale over 80 steps for seed 0. GD falls slowly from 0.88 to 0.036. Heavy-ball rises from 0.88 to ${peak.toFixed(1)} by step 4, crosses below GD near step 20, and falls to 2.1 × 10⁻¹⁰.`"
  >
    <line v-for="e in yExps" :key="`g${e}`" :x1="L" :x2="L + pw" :y1="Y(10 ** e)" :y2="Y(10 ** e)" class="eos-grid" />
    <g fill="none" stroke-linejoin="round">
      <path :d="path(gd)" class="quad-gd-line" />
      <path :d="path(hb)" class="quad-hb-line" />
    </g>

    <line :x1="L" :x2="L + pw" :y1="T + ph" :y2="T + ph" class="eos-axis" />
    <line :x1="L" :x2="L" :y1="T" :y2="T + ph" class="eos-axis" />
    <text v-for="t in xTicks" :key="`x${t}`" :x="X(t)" :y="T + ph + 20" text-anchor="middle">{{ t }}</text>
    <text :x="L + pw / 2" :y="H - 4" text-anchor="middle" class="eos-muted">iteration</text>
    <text v-for="e in yExps" :key="`y${e}`" :x="L - 8" :y="Y(10 ** e) + 6" text-anchor="end">10<tspan dy="-8" style="font-size: 12px">{{ e }}</tspan></text>
    <text :transform="`translate(12 ${T + ph / 2}) rotate(-90)`" text-anchor="middle" class="eos-muted">loss (log scale)</text>

    <text :x="X(80)" :y="Y(gd[80]) - 10" text-anchor="end">GD</text>
    <text :x="X(22)" :y="Y(1e-6)">Heavy-ball</text>
    <text :x="X(5) + 8" :y="Y(peak) - 2">peak {{ peak.toFixed(1) }}</text>
  </svg>
</template>
