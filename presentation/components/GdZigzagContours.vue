<script setup lang="ts">
// P01: GD on f(x) = ½ xᵀHx, H = diag(1, 20), step η* = 2/(μ + L) = 2/21, start (1, 0.2).
// Each step multiplies the flat coordinate by +19/21 and the steep coordinate by −19/21.
const eta = 2 / 21
const steps = 24
const pts = Array.from({ length: steps + 1 }, (_, k) => [(1 - eta) ** k, 0.2 * (1 - 20 * eta) ** k])

const W = 500
const H = 300
const L = 54
const R = 12
const T = 12
const B = 46
const pw = W - L - R
const ph = H - T - B
const xMin = -1.25
const xMax = 1.25
const yMin = -0.3
const yMax = 0.3
const X = (x: number) => L + ((x - xMin) / (xMax - xMin)) * pw
const Y = (y: number) => T + (1 - (y - yMin) / (yMax - yMin)) * ph
const f = (n: number) => n.toFixed(1)
const sx = pw / (xMax - xMin)
const sy = ph / (yMax - yMin)
const path = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${f(X(x))} ${f(Y(y))}`).join(' ')

// Contours x² + 20y² = c drawn as ellipses.
const levels = [0.04, 0.16, 0.36, 0.64, 1.0, 1.44, 1.96]
const ellipses = levels.map((c) => ({ rx: Math.sqrt(c) * sx, ry: Math.sqrt(c / 20) * sy }))
const xTicks = [-1, -0.5, 0, 0.5, 1]
const yTicks = [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]
</script>

<template>
  <svg
    class="eos-chart"
    :viewBox="`0 0 ${W} ${H}`"
    role="img"
    aria-label="Gradient descent with step 2/21 on the quadratic with curvatures 1 and 20, starting at (1, 0.2). The path zigzags across the steep direction while it moves steadily along the flat direction toward the minimum at the origin."
  >
    <defs>
      <clipPath id="gd-zigzag-plot"><rect :x="L" :y="T" :width="pw" :height="ph" /></clipPath>
    </defs>
    <g clip-path="url(#gd-zigzag-plot)" fill="none">
      <ellipse v-for="(e, i) in ellipses" :key="i" :cx="X(0)" :cy="Y(0)" :rx="e.rx" :ry="e.ry" class="quad-contour" />
      <path :d="path" class="quad-path" stroke-linejoin="round" />
      <circle v-for="([x, y], i) in pts" :key="`p${i}`" :cx="X(x)" :cy="Y(y)" r="2.6" class="quad-point" />
      <circle :cx="X(0)" :cy="Y(0)" r="5" class="quad-min" />
    </g>

    <line :x1="L" :x2="L + pw" :y1="T + ph" :y2="T + ph" class="eos-axis" />
    <line :x1="L" :x2="L" :y1="T" :y2="T + ph" class="eos-axis" />
    <text v-for="t in xTicks" :key="`x${t}`" :x="X(t)" :y="T + ph + 20" text-anchor="middle">{{ t }}</text>
    <text :x="L + pw / 2" :y="H - 4" text-anchor="middle" class="eos-muted">flat direction (λ = 1)</text>
    <text v-for="t in yTicks" :key="`y${t}`" :x="L - 8" :y="Y(t) + 6" text-anchor="end">{{ t }}</text>
    <text :transform="`translate(12 ${T + ph / 2}) rotate(-90)`" text-anchor="middle" class="eos-muted">steep direction (λ = 20)</text>

    <text :x="X(1)" :y="Y(0.2) - 12" text-anchor="middle">Start</text>
    <text :x="X(-0.07)" :y="Y(0) + 6" text-anchor="end">Minimum</text>
  </svg>
</template>
