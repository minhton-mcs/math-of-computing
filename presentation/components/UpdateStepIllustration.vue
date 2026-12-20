<script setup lang="ts">
// Background for the update slide: level sets of L(u, v) = u²/4 + v², and the
// iterates of gradient descent on that same quadratic, so every step length is real.
const W = 868
const H = 345
const cx = 210
const cy = 272
const phi = (-10 * Math.PI) / 180
const eta = 0.44 // u shrinks by 1 − 2η/4, v by 1 − 2η
const toXY = (u: number, v: number) => ({
  x: cx + u * Math.cos(phi) - v * Math.sin(phi),
  y: cy + u * Math.sin(phi) + v * Math.cos(phi),
})
const iterates: { x: number; y: number }[] = []
let u = 640
let v = -60
for (let i = 0; i < 12; i++) {
  iterates.push(toXY(u, v))
  u *= 1 - (2 * eta) / 4
  v *= 1 - 2 * eta
}
const k = 1 // highlighted step θ_t → θ_{t+1}
const from = iterates[k]
const to = iterates[k + 1]
const past = iterates.slice(0, k + 1)
const future = iterates.slice(k + 1)
const len = Math.hypot(to.x - from.x, to.y - from.y)
const dir = { x: (to.x - from.x) / len, y: (to.y - from.y) / len }
const nrm = { x: dir.y, y: -dir.x } // normal on the right of the travel direction
const off = 16
const tick = 5
const dimA = { x: from.x + nrm.x * off, y: from.y + nrm.y * off }
const dimB = { x: to.x + nrm.x * off, y: to.y + nrm.y * off }
const dirEnd = { x: from.x + dir.x * len * 0.55, y: from.y + dir.y * len * 0.55 }
const mid = { x: (dimA.x + dimB.x) / 2, y: (dimA.y + dimB.y) / 2 }
const f = (n: number) => n.toFixed(1)
const line = (pts: { x: number; y: number }[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${f(p.x)} ${f(p.y)}`).join(' ')
const tickPath = (p: { x: number; y: number }) =>
  `M${f(p.x - nrm.x * tick)} ${f(p.y - nrm.y * tick)} L${f(p.x + nrm.x * tick)} ${f(p.y + nrm.y * tick)}`
const levels = [24, 52, 84, 120, 160, 205] // ry; rx = 2 ry
</script>

<template>
  <svg
    class="update-stage-bg"
    :viewBox="`0 0 ${W} ${H}`"
    preserveAspectRatio="xMidYMid slice"
    role="img"
    aria-label="Gradient descent steps across loss contours. One step is highlighted: its direction p t answers where, and its length, set by eta t, answers how quickly."
  >
    <defs>
      <marker id="update-dir-arrow" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="9" refY="6" orient="auto">
        <path d="M0 0 L12 6 L0 12 Z" fill="var(--mc-gold-700)" />
      </marker>
    </defs>
    <g :transform="`translate(${cx} ${cy}) rotate(-10)`" fill="none" stroke="var(--mc-green-700)" stroke-width="1.1">
      <ellipse v-for="(ry, i) in levels" :key="ry" :rx="2 * ry" :ry="ry" :opacity="0.85 - i * 0.11" />
    </g>
    <circle :cx="cx" :cy="cy" r="3.5" fill="var(--mc-green-700)" />

    <!-- earlier and later iterates -->
    <path :d="line(past)" fill="none" stroke="var(--mc-gold-700)" stroke-width="2" stroke-linejoin="round" opacity="0.45" />
    <path :d="line(future)" fill="none" stroke="var(--mc-gold-700)" stroke-width="1.6" stroke-dasharray="3 4" opacity="0.45" />
    <circle :cx="past[0].x" :cy="past[0].y" r="4.5" fill="var(--mc-green-50)" stroke="var(--mc-gold-700)" stroke-width="2" opacity="0.6" />
    <circle v-for="p in past.slice(1, -1)" :key="`p${p.x}`" :cx="p.x" :cy="p.y" r="3.2" fill="var(--mc-gold-700)" opacity="0.5" />
    <circle v-for="p in future.slice(1)" :key="`f${p.x}`" :cx="p.x" :cy="p.y" r="2.6" fill="var(--mc-gold-700)" opacity="0.45" />

    <!-- the highlighted step θ_t → θ_{t+1} -->
    <path :d="line([from, to])" stroke="var(--mc-step-700)" stroke-width="1.6" stroke-dasharray="4 3" />
    <path :d="line([from, dirEnd])" stroke="var(--mc-gold-700)" stroke-width="3.2" marker-end="url(#update-dir-arrow)" />
    <g stroke="var(--mc-step-700)" stroke-width="1.6">
      <path :d="line([dimA, dimB])" />
      <path :d="tickPath(dimA)" />
      <path :d="tickPath(dimB)" />
    </g>
    <circle :cx="from.x" :cy="from.y" r="5.5" fill="var(--mc-green-900)" />
    <circle :cx="to.x" :cy="to.y" r="5.5" fill="var(--mc-green-900)" />

    <g fill="var(--mc-ink)" class="svg-math halo">
      <text :x="cx" :y="cy + 26" text-anchor="middle" fill="var(--mc-green-900)">
        <tspan class="label">minimum loss</tspan>
      </text>
      <text :x="from.x + 10" :y="from.y + 24" fill="var(--mc-green-900)">
        <tspan class="m">θ</tspan><tspan class="m sub" dy="4">t</tspan>
      </text>
      <text :x="to.x - 10" :y="to.y - 12" text-anchor="end" fill="var(--mc-green-900)">
        <tspan class="m">θ</tspan><tspan class="m sub" dy="4">t</tspan><tspan class="r sub">+1</tspan>
      </text>
      <text :x="from.x - 8" :y="from.y - 18" text-anchor="end" fill="var(--mc-gold-700)">
        <tspan class="m">p</tspan><tspan class="m sub" dx="2" dy="5">t</tspan><tspan class="label" dy="-5">: where?</tspan>
      </text>
      <text :x="mid.x" :y="mid.y + 30" text-anchor="middle" fill="var(--mc-step-700)">
        <tspan class="m">η</tspan><tspan class="m sub" dx="2" dy="5">t</tspan><tspan class="label" dy="-5">: how quickly?</tspan>
      </text>
    </g>
  </svg>
</template>
