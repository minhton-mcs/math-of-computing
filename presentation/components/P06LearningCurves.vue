<script setup lang="ts">
import results from '../../results/P06-experiment-seed-0.json'

const [{ configuration, metrics }] = results
const { iterations_per_optimizer: lastStep, loss_interval: interval, early_loss_steps: earlySteps } = configuration

// Every step up to early_loss_steps, then the saved checkpoints every loss_interval steps.
function curve(run: { losses: number[], early_losses: number[] }) {
  const early = run.early_losses.map((loss, step) => ({ step, loss }))
  const later = run.losses
    .map((loss, index) => ({ step: index * interval, loss }))
    .filter(point => point.step > earlySteps)
  return [...early, ...later]
}

const series = [
  { label: 'Adam, corrected', run: metrics.adam, color: '#2f7a57' },
  { label: 'Adam, raw', run: metrics.adam_uncorrected, color: '#a56519', dash: '7 4' },
  { label: 'AdaGrad', run: metrics.adagrad, color: '#335c96', dash: '2 4' },
  { label: 'AdamW', run: metrics.adamw, color: '#805581', dash: '10 4 2 4' },
].map(line => ({
  ...line,
  points: curve(line.run),
  firstRise: line.run.first_loss_increase !== null && line.run.first_loss_increase <= earlySteps
    ? line.run.first_loss_increase
    : null,
}))

const panels = [
  {
    title: 'Training cross-entropy',
    ticks: [0.62, 0.66, 0.70],
    scale: (loss: number) => loss,
    tickLabel: (value: number) => value.toFixed(2),
  },
  {
    title: 'Loss gap to exact minimum (log scale)',
    ticks: [-9, -7, -5, -3, -1],
    scale: (loss: number) => Math.log10(loss - configuration.minimum_loss),
    tickLabel: (value: number) => `1e${value}`,
  },
]

const plot = { left: 47, right: 455, top: 28, bottom: 108 }
const xTicks = [0, 1, 2, 5, 10, 20, 50, 100, lastStep]
// log(1 + t) step axis: the first few dozen steps get most of the width.
const x = (step: number) => plot.left + Math.log1p(step) / Math.log1p(lastStep) * (plot.right - plot.left)

function y(value: number, ticks: number[]) {
  const min = ticks[0]
  const max = ticks[ticks.length - 1]
  return plot.bottom - (value - min) / (max - min) * (plot.bottom - plot.top)
}
</script>

<template>
  <figure class="p06-curves">
    <figcaption>Learning curves · seed 0</figcaption>
    <div class="curve-legend">
      <span v-for="line in series" :key="line.label">
        <svg viewBox="0 0 25 10" aria-hidden="true">
          <line x1="0" x2="25" y1="5" y2="5" :stroke="line.color" :stroke-dasharray="line.dash" />
        </svg>
        {{ line.label }}
      </span>
      <span>
        <svg viewBox="0 0 25 10" aria-hidden="true"><circle cx="12.5" cy="5" r="4" class="rise-key" /></svg>
        First loss rise
      </span>
    </div>
    <svg
      v-for="panel in panels"
      :key="panel.title"
      viewBox="0 0 468 134"
      role="img"
      :aria-label="`${panel.title} over ${lastStep} full-batch steps for seed 0 on a logarithmic step axis, every step to ${earlySteps} and every ${interval} steps after. Raw Adam first raises the loss at step ${metrics.adam_uncorrected.first_loss_increase}, corrected Adam at step ${metrics.adam.first_loss_increase}. Both Adam variants finish closer to the minimum than AdaGrad and AdamW with weight decay 0.1.`"
    >
      <text :x="plot.left" y="17" class="panel-title">{{ panel.title }}</text>
      <g v-for="tick in panel.ticks" :key="tick">
        <line :x1="plot.left" :x2="plot.right" :y1="y(tick, panel.ticks)" :y2="y(tick, panel.ticks)" class="gridline" />
        <text :x="plot.left - 8" :y="y(tick, panel.ticks) + 5" text-anchor="end">{{ panel.tickLabel(tick) }}</text>
      </g>
      <line v-for="tick in xTicks" :key="`grid-${tick}`" :x1="x(tick)" :x2="x(tick)" :y1="plot.top" :y2="plot.bottom" class="gridline vertical" />
      <polyline
        v-for="line in series"
        :key="line.label"
        :points="line.points.map(point => `${x(point.step)},${y(panel.scale(point.loss), panel.ticks)}`).join(' ')"
        :stroke="line.color"
        :stroke-dasharray="line.dash"
        fill="none"
        stroke-linejoin="round"
        stroke-width="2.5"
      />
      <template v-for="line in series" :key="`${line.label}-rise`">
        <circle
          v-if="line.firstRise !== null"
          :cx="x(line.firstRise)"
          :cy="y(panel.scale(line.run.early_losses[line.firstRise]), panel.ticks)"
          r="4.5"
          :stroke="line.color"
          class="rise-marker"
        />
      </template>
      <text v-for="tick in xTicks" :key="tick" :x="x(tick)" y="127" text-anchor="middle">{{ tick }}</text>
    </svg>
    <div class="step-label">Training step (log scale)</div>
  </figure>
</template>

<style scoped>
.p06-curves {
  margin: 0;
  color: var(--mc-ink);
}

figcaption {
  color: var(--mc-green-900);
  font-weight: 700;
}

svg {
  display: block;
  width: 100%;
  overflow: visible;
}

.curve-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem 0.65rem;
  margin: 0.25rem 0;
  font-size: 15px;
}

.curve-legend span {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
}

.curve-legend svg {
  width: 25px;
  stroke-width: 2.5;
}

text {
  fill: var(--mc-muted);
  font-size: 15px;
}

.panel-title {
  fill: var(--mc-ink);
  font-size: var(--mc-type-note);
  font-weight: 700;
}

.gridline {
  stroke: var(--mc-green-200);
}

.gridline.vertical {
  stroke-dasharray: 2 4;
}

.rise-marker {
  fill: #fff;
  stroke-width: 2.5;
}

.rise-key {
  fill: #fff;
  stroke: var(--mc-ink);
  stroke-width: 1.5;
}

.step-label {
  margin-left: 8%;
  color: var(--mc-muted);
  font-size: 15px;
  text-align: center;
}
</style>
