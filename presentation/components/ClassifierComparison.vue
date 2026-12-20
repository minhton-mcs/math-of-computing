<script setup lang="ts">
const classZero = [
  [-0.83, -0.40], [-0.72, -0.70], [-0.62, 0.30], [-0.51, -0.10],
  [-0.42, -0.52], [-0.31, -0.25], [-0.17, -0.72], [-0.02, -0.39],
  [0.23, -0.42], [-0.27, 0.12], [-0.69, 0.04], [0.18, -0.08],
]

const classOne = [
  [0.80, 0.18], [0.71, 0.56], [0.62, -0.27], [0.51, 0.02],
  [0.42, 0.43], [0.31, 0.63], [0.16, 0.80], [0.02, 0.40],
  [-0.24, 0.54], [0.24, -0.02], [0.68, 0.76], [-0.32, 0.19],
]

const width = 430
const height = 265
const plotX = (x: number) => (x + 1) * width / 2
const plotY = (y: number) => (1 - y) * height / 2

// The fitted parameters come from 80 full-batch GD steps at eta = 0.5.
const initial = [0.22, -0.65, 0.01]
const fitted = [2.772486, 2.440310, -0.063140]

function boundaryAt([weightX, weightY, intercept]: number[]) {
  return {
    leftY: plotY((weightX - intercept) / weightY),
    rightY: plotY((-weightX - intercept) / weightY),
  }
}

const before = boundaryAt(initial)
const after = boundaryAt(fitted)
const classOneRegion = [[0, after.leftY], [width, after.rightY], [width, 0], [0, 0]].join(' ')
</script>

<template>
  <figure class="classifier-comparison">
    <figcaption>Binary classifier</figcaption>
    <svg
      :viewBox="[0, 0, width, height].join(' ')"
      role="img"
      aria-label="Two decision boundaries on the same 24 labeled examples. Circles are class 0 and squares are class 1. The dashed line shows the boundary before training. The solid line shows the boundary after training and separates the green class 0 region from the orange class 1 region."
    >
      <rect :width="width" :height="height" fill="#e1eee7" />
      <polygon :points="classOneRegion" fill="#fae8ce" />
      <line x1="0" :y1="before.leftY" :x2="width" :y2="before.rightY" class="classifier-boundary classifier-before" />
      <line x1="0" :y1="after.leftY" :x2="width" :y2="after.rightY" class="classifier-boundary" />
      <g class="classifier-zero">
        <circle v-for="[x, y] in classZero" :key="x" :cx="plotX(x)" :cy="plotY(y)" r="6" />
      </g>
      <g class="classifier-one">
        <rect v-for="[x, y] in classOne" :key="x" :x="plotX(x) - 5.6" :y="plotY(y) - 5.6" width="11.2" height="11.2" rx="2.2" />
      </g>
    </svg>
    <div class="classifier-legend">
      <span><i class="legend-before" aria-hidden="true"></i>Before training</span>
      <span><i aria-hidden="true"></i>After training</span>
    </div>
  </figure>
</template>
