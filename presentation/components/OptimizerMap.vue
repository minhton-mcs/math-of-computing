<script setup lang="ts">
const methods = [
  { name: 'Gradient Descent', improvement: 'Use the full gradient', x: 332, y: 4, width: 204, style: 'baseline' },
  { name: 'SGD', improvement: 'Sample a mini-batch', x: 676, y: 4, width: 168, style: 'baseline' },
  { name: 'Momentum', improvement: 'Carry past directions', x: 24, y: 100, width: 210, style: 'momentum' },
  { name: 'AdaGrad', improvement: 'Scale each coordinate', x: 634, y: 100, width: 210, style: 'adaptive' },
  { name: 'Nesterov', improvement: 'Look-ahead gradient', x: 24, y: 200, width: 210, style: 'momentum' },
  { name: 'RMSProp', improvement: 'Average gradient squares', x: 634, y: 200, width: 210, style: 'adaptive' },
  { name: 'Adam', improvement: 'Momentum and scaling', x: 332, y: 263, width: 204, style: 'baseline' },
  { name: 'AMSGrad', improvement: 'Max second moment', x: 24, y: 365, width: 210, style: 'adaptive' },
  { name: 'AdamW', improvement: 'Decouple weight decay', x: 634, y: 365, width: 210, style: 'regularization' },
]

const transitions = [
  { path: 'M536 29 H676', x: 606, y: 20, label: 'Full-data cost' },
  { path: 'M390 54 V74 H129 V100', x: 257, y: 66, label: 'Zigzags in narrow valleys' },
  { path: 'M478 54 V74 H739 V100', x: 609, y: 66, label: 'Uneven coordinate scales' },
  { path: 'M129 150 V200', x: 197, y: 179, label: 'No look-ahead' },
  { path: 'M739 150 V200', x: 655, y: 179, label: 'Shrinking steps' },
  { path: 'M234 125 H354 V263', x: 294, y: 116, label: 'One step size' },
  { path: 'M634 225 H514 V263', x: 568, y: 216, label: 'No momentum' },
  { path: 'M390 313 V339 H129 V365', x: 259, y: 331, label: 'Step sizes can rebound' },
  { path: 'M478 313 V339 H739 V365', x: 609, y: 331, label: 'L2 penalty gets rescaled' },
]
</script>

<template>
  <svg
    class="optimizer-map"
    viewBox="0 0 868 420"
    role="img"
    aria-label="Optimizer mindmap. Each arrow names a limitation, and its destination box shows the change to the update rule."
  >
    <defs>
      <marker id="optimizer-map-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
        <path d="M0 0 L7 3.5 L0 7 Z" fill="#507566" />
      </marker>
    </defs>
    <g class="optimizer-map-edges">
      <path v-for="edge in transitions" :key="edge.path" :d="edge.path" marker-end="url(#optimizer-map-arrow)" />
    </g>
    <text v-for="edge in transitions" :key="edge.label" :x="edge.x" :y="edge.y" class="optimizer-map-label">
      {{ edge.label }}
    </text>
    <g v-for="method in methods" :key="method.name" :class="method.style" class="optimizer-map-node">
      <rect :x="method.x" :y="method.y" :width="method.width" height="50" rx="9" />
      <text :x="method.x + method.width / 2" :y="method.y + 15" class="optimizer-map-name">{{ method.name }}</text>
      <text :x="method.x + method.width / 2" :y="method.y + 36" class="optimizer-map-improvement">{{ method.improvement }}</text>
    </g>
  </svg>
</template>
