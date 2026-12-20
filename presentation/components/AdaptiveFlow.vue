<script setup lang="ts">
import { computed } from 'vue'

// Branches of the optimizer map. Names, improvements and arrow labels match OptimizerMap.vue.
type Stage = 'adagrad' | 'adam' | 'adamw' | 'full'
const props = withDefaults(defineProps<{ stage?: Stage }>(), { stage: 'full' })

const H = 54
const node = {
  gd: { name: 'Gradient Descent', improvement: 'Use the full gradient', style: 'baseline' },
  momentum: { name: 'Momentum', improvement: 'Carry past directions', style: 'momentum' },
  adagrad: { name: 'AdaGrad', improvement: 'Scale each coordinate', style: 'adaptive' },
  adam: { name: 'Adam', improvement: 'Momentum and scaling', style: 'baseline' },
  adamw: { name: 'AdamW', improvement: 'Decouple weight decay', style: 'regularization' },
}

const at = (key: keyof typeof node, x: number, y: number, width = 236) => ({ ...node[key], x, y, width })
// A vertical arrow from one box to the box below, labelled to its right.
const down = (label: string, x: number, from: number, to: number) => ({
  label, path: `M${x} ${from} V${to}`, x: x + 14, y: (from + to) / 2, anchor: 'start', marker: true,
})

const layouts = {
  adagrad: {
    width: 360, height: 206,
    methods: [at('gd', 40, 0), at('adagrad', 40, 150)],
    edges: [down('Uneven coordinate scales', 80, H, 150)],
  },
  adam: {
    width: 400, height: 246,
    methods: [at('adagrad', 0, 0, 190), at('momentum', 210, 0, 190), at('adam', 105, 190, 190)],
    edges: [
      { label: 'No momentum', path: `M155 ${H} V140 H200 V190`, x: 145, y: 100, anchor: 'end', marker: true },
      { label: 'One step size', path: `M245 ${H} V140 H200`, x: 255, y: 100, anchor: 'start', marker: false },
    ],
  },
  adamw: {
    width: 360, height: 206,
    methods: [at('adam', 40, 0), at('adamw', 40, 150)],
    edges: [down('L2 penalty gets rescaled', 80, H, 150)],
  },
  full: {
    width: 330, height: 374,
    methods: [at('gd', 20, 0), at('adagrad', 20, 106), at('adam', 20, 212), at('adamw', 20, 318)],
    edges: [
      down('Uneven coordinate scales', 60, H, 106),
      down('Shrinking steps, no momentum', 60, 106 + H, 212),
      down('L2 penalty gets rescaled', 60, 212 + H, 318),
    ],
  },
}

const layout = computed(() => layouts[props.stage])
const markerId = computed(() => `adaptive-flow-arrow-${props.stage}`)
</script>

<template>
  <svg
    class="adaptive-flow optimizer-map"
    :style="{ width: `${layout.width}px` }"
    :viewBox="`0 0 ${layout.width} ${layout.height}`"
    role="img"
    :aria-label="`Optimizer flow: ${layout.edges.map(edge => edge.label).join(', ')}.`"
  >
    <defs>
      <marker :id="markerId" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
        <path d="M0 0 L7 3.5 L0 7 Z" fill="#507566" />
      </marker>
    </defs>
    <g class="optimizer-map-edges">
      <path
        v-for="edge in layout.edges"
        :key="edge.path"
        :d="edge.path"
        :marker-end="edge.marker ? `url(#${markerId})` : undefined"
      />
    </g>
    <text
      v-for="edge in layout.edges"
      :key="edge.label"
      :x="edge.x"
      :y="edge.y"
      :style="{ textAnchor: edge.anchor }"
      class="optimizer-map-label adaptive-flow-label"
    >
      {{ edge.label }}
    </text>
    <g v-for="method in layout.methods" :key="method.name" :class="method.style" class="optimizer-map-node">
      <rect :x="method.x" :y="method.y + 1" :width="method.width" :height="H" rx="9" />
      <text :x="method.x + method.width / 2" :y="method.y + 18" class="optimizer-map-name">{{ method.name }}</text>
      <text :x="method.x + method.width / 2" :y="method.y + 40" class="optimizer-map-improvement">{{ method.improvement }}</text>
    </g>
  </svg>
</template>
