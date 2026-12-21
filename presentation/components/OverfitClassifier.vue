<script setup lang="ts">
const classZero = [[30, 145], [61, 162], [93, 136], [115, 181], [184, 184], [211, 127], [250, 151], [298, 130], [324, 171]]
const classOne = [[38, 65], [74, 79], [108, 57], [151, 155], [173, 68], [217, 48], [256, 54], [298, 29], [329, 46]]
const boundary = 'M0 114 C56 128 76 105 108 108 S122 173 151 174 S167 99 198 85 S257 98 278 71 S327 67 350 59'
</script>

<template>
  <figure class="overfit-classifier">
    <figcaption>Overfit binary classifier</figcaption>
    <svg viewBox="0 0 350 200" role="img" aria-label="A flexible decision boundary correctly separates every training circle and square. The marked test point is a true class 0 circle in a narrow class 1 region and is predicted as class 1.">
      <rect width="350" height="200" fill="#e1eee7" />
      <path :d="`${boundary} V0 H0 Z`" fill="#fae8ce" />
      <path :d="boundary" fill="none" stroke="var(--mc-ink)" stroke-width="2.5" />
      <g fill="var(--mc-green-700)">
        <circle v-for="[x, y] in classZero" :key="x" :cx="x" :cy="y" r="5" />
      </g>
      <g fill="#a56519">
        <rect v-for="[x, y] in classOne" :key="x" :x="x - 5" :y="y - 5" width="10" height="10" rx="1.5" />
      </g>
      <path d="M150 115 L133 99 H97" fill="none" stroke="var(--mc-ink)" stroke-width="1.5" />
      <circle cx="153" cy="123" r="7" fill="#fdfcf6" stroke="var(--mc-green-900)" stroke-width="3" />
      <text x="89" y="103" text-anchor="end">Test sample</text>
    </svg>
    <div class="overfit-labels">
      <span><i class="class-zero" />Class 0</span>
      <span><i class="class-one" />Class 1</span>
    </div>
    <p><strong>True class 0</strong> → predicted class 1</p>
  </figure>
</template>

<style scoped>
.overfit-classifier {
  margin: 0;
}

figcaption {
  margin-bottom: 0.4rem;
  color: var(--mc-green-900);
  font-weight: 700;
}

svg {
  display: block;
  width: 100%;
  border-radius: 10px;
}

text {
  fill: var(--mc-ink);
  font-size: 14px;
  font-weight: 700;
}

.overfit-labels {
  display: flex;
  gap: 1.1rem;
  margin-top: 0.55rem;
  font-size: var(--mc-type-note);
}

.overfit-labels i {
  display: inline-block;
  width: 10px;
  height: 10px;
  margin-right: 0.3rem;
}

.class-zero {
  border-radius: 50%;
  background: var(--mc-green-700);
}

.class-one {
  border-radius: 1.5px;
  background: #a56519;
}

p {
  font-size: var(--mc-type-note);
}
</style>
