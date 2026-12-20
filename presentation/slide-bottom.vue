<script setup lang="ts">
import { useSlideContext } from '@slidev/client'
import { computed } from 'vue'

const { $frontmatter, $page, $nav } = useSlideContext()

const hidden = computed(() => ['cover', 'section', 'end'].includes($frontmatter.layout))
const label = computed(() => $frontmatter.tag ?? ($frontmatter.speaker ? `Speaker ${$frontmatter.speaker}` : null))
const pad = (n: number) => String(n).padStart(2, '0')
</script>

<template>
  <footer v-if="!hidden" class="mc-footer">
    <div class="mc-footer__left">
      <span v-if="label" class="mc-footer__chip" :class="{ 'is-tag': $frontmatter.tag }">{{ label }}</span>
      <span class="mc-footer__title">Optimizer Arena</span>
      <span class="mc-footer__sep">·</span>
      <span>Math of Computing</span>
    </div>
    <div class="mc-footer__page">
      <strong>{{ pad($page) }}</strong>
      <span> / {{ pad($nav.total) }}</span>
    </div>
  </footer>
</template>

<style scoped>
.mc-footer {
  position: absolute;
  left: 3.5rem;
  right: 3.5rem;
  bottom: 1.1rem;
  z-index: 10;
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-family: var(--mc-sans);
  font-size: 0.7rem;
  color: var(--mc-muted);
  letter-spacing: 0.02em;
}

.mc-footer__left {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.mc-footer__chip {
  padding: 0.1rem 0.55rem;
  border-radius: 999px;
  background: var(--mc-green-100);
  color: var(--mc-green-800);
  font-weight: 600;
  letter-spacing: 0.04em;
}

.mc-footer__chip.is-tag {
  background: var(--mc-orange-50);
  color: var(--mc-orange-700);
  box-shadow: inset 0 0 0 1px var(--mc-orange-200);
}

.mc-footer__title {
  color: var(--mc-green-700);
  font-weight: 600;
}

.mc-footer__sep {
  color: var(--mc-orange-500);
}

.mc-footer__page strong {
  color: var(--mc-orange-600);
  font-weight: 700;
}
</style>
