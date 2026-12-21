<script setup lang="ts">
import { useSlideContext } from '@slidev/client'
import { computed } from 'vue'

const { $frontmatter, $page, $nav } = useSlideContext()

const showDeckDetails = computed(() => !['cover', 'section', 'end'].includes($frontmatter.layout))
const pad = (n: number) => String(n).padStart(2, '0')
</script>

<template>
  <footer v-if="$frontmatter.speaker || showDeckDetails" class="mc-footer">
    <div class="mc-footer__left">
      <span v-if="$frontmatter.speaker">{{ $frontmatter.speaker }}</span>
      <template v-if="showDeckDetails">
        <span v-if="$frontmatter.speaker">·</span>
        <span v-if="$frontmatter.tag" class="mc-footer__chip">{{ $frontmatter.tag }}</span>
        <span>Optimizer Arena</span>
        <span>·</span>
        <span>Math of Computing</span>
      </template>
    </div>
    <div v-if="showDeckDetails">{{ pad($page) }} / {{ pad($nav.total) }}</div>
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
  font-size: var(--mc-type-note);
  color: var(--mc-muted);
}

.mc-footer__left {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.mc-footer__chip {
  padding: 0.1rem 0.55rem;
  border-radius: 999px;
  background: var(--mc-gold-50);
  box-shadow: inset 0 0 0 1px var(--mc-gold-200);
}
</style>
