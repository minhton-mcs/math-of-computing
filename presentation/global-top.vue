<script setup lang="ts">
import { sharedState, useNav } from '@slidev/client'
import { computed, onBeforeUnmount, ref } from 'vue'

// Shares Slidev's own timer state, so this watch, the presenter-view timer
// and every open window show the same elapsed time.
const { isPrintMode } = useNav()

const now = ref(Date.now())
const tick = setInterval(() => (now.value = Date.now()), 250)
onBeforeUnmount(() => clearInterval(tick))

const state = computed(() => sharedState.timer)
const status = computed(() => state.value?.status ?? 'stopped')

const elapsed = computed(() => {
  const t = state.value
  if (!t || t.status === 'stopped' || !t.startedAt) return 0
  if (t.status === 'paused') return t.pausedAt - t.startedAt
  return now.value - t.startedAt
})

const label = computed(() => {
  const total = Math.max(0, Math.floor(elapsed.value / 1000))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = String(total % 60).padStart(2, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`
})

function toggle() {
  const t = sharedState.timer
  const at = Date.now()
  if (t.status === 'running') {
    sharedState.timer = { ...t, status: 'paused', pausedAt: at }
  } else if (t.status === 'paused') {
    sharedState.timer = { ...t, status: 'running', startedAt: at - (t.pausedAt - t.startedAt) }
  } else {
    sharedState.timer = { ...t, status: 'running', startedAt: at, pausedAt: 0 }
  }
  now.value = at
}

function reset() {
  sharedState.timer = { status: 'stopped', slides: {}, startedAt: 0, pausedAt: 0 }
}
</script>

<template>
  <div
    v-if="!isPrintMode"
    class="mc-watch"
    :class="`mc-watch--${status}`"
    @mousedown.prevent
    @click.stop
    @dblclick.stop
  >
    <button
      tabindex="-1"
      type="button"
      class="mc-watch__time"
      :title="status === 'running' ? 'Pause the watch' : 'Start the watch'"
      @click="toggle"
    >
      <svg class="mc-watch__icon" viewBox="0 0 16 16" aria-hidden="true">
        <path v-if="status === 'running'" d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor" />
        <path v-else d="M5 3l8 5-8 5z" fill="currentColor" />
      </svg>
      <span class="mc-watch__digits">{{ label }}</span>
    </button>
    <button type="button" tabindex="-1" class="mc-watch__reset" title="Reset the watch" @click="reset">
      <svg class="mc-watch__icon" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M3.5 8a4.5 4.5 0 1 0 1.4-3.3" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" />
        <path d="M3 2.5v3.2h3.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
    </button>
  </div>
</template>

<style scoped>
.mc-watch {
  position: absolute;
  top: 0.75rem;
  right: 0.75rem;
  z-index: 100;
  display: flex;
  align-items: center;
  border-radius: 999px;
  background: rgb(253 252 246 / 0.85);
  box-shadow: inset 0 0 0 1px var(--mc-green-200);
  font-family: var(--mc-sans);
  font-size: 14px;
  color: var(--mc-muted);
  opacity: 0.55;
  transition: opacity 0.2s;
  user-select: none;
}

.mc-watch:hover,
.mc-watch--running,
.mc-watch--paused {
  opacity: 1;
}

.mc-watch--running {
  color: var(--mc-green-800);
  box-shadow: inset 0 0 0 1px var(--mc-green-500);
}

.mc-watch--paused {
  color: var(--mc-gold-700);
  box-shadow: inset 0 0 0 1px var(--mc-gold-500);
}

.mc-watch button {
  display: flex;
  align-items: center;
  border: 0;
  background: none;
  color: inherit;
  cursor: pointer;
}

.mc-watch__time {
  gap: 0.35rem;
  padding: 0.2rem 0.3rem 0.2rem 0.6rem;
}

.mc-watch__icon {
  width: 12px;
  height: 12px;
}

.mc-watch__digits {
  min-width: 2.6em;
  font-family: var(--mc-mono);
  font-variant-numeric: tabular-nums;
  text-align: left;
}

.mc-watch__reset {
  padding: 0.2rem 0.6rem 0.2rem 0.35rem;
  opacity: 0.7;
}

.mc-watch__reset:hover {
  opacity: 1;
}
</style>
