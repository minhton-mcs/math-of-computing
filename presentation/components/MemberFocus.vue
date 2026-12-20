<script setup lang="ts">
defineProps<{
  optimizer: string
  landscape: string
  anchors: string
}>()
</script>

<template>
  <div class="member-focus">
    <dl>
      <div>
        <dt>Optimizer</dt>
        <dd>{{ optimizer }}</dd>
      </div>
      <div>
        <dt>Landscape</dt>
        <dd>{{ landscape }}</dd>
      </div>
    </dl>
    <div class="member-question">
      <strong>{{ anchors }}</strong>
      <slot />
    </div>
  </div>
</template>
