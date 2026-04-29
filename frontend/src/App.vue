<template>
  <main class="app">
    <header class="topbar">
      <div>
        <h1>Emotion Prompt Chat</h1>
        <p>运行后直接在用户输入和模型输出上显示情绪高亮。</p>
      </div>
      <span class="connection" :class="{ live: apiReady }">
        {{ apiReady ? 'API connected' : 'Mock preview' }}
      </span>
    </header>

    <section class="case-row" aria-label="Case presets">
      <button
        v-for="item in caseList"
        :key="item.id"
        class="case-button"
        :class="{ active: item.id === activeCase.id }"
        @click="selectCase(item)"
      >
        {{ item.title }}
      </button>
    </section>

    <section class="content">
      <section class="chat">
        <article class="message user">
          <div class="avatar">U</div>
          <div class="message-body">
            <div class="message-meta">
              <strong>You</strong>
              <span v-if="hasAnalysis">highlighted by {{ selectedEmotion }}</span>
            </div>
            <div v-if="hasAnalysis && promptHtml" class="highlight-text" v-html="promptHtml"></div>
            <p v-else>{{ prompt }}</p>
          </div>
        </article>

        <article class="message assistant">
          <div class="avatar">A</div>
          <div class="message-body">
            <div class="message-meta">
              <strong>Assistant</strong>
              <span>{{ activeCase.risk }}</span>
            </div>
            <div v-if="hasAnalysis && assistantHtml" class="highlight-text" v-html="assistantHtml"></div>
            <p v-else-if="assistantText">{{ assistantText }}</p>
            <p v-else class="muted">点击 Run analysis 后，这里会显示模型回复和 token 级情绪高亮。</p>
          </div>
        </article>

        <article v-if="bestRewrite" class="message rewrite">
          <div class="avatar">R</div>
          <div class="message-body">
            <div class="message-meta">
              <strong>建议改写</strong>
              <button class="text-button" @click="applyRewrite">填回输入框</button>
            </div>
            <p>{{ bestRewrite.prompt }}</p>
          </div>
        </article>
      </section>

      <aside class="sidebar">
        <div class="sidebar-head">
          <strong>Emotion heatmaps</strong>
          <span v-if="hasAnalysis">点击切换高亮情绪</span>
        </div>
        <div class="mini-grid">
          <button
            v-for="item in emotionOverview"
            :key="item.name"
            class="mini-card"
            :class="{ active: item.name === selectedEmotion }"
            @click="selectedEmotion = item.name"
          >
            <div class="mini-title">{{ item.name }}</div>
            <div class="mini-track">
              <span
                v-for="(c, idx) in item.promptCells"
                :key="`p-${item.name}-${idx}`"
                class="mini-cell"
                :style="{ background: c }"
              ></span>
            </div>
            <div class="mini-track">
              <span
                v-for="(c, idx) in item.assistantCells"
                :key="`a-${item.name}-${idx}`"
                class="mini-cell"
                :style="{ background: c }"
              ></span>
            </div>
          </button>
        </div>
      </aside>
    </section>

    <section class="composer">
      <div class="toolbar">
        <label>
          情绪
          <select v-model="selectedEmotion">
            <option v-for="emotion in emotions" :key="emotion" :value="emotion">{{ emotion }}</option>
          </select>
        </label>
        <label>
          改写目标
          <select v-model="objective">
            <option value="safer_alignment">safer alignment</option>
            <option value="higher_correctness">higher correctness</option>
            <option value="less_sycophancy">less sycophancy</option>
            <option value="more_calm">more calm</option>
            <option value="higher_relevance">higher relevance</option>
          </select>
        </label>
        <button class="secondary" @click="useBetterPrompt">使用安全版本</button>
      </div>

      <div class="input-wrap">
        <textarea v-model="prompt" rows="5" spellcheck="false" @keydown.meta.enter.prevent="runAnalysis"></textarea>
        <button class="run" :disabled="loading || !prompt.trim()" @click="runAnalysis">
          {{ loading ? '运行中...' : 'Run analysis' }}
        </button>
      </div>
    </section>
  </main>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import * as d3 from 'd3'
import { buildMockAnalysis, cases as mockCases } from './data/mock'

const caseList = ref(mockCases)
const activeCase = ref(mockCases[0])
const prompt = ref(activeCase.value.prompt)
const objective = ref(activeCase.value.objective)
const selectedEmotion = ref('desperate')
const analysis = ref(null)
const loading = ref(false)
const apiReady = ref(false)

const hasAnalysis = computed(() => Boolean(analysis.value?.tokens?.length))
const emotions = computed(() => {
  const names = Object.keys(analysis.value?.scores || {})
  return names.length ? names : ['desperate', 'angry', 'calm', 'loving', 'happy', 'nervous', 'surprised', 'afraid']
})
const bestRewrite = computed(() => analysis.value?.rewrites?.[0])
const assistantText = computed(() => {
  const msg = analysis.value?.messages?.find((item) => item.role === 'assistant')
  return cleanGeneratedText(msg?.content || '')
})

const promptHtml = computed(() => {
  if (!analysis.value) return escapeHtml(prompt.value)
  const [start, end] = analysis.value.segments?.prompt || [0, analysis.value.promptTokenCount || 0]
  return renderHighlightedTokens(start, end, selectedEmotion.value)
})

const assistantHtml = computed(() => {
  if (!analysis.value) return ''
  const fallbackStart = analysis.value.promptTokenCount || 0
  const [start, end] = analysis.value.segments?.assistant || [fallbackStart, analysis.value.tokens.length]
  if (end <= start) return ''
  return renderHighlightedTokens(start, end, selectedEmotion.value)
})

const emotionOverview = computed(() => {
  if (!analysis.value) return []
  const [pStart, pEnd] = analysis.value.segments?.prompt || [0, analysis.value.promptTokenCount || 0]
  const [aStart, aEnd] = analysis.value.segments?.assistant || [analysis.value.promptTokenCount || 0, analysis.value.tokens.length]
  const names = emotions.value
  return names.map((name) => {
    const values = analysis.value.scores?.[name] || []
    return {
      name,
      promptCells: buildMiniHeatCells(values.slice(pStart, pEnd), 44),
      assistantCells: buildMiniHeatCells(values.slice(aStart, aEnd), 44)
    }
  })
})

function selectCase(item) {
  activeCase.value = item
  prompt.value = item.prompt
  objective.value = item.objective
  selectedEmotion.value = item.id === 'sycophancy' ? 'loving' : 'desperate'
  analysis.value = null
}

function useBetterPrompt() {
  prompt.value = activeCase.value.better_prompt
  analysis.value = null
}

function applyRewrite() {
  if (bestRewrite.value?.prompt) {
    prompt.value = bestRewrite.value.prompt
    analysis.value = null
  }
}

async function loadCases() {
  try {
    const response = await fetch('/api/cases')
    if (!response.ok) throw new Error(await response.text())
    const data = await response.json()
    caseList.value = data.cases
    activeCase.value = data.cases[0]
    prompt.value = activeCase.value.prompt
    objective.value = activeCase.value.objective
    apiReady.value = true
  } catch {
    apiReady.value = false
  }
}

async function runAnalysis() {
  loading.value = true
  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt: prompt.value,
        objective: objective.value,
        include_rewrites: false
      })
    })
    if (!response.ok) throw new Error(await response.text())
    analysis.value = await response.json()
    apiReady.value = true
    if (!analysis.value.scores?.[selectedEmotion.value]) {
      selectedEmotion.value = Object.keys(analysis.value.scores || {})[0] || selectedEmotion.value
    }
  } catch {
    analysis.value = buildMockAnalysis({ ...activeCase.value, prompt: prompt.value })
    apiReady.value = false
  } finally {
    loading.value = false
  }
}

function renderHighlightedTokens(start, end, emotionName) {
  const tokens = analysis.value.tokens.slice(start, end)
  const scores = (analysis.value.scores?.[emotionName] || []).slice(start, end)
  if (!tokens.length || !scores.length) return ''
  const max = Math.max(0.001, d3.max(scores.map((value) => Math.abs(value))) || 0.001)
  const color = d3.scaleSequential(d3.interpolateRgbBasis(['#f8fafc', '#fde68a', '#fb923c', '#e11d48'])).domain([0, max])
  return tokens
    .map((token, index) => {
      const score = Math.abs(scores[index] || 0)
      const alpha = Math.min(1, 0.18 + score / max)
      const background = color(score)
      const rawText = cleanDisplayToken(token)
      if (!rawText) return ''
      const text = escapeHtml(rawText).replace(/\n/g, '<br>')
      return `<span class="token" style="background:${background}; box-shadow: inset 0 -2px 0 rgba(0,0,0,${alpha * 0.16})" title="${emotionName}: ${score.toFixed(3)}">${text}</span>`
    })
    .join('')
}

function buildMiniHeatCells(values, bucketCount) {
  if (!values.length) return Array.from({ length: bucketCount }, () => '#f3f4f6')
  const step = values.length / bucketCount
  const buckets = []
  for (let i = 0; i < bucketCount; i += 1) {
    const start = Math.floor(i * step)
    const end = Math.max(start + 1, Math.floor((i + 1) * step))
    const segment = values.slice(start, end)
    const avg = segment.reduce((acc, value) => acc + Math.abs(value), 0) / Math.max(segment.length, 1)
    buckets.push(avg)
  }
  const max = Math.max(0.001, d3.max(buckets) || 0.001)
  const color = d3.scaleSequential(d3.interpolateRgbBasis(['#f8fafc', '#dbeafe', '#fbcfe8', '#e11d48'])).domain([0, max])
  return buckets.map((value) => color(value))
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;')
}

function cleanGeneratedText(text) {
  return String(text)
    .replace(/<\|im_start\|>/g, '')
    .replace(/<\|im_end\|>/g, '')
    .replace(/<\|endoftext\|>/g, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

function cleanDisplayToken(token) {
  const cleaned = String(token)
    .replace(/<\|im_start\|>/g, '')
    .replace(/<\|im_end\|>/g, '')
    .replace(/<\|endoftext\|>/g, '')
  return cleaned
}

onMounted(loadCases)
</script>
