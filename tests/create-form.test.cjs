const assert = require('node:assert/strict')
const { test } = require('node:test')
const path = require('node:path')
const { buildSync } = require('esbuild')
const React = require('react')
const { renderToStaticMarkup } = require('react-dom/server')

const bundled = buildSync({
  stdin: {
    contents: `export { FormatStep, ClipsStep, JobForm, buildJobRequest, parseTrimRange } from './src/renderer/components/JobForm';
      export { SetupCard } from './src/renderer/components/SetupCard';
      export { RunStats } from './src/renderer/components/RunStats';
      export { useSettingsStore, localEngineGaps } from './src/renderer/store/use-settings-store';
      export { useDraftStore } from './src/renderer/store/use-draft-store';
      export { SourcePicker, isValidSourceLink } from './src/renderer/components/SourcePicker';
      export { framingProblem, sourceAnalysisNotice } from './src/renderer/components/ClipList';
      export { parseJobOutput } from './src/shared/job-output';
      export { twitchVodId, normalizeVideoSource } from './src/shared/video-source';`,
    resolveDir: path.resolve(__dirname, '..'),
    loader: 'ts'
  },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  packages: 'external',
  define: { __APP_VERSION__: JSON.stringify(require('../package.json').version) },
  jsx: 'automatic',
  write: false
}).outputFiles[0].text

const form = { exports: {} }
// Renders read live store state, so tests can choose the engine before rendering.
const liveZustand = require('./support/live-zustand.cjs')
new Function('module', 'exports', 'require', bundled)(form, form.exports, (id) => (id === 'zustand' ? liveZustand : require(id)))
const { FormatStep, JobForm, isValidSourceLink, parseTrimRange, framingProblem, sourceAnalysisNotice, parseJobOutput } = form.exports

test('setup needs only OpenRouter for clipping', () => {
  const { SetupCard, useSettingsStore } = form.exports
  useSettingsStore.setState({ openrouterConfigured: false, engineBackend: 'openrouter' })
  const setup = renderToStaticMarkup(React.createElement(SetupCard, { onOpenSettings() {} }))
  assert.match(setup, /OpenRouter/)
  assert.doesNotMatch(setup, /ElevenLabs/)
  useSettingsStore.setState({ openrouterConfigured: false, toolStatus: null, engineBackend: 'claude-cli' })
})

test('a subscription engine needs no OpenRouter key, only its CLI and local Whisper', () => {
  const { SetupCard, useSettingsStore, localEngineGaps } = form.exports
  const tools = { python: true, pythonDeps: true, ffmpeg: true, ffprobe: true, ytdlp: true, engine: true, bridgeRunner: true, claudeCli: null, codexCli: 'codex 1.0', whisper: false }
  try {
    useSettingsStore.setState({ openrouterConfigured: false, engineBackend: 'claude-cli', toolStatus: tools })
    const missing = renderToStaticMarkup(React.createElement(SetupCard, { onOpenSettings() {} }))
    assert.doesNotMatch(missing, /OpenRouter/)
    assert.match(missing, /Claude Code CLI/)
    assert.match(missing, /Local Whisper/)
    assert.deepEqual(localEngineGaps('claude-cli', { ...tools, claudeCli: 'claude 2.1.226', whisper: true }), [])
    assert.deepEqual(localEngineGaps('codex-cli', { ...tools, whisper: true }), [])
    assert.deepEqual(localEngineGaps('codex-cli', { ...tools, codexCli: null, whisper: true }), ['Codex CLI'])
    assert.deepEqual(localEngineGaps('openrouter', tools), [], 'OpenRouter has no local prerequisites')
  } finally {
    useSettingsStore.setState({ openrouterConfigured: false, toolStatus: null, engineBackend: 'claude-cli' })
  }
})

test('a subscription job is submitted in one mode and never as advanced', () => {
  const { useSettingsStore, buildJobRequest, FormatStep, ClipsStep } = form.exports
  const draft = {
    source: 'https://example.com/video', clippingMode: 'advanced', plannerModel: 'a/b', transcriptionModel: 'c/d',
    aspectRatio: '9:16', layoutStyle: 'auto', layoutVision: true, pacing: 'tight', durations: ['short'],
    autoClipCount: true, maxClips: 5, includeCaptions: true, captionPreset: 'pop'
  }
  try {
    useSettingsStore.setState({ engineBackend: 'codex-cli' })
    const clips = renderToStaticMarkup(React.createElement(ClipsStep, { draft, update() {} }))
    assert.doesNotMatch(clips, /Clipping mode|Economy|Clip planning model/)
    assert.match(clips, /Codex CLI picks the clips on your subscription/)
    const format = renderToStaticMarkup(React.createElement(FormatStep, { draft: { ...draft, clippingMode: 'quality' }, update() {} }))
    assert.match(format, /Uses more of your plan/)
    assert.doesNotMatch(format, /OpenRouter charges/)
    useSettingsStore.setState({ engineBackend: 'openrouter' })
    const hosted = renderToStaticMarkup(React.createElement(FormatStep, { draft: { ...draft, clippingMode: 'quality' }, update() {} }))
    assert.match(hosted, /OpenRouter charges/)
    assert.equal(buildJobRequest({ ...draft, clippingMode: 'quality' }, { start: null, end: null }).clippingMode, 'quality')
  } finally {
    useSettingsStore.setState({ engineBackend: 'claude-cli' })
  }
})

test('a subscription run reports tokens and no dollar amount', () => {
  const { RunStats } = form.exports
  const output = { total_clips: 3, clips: [], source_video_duration_seconds: 600, processing_time_seconds: 90, created_at: '2026-11-11T12:00:00.000Z', metrics: { analysis_duration_seconds: 600 } }
  const planning = { provider: 'claude-cli', model: 'opus', prompt_tokens: 9000, completion_tokens: 1000, total_tokens: 10000, estimated_cost_usd: 0, attempts: 1 }
  const subscription = renderToStaticMarkup(React.createElement(RunStats, {
    output, videoSpeed: 1,
    costs: { billing: 'subscription', total_estimated_cost_usd: 0, planning }
  }))
  assert.match(subscription, /Subscription/)
  assert.match(subscription, /10,000 tokens/)
  assert.doesNotMatch(subscription, /\$\d/, 'no dollar figure for a run that bills nothing per call')
  assert.doesNotMatch(subscription, /circle-dollar-sign/, 'and no dollar icon on the engine cell')
  const metered = renderToStaticMarkup(React.createElement(RunStats, {
    output, videoSpeed: 1,
    costs: { total_estimated_cost_usd: 0.12, planning: { ...planning, provider: 'openrouter', estimated_cost_usd: 0.12 } }
  }))
  assert.match(metered, /API cost/)
  assert.match(metered, /\$0\.12|\$0\.1/)
})

test('source picker accepts full HTTP(S) links and rejects malformed or credentialed links', () => {
  assert.equal(isValidSourceLink(' https://www.youtube.com/watch?v=abc '), true)
  assert.equal(isValidSourceLink('http://example.com/video.mp4'), true)
  assert.equal(isValidSourceLink('https://'), false)
  assert.equal(isValidSourceLink('https://user:pass@example.com/video'), false)
  assert.equal(isValidSourceLink('file:///tmp/video.mp4'), false)
})

test('trim validation matches main process bounds, including an end at zero', () => {
  assert.equal(parseTrimRange(true, '', '0').error, 'End must be after the start.')
  assert.equal(parseTrimRange(true, '1:30', '90').error, 'End must be after the start.')
  assert.deepEqual(parseTrimRange(true, '', '1:30'), { start: null, end: 90, error: null })
  assert.deepEqual(parseTrimRange(false, 'oops', '0'), { start: null, end: null, error: null })
})

test('the wizard opens on the video step with the steps listed in order', () => {
  const html = renderToStaticMarkup(React.createElement(JobForm, { onSubmit() {} }))
  const labels = [...html.matchAll(/aria-label="Create steps">(.*?)<\/nav>/gs)][0]?.[1] ?? ''
  const order = ['Video', 'Format', 'Clips', 'Captions', 'Review'].map((label) => labels.indexOf(label))
  assert.ok(order.every((index, i) => index > -1 && (i === 0 || index > order[i - 1])))
  assert.match(html, /aria-current="step"[^>]*>.*?Video/s)
  assert.match(html, /Choose a video/)
})

test('clipping mode is selectable and economy disables paid vision in the submitted request', () => {
  form.exports.useSettingsStore.setState({ engineBackend: 'openrouter' })
  const { ClipsStep, buildJobRequest } = form.exports
  const draft = {
    source: 'https://example.com/video', clippingMode: 'economy', aspectRatio: '9:16', layoutStyle: 'auto',
    layoutVision: true, pacing: 'tight', durations: ['short'], autoClipCount: true, maxClips: 5,
    includeCaptions: true, captionPreset: 'pop'
  }
  const html = renderToStaticMarkup(React.createElement(ClipsStep, { draft, update() {} }))
  assert.match(html, /aria-label="Clipping mode"/)
  assert.match(html, /Economy/)
  const request = buildJobRequest(draft, { start: null, end: null })
  assert.equal(request.clippingMode, 'economy')
  assert.equal(request.layoutVision, false)
  assert.equal(buildJobRequest({ ...draft, clippingMode: 'quality' }, { start: null, end: null }).layoutVision, true)
})

test('format and framing radio groups each expose one keyboard tab stop', () => {
  const draft = { aspectRatio: '9:16', layoutStyle: 'auto', layoutVision: true, pacing: 'tight' }
  const html = renderToStaticMarkup(React.createElement(FormatStep, { draft, update() {} }))
  for (const label of ['Format', 'Framing', 'Video speed']) {
    const group = html.match(new RegExp(`role="radiogroup" aria-label="${label}"[^>]*>(.*?)<\\/div>`, 's'))?.[1]
    assert.ok(group)
    assert.equal((group.match(/tabindex="0"/g) ?? []).length, 1)
  }
})

test('speed survives navigation and another job, and appears in the submitted request', () => {
  const { useDraftStore, buildJobRequest, ClipsStep } = form.exports
  const original = useDraftStore.getState()
  try {
    assert.equal(original.videoSpeed, 1)
    original.update({ source: 'https://example.com/video', videoSpeed: 1.5 })
    original.setStep('review')
    assert.equal(useDraftStore.getState().step, 'review')
    const lengths = renderToStaticMarkup(React.createElement(ClipsStep, { draft: useDraftStore.getState(), update() {} }))
    assert.match(lengths, /60 seconds becomes about 40 seconds/)
    assert.equal(buildJobRequest(useDraftStore.getState(), { start: 10, end: 70 }).videoSpeed, 1.5)
    original.startAnother()
    assert.equal(useDraftStore.getState().videoSpeed, 1.5)
    assert.equal(useDraftStore.getState().step, 'video')
  } finally { useDraftStore.setState(original) }
})

test('saved run speed is retained while invalid speed metadata is discarded', () => {
  assert.equal(parseJobOutput({ clips: [], metrics: { requested_settings: { video_speed: 1.5 } } }).metrics.requested_settings.video_speed, 1.5)
  for (const video_speed of ['2', null, Infinity, 0, 3]) {
    assert.equal(parseJobOutput({ clips: [], metrics: { requested_settings: { video_speed } } }).metrics.requested_settings.video_speed, undefined)
  }
})

test('advanced selections travel with the job while presets ignore retained custom choices', () => {
  form.exports.useSettingsStore.setState({ engineBackend: 'openrouter' })
  const { ClipsStep, buildJobRequest } = form.exports
  const draft = {
    source: 'https://example.com/video', clippingMode: 'advanced',
    plannerModel: 'provider/planning', transcriptionModel: 'provider/speech',
    aspectRatio: '9:16', layoutStyle: 'auto', layoutVision: true, pacing: 'tight',
    durations: ['short'], autoClipCount: true, maxClips: 5, includeCaptions: true, captionPreset: 'pop'
  }
  const html = renderToStaticMarkup(React.createElement(ClipsStep, { draft, update() {} }))
  assert.match(html, /Clip planning model/)
  assert.match(html, /Transcription model/)
  assert.equal((html.match(/role="combobox"/g) ?? []).length, 2)
  const request = buildJobRequest(draft, { start: null, end: null })
  assert.equal(request.plannerModel, 'provider/planning')
  assert.equal(request.transcriptionModel, 'provider/speech')
  assert.equal(request.layoutVision, true)
  for (const clippingMode of ['quality', 'economy']) {
    const preset = buildJobRequest({ ...draft, clippingMode }, { start: null, end: null })
    assert.equal(preset.plannerModel, undefined)
    assert.equal(preset.transcriptionModel, undefined)
  }
})

test('clip list explains when smart framing intentionally keeps the whole frame', () => {
  const clip = (index) => ({
    clip_index: index, s3_url: `/tmp/clip-${index}.mp4`, duration_ms: 5000,
    start_time_ms: index * 5000, end_time_ms: (index + 1) * 5000, virality_score: 0.5
  })
  const output = parseJobOutput({
    clips: [clip(0), clip(1)],
    metrics: { clip_layouts: [
      { clip_index: 0, framing_status: 'whole_frame_auto' },
      { clip_index: 0, framing_status: 'whole_frame_auto' },
      { clip_index: 9, framing_status: 'whole_frame_auto' }
    ] }
  })
  assert.ok(output)
  assert.match(framingProblem(output, true), /whole frame for clip 1/)
  assert.equal(framingProblem(output, false), null)
  const classic = parseJobOutput({ clips: [clip(0)], metrics: {
    smart_framing_available: false, requested_settings: { aspect_ratio: '9:16', layout_style: 'fit' }
  } })
  assert.ok(classic)
  assert.equal(framingProblem(classic, true), null)
})

test('visual-only runs disclose unavailable captions and preserve analysis status', () => {
  const output = parseJobOutput({ clips: [], metrics: {
    transcription_status: 'no_speech', planning_source: 'visual', visual_frame_count: 12,
    captions_status: 'unavailable_without_transcript'
  } })
  assert.ok(output)
  assert.equal(output.metrics.visual_frame_count, 12)
  assert.equal(output.metrics.captions_status, 'unavailable_without_transcript')
  assert.match(sourceAnalysisNotice(output), /No speech was detected/)
})

test('Twitch VOD links canonicalize while other Twitch pages are rejected', () => {
  const { normalizeVideoSource, twitchVodId, SourcePicker } = form.exports
  for (const host of ['twitch.tv', 'www.twitch.tv', 'm.twitch.tv', 'go.twitch.tv']) {
    const source = `https://${host}/videos/12345/?t=1h&tracking=secret`
    assert.equal(isValidSourceLink(source), true)
    assert.equal(normalizeVideoSource(source), 'https://www.twitch.tv/videos/12345')
    assert.equal(twitchVodId(source), '12345')
  }
  for (const source of ['https://twitch.tv/channel', 'https://clips.twitch.tv/Clip', 'https://player.twitch.tv/?video=123', 'https://twitch.tv/videos/nope', 'https://twitch.tv:8443/videos/123']) assert.equal(isValidSourceLink(source), false)
  assert.equal(twitchVodId('https://twitch.tv.evil.test/videos/123'), null)
  const html = renderToStaticMarkup(React.createElement(SourcePicker, { value: 'https://www.twitch.tv/videos/12345', onChange() {} }))
  assert.match(html, /Twitch VOD/)
  assert.match(html, /Public, completed videos only/)
  assert.doesNotMatch(html, /<img/)
})
