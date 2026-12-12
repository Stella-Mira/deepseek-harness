/**
 * The `read_audio` tool over the REAL local filesystem and attachment store:
 * extension routing, extension-less container sniffing, the strict
 * audio-modality gate (every refusal arm), durable commit + audio-block
 * rendering, attachment admission failures, and the registration surface that
 * keeps the tool paired with its attachment store.
 */
import PersistedSessionDataService from '@deepseek-ai/dsh-session-data-persisted'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { executeToolFixture } from '@deepseek-ai/dsh-tool-testkit'

import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import { provideWorkingDirectoryFixture } from '@deepseek-ai/dsh-agent-loop-testkit'
import { afterEach, beforeEach, describe, expect, it, onTestFinished } from 'vitest'
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { type ToolCallId, LlmAdapter, LlmRuntime } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, LlmModelInfo, LlmResolvedModelInfo, Message, StreamChunk } from '@deepseek-ai/dsh-llm'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import LocalFileSystem from '@deepseek-ai/dsh-fs-local'
import * as FsPolicy from '@deepseek-ai/dsh-fs-observation-policy'
import LocalAttachmentStore from '@deepseek-ai/dsh-attachment-local'
import { AttachmentError, AttachmentStore } from '@deepseek-ai/dsh-attachment'
import type { AttachmentId } from '@deepseek-ai/dsh-attachment'
import type {
  AudioAttachmentLimits,
  AudioAttachmentRef,
  AudioMediaType,
  FileAttachmentRef,
  ImageAttachmentRef,
  ImageAttachmentLimits,
  SaveAudioAttachment,
  SaveImageAttachment,
  StoredImageAttachment,
} from '@deepseek-ai/dsh-attachment'
import * as ToolFs from '@deepseek-ai/dsh-tool-fs'
import { brandString } from '@deepseek-ai/dsh-brand'
import { CallFileSelection } from '../src/exec-host.ts'
import {
  applyReadAudioTool,
  audioMediaTypeForPath,
  audioRefFromValue,
  formatAudioReadOutput,
} from '../src/read-audio.ts'

/** One second of 16 kHz mono PCM16 samples as a canonical WAV file. */
function wav(seconds = 1): Uint8Array {
  const pcm = Uint8Array.from({ length: seconds * 32_000 }, (_value, index) => index % 251)
  const wave = new Uint8Array(44 + pcm.byteLength)
  const header = new DataView(wave.buffer)
  const ascii = (offset: number, value: string): void => {
    for (let index = 0; index < value.length; index += 1) header.setUint8(offset + index, value.charCodeAt(index))
  }
  ascii(0, 'RIFF')
  header.setUint32(4, wave.byteLength - 8, true)
  ascii(8, 'WAVE')
  ascii(12, 'fmt ')
  header.setUint32(16, 16, true)
  header.setUint16(20, 1, true)
  header.setUint16(22, 1, true)
  header.setUint32(24, 16_000, true)
  header.setUint32(28, 32_000, true)
  header.setUint16(32, 2, true)
  header.setUint16(34, 16, true)
  ascii(36, 'data')
  header.setUint32(40, pcm.byteLength, true)
  wave.set(pcm, 44)
  return wave
}

/** One MPEG frame header and payload: only the signature is meaningful to admission. */
const MP3 = Uint8Array.from([0xff, 0xfb, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00])

const testToolSignal = new AbortController().signal

/** Exact-route fake adapter; `stream` is unreachable in these tests. */
class CatalogAdapter extends LlmAdapter {
  constructor(private readonly models: LlmModelInfo[]) {
    super()
  }

  override listModels(_provider: string): Promise<readonly LlmModelInfo[]> {
    return Promise.resolve(this.models)
  }

  override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    const resolved = this.models.find(candidate => candidate.id === model)
    return Promise.resolve({
      provider,
      id: model,
      name: resolved?.name ?? model,
      ...resolved?.inputModalities === undefined ? {} : { inputModalities: [...resolved.inputModalities] },
    })
  }

  override stream(_options: GenerateOptions): AsyncIterable<StreamChunk> {
    throw new Error('read_audio tests never stream')
  }
}

let dir: string
let home: string

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'dsh-read-audio-'))
  home = await mkdtemp(join(tmpdir(), 'dsh-read-audio-home-'))
})
afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
  await rm(home, { recursive: true, force: true })
})

interface SetupOptions {
  toolFs?: ToolFs.Config
  models?: LlmModelInfo[]
  attachments?: boolean
  llm?: boolean
  storeConfig?: { maxAudioBytes?: number; audioMediaTypes?: AudioMediaType[] }
}

async function setup(options: SetupOptions = {}): Promise<Context> {
  const ctx = new Context()
  onTestFinished(async () => { await ctx.fiber.dispose() })
  provideWorkingDirectoryFixture(ctx)
  await ctx.plugin(PersistedSessionDataService)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(NativeToolRegistry)
  await ctx.plugin(LocalFileSystem, { cwd: dir })
  await ctx.plugin(FsPolicy)
  if (options.attachments !== false) {
    await ctx.plugin(LocalAttachmentStore, { dshHome: home, ...options.storeConfig })
  }
  if (options.llm !== false) {
    await ctx.plugin(LlmRuntime)
    ctx.llm.registerAdapter(['ear'], new CatalogAdapter(options.models ?? [
      { provider: 'ear', id: 'listening-model', name: 'Listening', inputModalities: ['text', 'audio'] },
      { provider: 'ear', id: 'text-model', name: 'Text', inputModalities: ['text'] },
      { provider: 'ear', id: 'vision-model', name: 'Vision', inputModalities: ['text', 'image'] },
      { provider: 'ear', id: 'legacy-model', name: 'Legacy' },
    ]))
  }
  await ctx.plugin(ToolFs, options.toolFs ?? {})
  return ctx
}

/** A fake calling agent pinned to one routed provider/model. */
function agentOn(model: string | undefined, provider = 'ear', messages: readonly Message[] = []): object {
  return {
    options: {},
    session: {
      header: { cwd: dir },
      requestHeader: () => (model === undefined ? undefined : { config: { provider, model } }),
      deriveMessages: () => [...messages],
      append: () => undefined,
    },
  }
}

let callCounter = 0
function call(ctx: Context, name: string, args: unknown, agent?: object) {
  return executeToolFixture(ctx, {
    signal: testToolSignal,
    callId: brandString<ToolCallId>(`audio-call-${++callCounter}`),
    name,
    arguments: args,
    ...agent ? { agent: agent as never } : {},
  })
}

function readAudio(ctx: Context, args: unknown, agent?: object) {
  return call(ctx, 'read_audio', args, agent)
}

function text(result: { content: { type: string; text?: string }[] }): string {
  return result.content.filter(block => block.type === 'text').map(block => block.text).join('')
}

describe('audioMediaTypeForPath', () => {
  it('maps every accepted extension case-insensitively and rejects everything else', () => {
    expect(audioMediaTypeForPath('a.wav')).toBe('audio/wav')
    expect(audioMediaTypeForPath('a.WAV')).toBe('audio/wav')
    expect(audioMediaTypeForPath('a.mp3')).toBe('audio/mpeg')
    expect(audioMediaTypeForPath('a.m4a')).toBe('audio/mp4')
    expect(audioMediaTypeForPath('a.aac')).toBe('audio/aac')
    expect(audioMediaTypeForPath('a.ogg')).toBe('audio/ogg')
    expect(audioMediaTypeForPath('a.oga')).toBe('audio/ogg')
    expect(audioMediaTypeForPath('a.opus')).toBe('audio/ogg')
    expect(audioMediaTypeForPath('a.flac')).toBe('audio/flac')
    expect(audioMediaTypeForPath('a.webm')).toBe('audio/webm')
    expect(audioMediaTypeForPath('notes.txt')).toBeUndefined()
    expect(audioMediaTypeForPath('wav')).toBeUndefined()
  })
})

describe('audioRefFromValue', () => {
  it('re-brands with and without the optional display name', () => {
    const base = { attachmentId: 'sha256:00', mediaType: 'audio/wav' as const, bytes: 1 }
    expect(audioRefFromValue(base)).toEqual(base)
    expect(audioRefFromValue({ ...base, name: 'a.wav' })).toEqual({ ...base, name: 'a.wav' })
  })
})

describe('formatAudioReadOutput', () => {
  it('renders the resolved path, the container, and the byte length', () => {
    expect(formatAudioReadOutput('/abs/a.wav', { attachmentId: 'sha256:00', mediaType: 'audio/wav', bytes: 12 }))
      .toBe(`<path>/abs/a.wav</path>
<type>audio</type>
<content>
audio/wav recording, 12 bytes
</content>`)
  })
})

describe('read_audio happy path', () => {
  it('commits the bytes durably and renders the envelope beside an audio block', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup()
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agentOn('listening-model'))

    expect(result.isError).toBe(false)
    expect(result.content).toHaveLength(2)
    const block = result.content[1] as { type: string; attachment: AudioAttachmentRef }
    expect(block.type).toBe('audio')
    expect(block.attachment.mediaType).toBe('audio/wav')
    expect(block.attachment.bytes).toBe(wav(1).byteLength)
    expect(block.attachment.name).toBe('voice.wav')
    expect(block.attachment.attachmentId).toMatch(/^sha256:[0-9a-f]{64}$/)
    expect(text(result)).toBe(formatAudioReadOutput(await realpath(join(dir, 'voice.wav')), {
      attachmentId: block.attachment.attachmentId,
      mediaType: 'audio/wav',
      bytes: wav(1).byteLength,
    }))

    const attachments = ctx.get('attachments')
    if (attachments === undefined) throw new Error('expected the attachment service')
    const stored = await attachments.readAudio(block.attachment)
    expect(Buffer.from(stored.data)).toEqual(Buffer.from(wav(1)))
  })

  it('emits fs/observed for the read recording', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup()
    const observed: string[] = []
    ctx.on('fs/observed', target => void observed.push(target.displayPath))
    await readAudio(ctx, { file_path: 'voice.wav' }, agentOn('listening-model'))
    expect(observed).toEqual([join(dir, 'voice.wav')])
  })

  it('falls back to agent options when no request header exists yet', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup()
    const agent = {
      options: { provider: 'ear', model: 'listening-model' },
      session: { header: { cwd: dir }, requestHeader: () => undefined },
    }
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agent)
    expect(result.isError).toBe(false)
  })

  it('declares the recording parallel-safe and presents a read-family card', async () => {
    const ctx = await setup()
    const definition = ctx.tools.get('read_audio')
    if (definition === undefined) throw new Error('expected read_audio to register')
    expect(definition.host).toBe('bound')
    expect(definition.isConcurrencySafe?.({ file_path: 'a.wav' })).toBe(true)
    expect(definition.presentCall?.({ file_path: 'a.wav' })).toMatchObject({
      card: 'generic',
      title: 'Read audio a.wav',
      kind: 'read',
      locations: [{ path: 'a.wav' }],
    })
    expect(definition.output.presentationMeta?.({ file_path: 'a.wav' }, {
      path: '/abs/a.wav',
      audio: { attachmentId: 'sha256:00', mediaType: 'audio/wav', bytes: 1 },
    })).toEqual({ path: '/abs/a.wav' })
  })
})

describe('audio-modality gate', () => {
  it.each([
    ['text-only model', 'text-model'],
    ['image-only model', 'vision-model'],
    ['model declaring no input modalities', 'legacy-model'],
  ])('refuses a %s', async (_label, model) => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup()
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agentOn(model))
    expect(result.isError).toBe(true)
    expect(text(result)).toContain('does not declare audio input')
    expect(result.error?.info).toEqual({ name: 'AudioInputError', code: 'MODEL_DOES_NOT_SUPPORT_AUDIO' })
  })

  it('refuses when the route cannot be resolved (no agent, or no header and no options)', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup()
    const noAgent = await readAudio(ctx, { file_path: 'voice.wav' })
    expect(text(noAgent)).toContain('the current model route could not be resolved')
    expect(noAgent.error?.info).toEqual({ name: 'ToolContextUnavailableError', code: 'TOOL_CONTEXT_UNAVAILABLE' })

    const agent = { options: {}, session: { header: { cwd: dir }, requestHeader: () => undefined } }
    const noOptions = await readAudio(ctx, { file_path: 'voice.wav' }, agent)
    expect(text(noOptions)).toContain('the current model route could not be resolved')
  })

  it('refuses when no llm service is mounted', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup({ llm: false })
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agentOn('listening-model'))
    expect(result.error?.info).toEqual({ name: 'ToolContextUnavailableError', code: 'TOOL_CONTEXT_UNAVAILABLE' })
  })
})

describe('container admission', () => {
  it('refuses an unsupported extension, a trailing dot, and an empty argument', async () => {
    const ctx = await setup()
    const notes = await readAudio(ctx, { file_path: 'notes.txt' }, agentOn('listening-model'))
    expect(text(notes)).toContain('the .txt extension does not declare a supported recording container')
    expect(notes.error?.info).toEqual({ name: 'AudioInputError', code: 'AUDIO_UNSUPPORTED_FORMAT' })

    const trailingDot = await readAudio(ctx, { file_path: 'voice.' }, agentOn('listening-model'))
    expect(trailingDot.error?.info).toEqual({ name: 'AudioInputError', code: 'AUDIO_UNSUPPORTED_FORMAT' })

    const empty = await readAudio(ctx, { file_path: '   ' }, agentOn('listening-model'))
    expect(text(empty)).toContain('file_path must be a non-empty string')
    expect(empty.error?.info).toEqual({ name: 'ToolArgsError', code: 'INVALID_ARGS' })
  })

  it('identifies an extension-less recording from its container signature', async () => {
    await writeFile(join(dir, 'recording'), wav(1))
    const ctx = await setup()
    const result = await readAudio(ctx, { file_path: 'recording' }, agentOn('listening-model'))
    expect(result.isError).toBe(false)
    const block = result.content[1] as { type: string; attachment: AudioAttachmentRef }
    expect(block.attachment.mediaType).toBe('audio/wav')
    expect(block.attachment.name).toBe('recording')
  })

  it('refuses extension-less bytes that match no accepted container', async () => {
    await writeFile(join(dir, 'notes'), 'plain text, not a recording')
    const ctx = await setup()
    const result = await readAudio(ctx, { file_path: 'notes' }, agentOn('listening-model'))
    expect(result.isError).toBe(true)
    expect(text(result)).toContain(`cannot read "${join(dir, 'notes')}": the file content is not a supported recording container`)
    expect(result.error?.info).toEqual({ name: 'AudioInputError', code: 'AUDIO_UNSUPPORTED_FORMAT' })
  })

  it('refuses a declared container the deployment does not accept', async () => {
    await writeFile(join(dir, 'voice.mp3'), MP3)
    const ctx = await setup({ storeConfig: { audioMediaTypes: ['audio/wav'] } })
    const result = await readAudio(ctx, { file_path: 'voice.mp3' }, agentOn('listening-model'))
    expect(text(result)).toContain('audio/mpeg recordings are not accepted by this deployment')
    expect(result.error?.info).toEqual({ name: 'AudioInputError', code: 'AUDIO_UNSUPPORTED_FORMAT' })
  })

  it('refuses an extension-less container the deployment does not accept', async () => {
    await writeFile(join(dir, 'recording'), MP3)
    const ctx = await setup({ storeConfig: { audioMediaTypes: ['audio/wav'] } })
    const result = await readAudio(ctx, { file_path: 'recording' }, agentOn('listening-model'))
    expect(text(result)).toContain('audio/mpeg recordings are not accepted by this deployment')
    expect(result.error?.info).toEqual({ name: 'AudioInputError', code: 'AUDIO_UNSUPPORTED_FORMAT' })
  })
})

describe('filesystem refusals', () => {
  it('refuses a missing path and a directory', async () => {
    const ctx = await setup()
    const observed: { path: string; kind: string }[] = []
    ctx.on('fs/observed', (target, observation) => void observed.push({ path: target.displayPath, kind: observation.kind }))
    const missing = await readAudio(ctx, { file_path: 'absent.wav' }, agentOn('listening-model'))
    expect(missing.error?.info).toEqual({ name: 'FsError', code: 'FS_NOT_FOUND' })
    expect(observed).toEqual([{ path: join(dir, 'absent.wav'), kind: 'absent' }])

    await mkdir(join(dir, 'folder.wav'))
    const directory = await readAudio(ctx, { file_path: 'folder.wav' }, agentOn('listening-model'))
    expect(directory.error?.info).toEqual({ name: 'FsError', code: 'FS_NOT_REGULAR_FILE' })
  })

  it('refuses a recording larger than the deployment byte limit', async () => {
    await writeFile(join(dir, 'long.wav'), wav(2))
    const ctx = await setup({ storeConfig: { maxAudioBytes: 48 } })
    const result = await readAudio(ctx, { file_path: 'long.wav' }, agentOn('listening-model'))
    expect(result.isError).toBe(true)
    expect(result.error?.info?.code).toBe('FS_TOO_LARGE')
  })
})

/** Store whose recording commit runs a configurable failure; image members exist only to satisfy the seam. */
class FailingAudioStore extends AttachmentStore {
  static failure: () => unknown = () => new Error('unset')
  static mediaTypes: readonly AudioMediaType[] = ['audio/wav', 'audio/mpeg']
  readonly imageLimits: ImageAttachmentLimits = Object.freeze({
    maxImageBytes: 1024,
    maxImagesPerMessage: 1,
    maxMessageImageBytes: 1024,
    maxImagePixels: 100,
    maxImageDimension: 2000,
    mediaTypes: Object.freeze(['image/png'] as const),
  })

  override readonly audioLimits: AudioAttachmentLimits = Object.freeze({
    maxAudioBytes: 65_536,
    maxAudiosPerMessage: 1,
    maxMessageAudioBytes: 65_536,
    get mediaTypes() { return FailingAudioStore.mediaTypes },
  })

  validateImage(_input: SaveImageAttachment): Promise<void> {
    return Promise.resolve()
  }

  saveImage(_input: SaveImageAttachment): Promise<ImageAttachmentRef> {
    throw new Error('read_audio never stores images')
  }

  readImage(_ref: ImageAttachmentRef): Promise<StoredImageAttachment> {
    throw new Error('read_audio never reads images')
  }

  override saveFile(_input: unknown): Promise<FileAttachmentRef> {
    throw new Error('read_audio never stores files')
  }

  override saveAudio(_input: SaveAudioAttachment): Promise<AudioAttachmentRef> {
    throw FailingAudioStore.failure()
  }
}

describe('attachment failures', () => {
  async function failingSave(failure: () => unknown, file = 'voice.wav', bytes: Uint8Array = wav(1)) {
    await writeFile(join(dir, file), bytes)
    const ctx = await setup({ attachments: false })
    await ctx.plugin(FailingAudioStore)
    FailingAudioStore.failure = failure
    return readAudio(ctx, { file_path: file }, agentOn('listening-model'))
  }

  it('names a remedy for an unaccepted container', async () => {
    const result = await failingSave(() => new AttachmentError('store refusal', 'UNSUPPORTED_AUDIO_TYPE'))
    expect(text(result)).toContain('audio/wav recordings are not accepted by this deployment')
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code: 'UNSUPPORTED_AUDIO_TYPE' })
  })

  it('names the configured byte limit for an oversized recording', async () => {
    const result = await failingSave(() => new AttachmentError('store refusal', 'AUDIO_TOO_LARGE'))
    expect(text(result)).toContain('the recording exceeds the 65536-byte limit')
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code: 'AUDIO_TOO_LARGE' })
  })

  it('explains bytes that match no container', async () => {
    const result = await failingSave(() => new AttachmentError('store refusal', 'INVALID_AUDIO'))
    expect(text(result)).toContain('the bytes match no supported WAV/MP3/M4A/AAC/OGG/FLAC/WebM container')
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code: 'INVALID_AUDIO' })
  })

  it('explains a declared or sniffed container the bytes contradict', async () => {
    const declared = await failingSave(() => new AttachmentError('store refusal', 'AUDIO_TYPE_MISMATCH'))
    expect(text(declared)).toContain('the .wav extension declares audio/wav, but the bytes use a different container')
    expect(declared.error?.info).toEqual({ name: 'AttachmentError', code: 'AUDIO_TYPE_MISMATCH' })

    const sniffed = await failingSave(() => new AttachmentError('store refusal', 'AUDIO_TYPE_MISMATCH'), 'recording')
    expect(text(sniffed)).toContain('the file signature claims audio/wav, but the bytes do not match that container')
  })

  it('explains a store without recording storage', async () => {
    const result = await failingSave(() => new AttachmentError('store refusal', 'ATTACHMENT_AUDIO_UNSUPPORTED'))
    expect(text(result)).toContain('this deployment\'s attachment store cannot store recordings')
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code: 'ATTACHMENT_AUDIO_UNSUPPORTED' })
  })

  it('passes an unrelated storage failure through unchanged', async () => {
    const result = await failingSave(() => new AttachmentError('disk full', 'ATTACHMENT_WRITE_FAILED'))
    expect(text(result)).toContain('disk full')
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code: 'ATTACHMENT_WRITE_FAILED' })
  })

  it.each([
    'TOO_MANY_IMAGES',
    'IMAGES_TOO_LARGE',
    'UNSUPPORTED_IMAGE_TYPE',
    'INVALID_IMAGE_BASE64',
    'INVALID_IMAGE',
    'IMAGE_TYPE_MISMATCH',
    'IMAGE_TOO_LARGE',
    'IMAGE_TOO_MANY_PIXELS',
    'IMAGE_DIMENSION_TOO_LARGE',
    'INVALID_FILE_BASE64',
    'INVALID_ATTACHMENT_REF',
    'ATTACHMENT_CORRUPT',
    'ATTACHMENT_WRITE_FAILED',
    'ATTACHMENT_NOT_FOUND',
    'ATTACHMENT_READ_FAILED',
    'ATTACHMENT_PROJECTION_UNSUPPORTED',
    'IMAGE_REQUEST_TOO_LARGE',
    'ATTACHMENT_FILES_UNSUPPORTED',
    'TOO_MANY_AUDIOS',
    'AUDIOS_TOO_LARGE',
  ] as const)('passes the unrelated %s failure through unchanged', async (code) => {
    const result = await failingSave(() => new AttachmentError(`store reported ${code}`, code))
    expect(text(result)).toContain(`store reported ${code}`)
    expect(result.error?.info).toEqual({ name: 'AttachmentError', code })
  })

  it('passes a failure that is not an attachment error through unchanged', async () => {
    const result = await failingSave(() => new Error('provider exploded'))
    expect(text(result)).toContain('provider exploded')
  })

  it('honours caller cancellation during the attachment write', async () => {
    const controller = new AbortController()
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup({ attachments: false })
    await ctx.plugin(FailingAudioStore)
    FailingAudioStore.failure = () => {
      controller.abort(new Error('cancelled by the caller'))
      return new Error('aborted')
    }
    const result = await executeToolFixture(ctx, {
      signal: controller.signal,
      callId: brandString<ToolCallId>('audio-cancelled'),
      name: 'read_audio',
      arguments: { file_path: 'voice.wav' },
      agent: agentOn('listening-model') as never,
    })
    expect(result.isError).toBe(true)
  })
})

describe('nameless reference', () => {
  /** Store that commits a recording but reports no display name, as a provider without name preservation would. */
  class NamelessAudioStore extends FailingAudioStore {
    override saveAudio(input: { data: Uint8Array }): Promise<AudioAttachmentRef> {
      return Promise.resolve({
        attachmentId: brandString<AttachmentId>('sha256:00'),
        mediaType: 'audio/wav',
        bytes: input.data.byteLength,
      })
    }
  }

  it('omits the display name from the value and the block when the store reports none', async () => {
    await writeFile(join(dir, 'voice.wav'), wav(1))
    const ctx = await setup({ attachments: false })
    await ctx.plugin(NamelessAudioStore)
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agentOn('listening-model'))
    expect(result.isError).toBe(false)
    expect(result.value).toMatchObject({
      audio: { attachmentId: 'sha256:00', mediaType: 'audio/wav', bytes: wav(1).byteLength },
    })
    expect(result.content[1]).toMatchObject({ type: 'audio' })
    expect(result.content[1]).not.toHaveProperty('attachment.name')
  })
})

describe('registration surface', () => {
  it('registers read_audio only while an attachment store is mounted', async () => {
    const ctx = await setup({ attachments: false, toolFs: { read: false, write: false, edit: false, applyPatch: false } })
    expect(ctx.tools.get('read_audio')).toBeUndefined()
    const mounted = await ctx.plugin(LocalAttachmentStore, { dshHome: home })
    expect(ctx.tools.get('read_audio')).toBeDefined()
    await mounted.dispose()
    expect(ctx.tools.get('read_audio')).toBeUndefined()
  })

  it('omits read_audio when the deployment disables it', async () => {
    const ctx = await setup({ toolFs: { readAudio: false, readImage: false } })
    expect(ctx.tools.get('read_audio')).toBeUndefined()
  })

  it('refuses a direct caller when no attachment store is mounted', async () => {
    const ctx = new Context()
    onTestFinished(async () => { await ctx.fiber.dispose() })
    provideWorkingDirectoryFixture(ctx)
    await ctx.plugin(PersistedSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    await ctx.plugin(LocalFileSystem, { cwd: dir })
    await ctx.plugin(LlmRuntime)
    ctx.llm.registerAdapter(['ear'], new CatalogAdapter([
      { provider: 'ear', id: 'listening-model', name: 'Listening', inputModalities: ['text', 'audio'] },
    ]))
    await ctx.plugin({
      inject: ['tools', 'fs'],
      apply(scope: Context) { applyReadAudioTool(scope, new CallFileSelection(scope)) },
    })
    const result = await readAudio(ctx, { file_path: 'voice.wav' }, agentOn('listening-model'))
    expect(text(result)).toContain('no attachment service is mounted')
    expect(result.error?.info).toEqual({ name: 'ToolContextUnavailableError', code: 'TOOL_CONTEXT_UNAVAILABLE' })
  })
})
