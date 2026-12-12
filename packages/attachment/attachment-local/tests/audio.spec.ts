/**
 * Local recording storage through the real store: verbatim commit, the
 * deployment policy, container admission, host-path aliases, and read-back
 * verification.
 */
import { Context } from '@deepseek-ai/cordis'
import type { AttachmentId, AudioMediaType } from '@deepseek-ai/dsh-attachment'
import { brandString } from '@deepseek-ai/dsh-brand'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import LocalAttachmentStore, {
  DEFAULT_AUDIO_MEDIA_TYPES,
  DEFAULT_MAX_AUDIO_BYTES,
  DEFAULT_MAX_AUDIOS_PER_MESSAGE,
  DEFAULT_MAX_MESSAGE_AUDIO_BYTES,
} from '../src/index.ts'

/** Two seconds of 16 kHz mono PCM16 samples as a canonical WAV file. */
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

/** One MPEG frame header followed by payload bytes; only the signature is meaningful. */
const MP3 = Uint8Array.from([0xff, 0xfb, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00])

let home: string

beforeEach(async () => {
  home = await mkdtemp(join(tmpdir(), 'dsh-audio-store-'))
})
afterEach(async () => {
  await rm(home, { recursive: true, force: true })
})

function store(config: ConstructorParameters<typeof LocalAttachmentStore>[1] = {}): LocalAttachmentStore {
  return new LocalAttachmentStore(new Context(), { dshHome: home, ...config })
}

describe('audio policy', () => {
  it('resolves every omitted recording limit explicitly', () => {
    const service = store()
    expect(DEFAULT_MAX_AUDIO_BYTES).toBe(50 * 1024 * 1024)
    expect(DEFAULT_MAX_AUDIOS_PER_MESSAGE).toBe(8)
    expect(DEFAULT_MAX_MESSAGE_AUDIO_BYTES).toBe(200 * 1024 * 1024)
    expect(service.audioLimits).toEqual({
      maxAudioBytes: DEFAULT_MAX_AUDIO_BYTES,
      maxAudiosPerMessage: DEFAULT_MAX_AUDIOS_PER_MESSAGE,
      maxMessageAudioBytes: DEFAULT_MAX_MESSAGE_AUDIO_BYTES,
      mediaTypes: [...DEFAULT_AUDIO_MEDIA_TYPES],
    })
  })

  it('narrows accepted containers and byte length from configuration', () => {
    const service = store({ maxAudioBytes: 1024, maxAudiosPerMessage: 2, maxMessageAudioBytes: 2048, audioMediaTypes: ['audio/wav'] })
    expect(service.audioLimits).toEqual({
      maxAudioBytes: 1024,
      maxAudiosPerMessage: 2,
      maxMessageAudioBytes: 2048,
      mediaTypes: ['audio/wav'],
    })
  })
})

describe('saveAudio', () => {
  it('commits one recording verbatim with a container-extension host path', async () => {
    const service = store()
    const bytes = wav(1)
    const ref = await service.saveAudio({ data: bytes, mediaType: 'audio/wav', name: 'meeting.wav' })

    expect(ref.mediaType).toBe('audio/wav')
    expect(ref.bytes).toBe(bytes.byteLength)
    expect(ref.name).toBe('meeting.wav')
    expect(String(ref.attachmentId)).toMatch(/^sha256:[0-9a-f]{64}$/)

    const hostPath = service.audioHostPath(ref)
    expect(hostPath.endsWith('.wav')).toBe(true)
    expect(Buffer.from(await readFile(hostPath))).toEqual(Buffer.from(bytes))

    const stored = await service.readAudio(ref)
    expect(Buffer.from(stored.data)).toEqual(Buffer.from(bytes))
    expect(stored.ref).toEqual(ref)
  })

  it('keeps the digest identity when the same bytes arrive under another name', async () => {
    const service = store()
    const bytes = wav(1)
    const first = await service.saveAudio({ data: bytes, mediaType: 'audio/wav', name: 'a.wav' })
    const second = await service.saveAudio({ data: bytes, mediaType: 'audio/wav', name: 'b.wav' })
    expect(second.attachmentId).toBe(first.attachmentId)
    expect(service.audioHostPath(second)).toBe(service.audioHostPath(first))
  })

  it('omits the display name when none is supplied and sanitizes one into a leaf name', async () => {
    const service = store()
    const unnamed = await service.saveAudio({ data: wav(1), mediaType: 'audio/wav' })
    expect(unnamed.name).toBeUndefined()
    const path = await service.saveAudio({ data: wav(2), mediaType: 'audio/wav', name: '/home/user/take.wav' })
    expect(path.name).toBe('take.wav')
  })

  it('refuses an unaccepted container, an empty recording, and an oversized one', async () => {
    const narrowed = store({ audioMediaTypes: ['audio/wav'] })
    await expect(narrowed.saveAudio({ data: MP3, mediaType: 'audio/mpeg' }))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_AUDIO_TYPE' })
    await expect(narrowed.saveAudio({ data: new Uint8Array(), mediaType: 'audio/wav' }))
      .rejects.toMatchObject({ code: 'INVALID_AUDIO' })
    const small = store({ maxAudioBytes: 48 })
    await expect(small.saveAudio({ data: wav(1), mediaType: 'audio/wav' }))
      .rejects.toMatchObject({ code: 'AUDIO_TOO_LARGE' })
  })

  it('refuses bytes that match no container or contradict their declaration', async () => {
    const service = store()
    await expect(service.saveAudio({ data: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), mediaType: 'audio/wav' }))
      .rejects.toMatchObject({ code: 'INVALID_AUDIO' })
    await expect(service.saveAudio({ data: wav(1), mediaType: 'audio/mpeg' }))
      .rejects.toMatchObject({ code: 'AUDIO_TYPE_MISMATCH' })
  })

  it('stores every accepted container under its own extension', async () => {
    const cases: { mediaType: AudioMediaType; bytes: Uint8Array; extension: string }[] = [
      { mediaType: 'audio/mpeg', bytes: MP3, extension: '.mp3' },
      { mediaType: 'audio/flac', bytes: Uint8Array.from([0x66, 0x4c, 0x61, 0x43, 0x00, 0x00]), extension: '.flac' },
      { mediaType: 'audio/ogg', bytes: Uint8Array.from([0x4f, 0x67, 0x67, 0x53, 0x00, 0x02]), extension: '.ogg' },
      { mediaType: 'audio/mp4', bytes: Uint8Array.from([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70]), extension: '.m4a' },
      { mediaType: 'audio/webm', bytes: Uint8Array.from([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42]), extension: '.webm' },
      { mediaType: 'audio/aac', bytes: Uint8Array.from([0xff, 0xf1, 0x50, 0x80, 0x00, 0x00]), extension: '.aac' },
    ]
    const service = store()
    for (const one of cases) {
      const ref = await service.saveAudio({ data: one.bytes, mediaType: one.mediaType })
      expect(service.audioHostPath(ref).endsWith(one.extension)).toBe(true)
      expect((await service.readAudio(ref)).data).toEqual(one.bytes)
    }
  })
})

describe('saveAudios', () => {
  it('commits an ordered batch and keeps every member readable', async () => {
    const service = store()
    const first = wav(1)
    const refs = await service.saveAudios([
      { data: first, mediaType: 'audio/wav' },
      { data: MP3, mediaType: 'audio/mpeg' },
    ])
    expect(refs).toHaveLength(2)
    expect(refs.map(ref => ref.mediaType)).toEqual(['audio/wav', 'audio/mpeg'])
    expect((await service.readAudio(refs[0]!)).data).toEqual(first)
    expect((await service.readAudio(refs[1]!)).data).toEqual(MP3)
  })

  it('refuses a batch before writing any member', async () => {
    const narrowed = store({ maxAudiosPerMessage: 1 })
    await expect(narrowed.saveAudios([
      { data: MP3, mediaType: 'audio/mpeg' },
      { data: MP3, mediaType: 'audio/mpeg' },
    ])).rejects.toMatchObject({ code: 'TOO_MANY_AUDIOS' })
    const tiny = store({ maxMessageAudioBytes: 4 })
    await expect(tiny.saveAudios([{ data: wav(1), mediaType: 'audio/wav' }]))
      .rejects.toMatchObject({ code: 'AUDIOS_TOO_LARGE' })
    const noMp3 = store({ audioMediaTypes: ['audio/wav'] })
    await expect(noMp3.saveAudios([{ data: MP3, mediaType: 'audio/mpeg' }]))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_AUDIO_TYPE' })
  })
})

describe('readAudio', () => {
  it('refuses an invalid reference and a missing object', async () => {
    const service = store()
    const invalid = {
      attachmentId: brandString<AttachmentId>('not-a-digest'),
      mediaType: 'audio/wav' as const,
      bytes: 1,
    }
    await expect(service.readAudio(invalid)).rejects.toMatchObject({ code: 'INVALID_ATTACHMENT_REF' })
    expect(() => service.audioHostPath(invalid)).toThrow('Recording attachment reference is invalid.')

    const ref = await service.saveAudio({ data: wav(1), mediaType: 'audio/wav' })
    await rm(service.audioHostPath(ref), { force: true })
    await expect(service.readAudio(ref)).rejects.toMatchObject({ code: 'ATTACHMENT_NOT_FOUND' })
  })

  it('refuses bytes that no longer match the reference', async () => {
    const service = store()
    const ref = await service.saveAudio({ data: wav(1), mediaType: 'audio/wav' })
    const hostPath = service.audioHostPath(ref)
    await rm(hostPath, { force: true })
    await writeFile(hostPath, wav(2))
    await expect(service.readAudio(ref)).rejects.toMatchObject({ code: 'ATTACHMENT_CORRUPT' })
  })

  it('refuses an object that cannot be read at all', async () => {
    const service = store()
    const ref = await service.saveAudio({ data: wav(1), mediaType: 'audio/wav' })
    const hostPath = service.audioHostPath(ref)
    await rm(hostPath, { force: true })
    // A directory at the object path fails the read itself, not its integrity check.
    await mkdir(hostPath)
    await expect(service.readAudio(ref)).rejects.toMatchObject({ code: 'ATTACHMENT_READ_FAILED' })
  })

  it('honours caller cancellation', async () => {
    const service = store()
    const ref = await service.saveAudio({ data: wav(1), mediaType: 'audio/wav' })
    const controller = new AbortController()
    controller.abort(new Error('stop'))
    await expect(service.readAudio(ref, controller.signal)).rejects.toThrow('stop')
  })

  it('refuses an unknown media type in a reference', async () => {
    const service = store()
    const unknown = {
      attachmentId: brandString<AttachmentId>(`sha256:${'a'.repeat(64)}`),
      mediaType: 'audio/opus' as AudioMediaType,
      bytes: 1,
    }
    await expect(service.readAudio(unknown)).rejects.toMatchObject({ code: 'INVALID_ATTACHMENT_REF' })
    expect(() => service.audioHostPath(unknown)).toThrow('Recording attachment reference is invalid.')
  })
})
