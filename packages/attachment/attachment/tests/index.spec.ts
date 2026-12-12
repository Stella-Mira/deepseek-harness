import { Context } from '@deepseek-ai/cordis'
import { describe, expect, it } from 'vitest'
import { HarnessError } from '@deepseek-ai/dsh-error'
import { brandString } from '@deepseek-ai/dsh-brand'
import AttachmentStore, {
  AttachmentError, type AttachmentId, type ImageVariantId,
  isAttachmentError,
  isImageAdmissionError,
  type ImageAttachmentRef,
  type ImageMediaType,
  type ImageRequestTarget,
  type RequestImageAttachment,
  type SaveFileAttachment,
  type SaveImageAttachment,
  type StoredImageAttachment,
} from '../src/index.ts'

const LIMITS = {
  maxImageBytes: 4,
  maxImagesPerMessage: 2,
  maxMessageImageBytes: 5,
  maxImagePixels: 4,
  maxImageDimension: 2000,
  mediaTypes: ['image/png'] as const,
}

class RecordingStore extends AttachmentStore {
  readonly imageLimits = LIMITS
  readonly calls: string[] = []
  rejectValidationAt: number | undefined
  rejectSaveAt: number | undefined

  async validateImage(input: SaveImageAttachment): Promise<void> {
    const value = input.data[0] ?? 0
    this.calls.push(`validate:${value}`)
    if (value === this.rejectValidationAt) throw new Error(`invalid:${value}`)
  }

  async saveImage(input: SaveImageAttachment): Promise<ImageAttachmentRef> {
    const value = input.data[0] ?? 0
    this.calls.push(`save:${value}`)
    if (value === this.rejectSaveAt) throw new Error(`write:${value}`)
    return {
      attachmentId: brandString<AttachmentId>(`sha256:${String(value).padStart(64, '0')}`),
      mediaType: input.mediaType,
      bytes: input.data.byteLength,
      width: 1,
      height: 1,
      ...input.name === undefined ? {} : { name: input.name },
    }
  }

  readImage(_ref: ImageAttachmentRef): Promise<StoredImageAttachment> {
    throw new Error('not used')
  }

  override readImageRequest(
    ref: ImageAttachmentRef,
    _target: ImageRequestTarget,
  ): Promise<RequestImageAttachment> {
    this.calls.push(`request:${ref.name}`)
    return Promise.resolve({
      variantId: brandString<ImageVariantId>(`sha256:${String(ref.bytes).padStart(64, '0')}`),
      attachment: ref,
      data: Uint8Array.of(ref.bytes),
      mediaType: ref.mediaType,
      bytes: 1,
      width: ref.width,
      height: ref.height,
      depth: 'uchar',
      space: 'srgb',
      hasAlpha: false,
    })
  }
}

class UnsupportedProjectionStore extends AttachmentStore {
  readonly imageLimits = LIMITS

  validateImage(): Promise<void> {
    return Promise.resolve()
  }

  saveImage(): Promise<ImageAttachmentRef> {
    throw new Error('not used')
  }

  readImage(): Promise<StoredImageAttachment> {
    throw new Error('not used')
  }
}

class RecordingFileStore extends RecordingStore {
  fileInput: SaveFileAttachment | undefined

  override saveFile(input: SaveFileAttachment) {
    this.fileInput = input
    return Promise.resolve({
      attachmentId: brandString<AttachmentId>(`sha256:${'cd'.repeat(32)}`),
      name: input.name ?? 'unnamed',
      bytes: input.data.byteLength,
    })
  }
}

function image(value: number, mediaType: ImageMediaType = 'image/png'): SaveImageAttachment {
  return { data: Uint8Array.of(value), mediaType, name: `${value}.png` }
}

describe('AttachmentStore.saveImages', () => {
  it('validates the complete batch before saving in input order', async () => {
    const store = new RecordingStore(new Context())

    const refs = await store.saveImages([image(1), image(2)])

    expect(store.calls).toEqual(['validate:1', 'validate:2', 'save:1', 'save:2'])
    expect(refs.map(ref => ref.name)).toEqual(['1.png', '2.png'])
  })

  it('rejects count, aggregate bytes, and deployment media types before validation', async () => {
    const store = new RecordingStore(new Context())

    await expect(store.saveImages([image(1), image(2), image(3)]))
      .rejects.toMatchObject({ code: 'TOO_MANY_IMAGES' })
    await expect(store.saveImages([
      { data: Uint8Array.of(1, 2, 3), mediaType: 'image/png' },
      { data: Uint8Array.of(4, 5, 6), mediaType: 'image/png' },
    ])).rejects.toMatchObject({ code: 'IMAGES_TOO_LARGE' })
    await expect(store.saveImages([image(1, 'image/jpeg')]))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_IMAGE_TYPE' })
    expect(store.calls).toEqual([])
  })

  it('starts no writes when any member fails validation', async () => {
    const store = new RecordingStore(new Context())
    store.rejectValidationAt = 2

    await expect(store.saveImages([image(1), image(2)]))
      .rejects.toThrow('invalid:2')
    expect(store.calls).toEqual(['validate:1', 'validate:2'])
  })

  it('returns no partial references when storage fails after an earlier commit', async () => {
    const store = new RecordingStore(new Context())
    store.rejectSaveAt = 2

    await expect(store.saveImages([image(1), image(2)]))
      .rejects.toThrow('write:2')
    expect(store.calls).toEqual(['validate:1', 'validate:2', 'save:1', 'save:2'])
  })
})

describe('AttachmentStore.readImageRequest', () => {
  it('reports unsupported request projection while preserving cancellation', async () => {
    const store = new UnsupportedProjectionStore(new Context())
    const ref = await new RecordingStore(new Context()).saveImage(image(1))
    await expect(store.readImageRequest(ref, { width: 1, height: 1, maxImageBytes: 1, imageTargetBytes: 1 }))
      .rejects.toMatchObject({ code: 'ATTACHMENT_PROJECTION_UNSUPPORTED' })
    const controller = new AbortController()
    const reason = new Error('cancel unsupported projection')
    controller.abort(reason)
    expect(() => store.readImageRequest(ref, {
      width: 1, height: 1, maxImageBytes: 1, imageTargetBytes: 1,
    }, controller.signal)).toThrow(reason)
  })

  it('rejects generic-file storage and exposes no provider-owned host path by default', async () => {
    const store = new RecordingStore(new Context())
    const ref = await store.saveImage(image(1))
    expect(store.imageHostPath(ref)).toBeUndefined()
    await expect(store.saveFile({ data: Uint8Array.of(1), name: 'notes.txt' }))
      .rejects.toMatchObject({ code: 'ATTACHMENT_FILES_UNSUPPORTED' })
    await expect(store.saveFileStream({
      data: (async function* (): AsyncIterable<Uint8Array> { yield Uint8Array.of(1) })(),
      name: 'notes.txt',
    })).rejects.toMatchObject({ code: 'ATTACHMENT_FILES_UNSUPPORTED' })
    const fileRef = {
      attachmentId: brandString<AttachmentId>(`sha256:${'ab'.repeat(32)}`),
      name: 'notes.txt',
      bytes: 1,
    }
    expect(store.fileHostPath(fileRef)).toBeUndefined()
    const read = async (signal?: AbortSignal): Promise<void> => {
      for await (const chunk of store.readFileStream(fileRef, signal)) {
        void chunk
        throw new Error('unsupported store yielded a chunk')
      }
    }
    await expect(read()).rejects.toMatchObject({ code: 'ATTACHMENT_FILES_UNSUPPORTED' })
    const controller = new AbortController()
    const reason = new Error('cancel unsupported file read')
    controller.abort(reason)
    await expect(read(controller.signal)).rejects.toBe(reason)
  })
})

describe('AttachmentStore audio defaults', () => {
  it('advertises no recording policy and refuses recording storage by default', async () => {
    const store = new RecordingStore(new Context())
    expect(store.audioLimits).toEqual({
      maxAudioBytes: 0,
      maxAudiosPerMessage: 0,
      maxMessageAudioBytes: 0,
      mediaTypes: [],
    })
    expect(Object.isFrozen(store.audioLimits)).toBe(true)
    await expect(store.saveAudio({ data: new Uint8Array([1]), mediaType: 'audio/wav' }))
      .rejects.toMatchObject({ code: 'ATTACHMENT_AUDIO_UNSUPPORTED' })
    expect(store.audioHostPath({
      attachmentId: brandString<AttachmentId>(`sha256:${'a'.repeat(64)}`),
      mediaType: 'audio/wav',
      bytes: 1,
    })).toBeUndefined()
    await expect(store.readAudio({
      attachmentId: brandString<AttachmentId>(`sha256:${'a'.repeat(64)}`),
      mediaType: 'audio/wav',
      bytes: 1,
    })).rejects.toMatchObject({ code: 'ATTACHMENT_AUDIO_UNSUPPORTED' })
  })

  it('honours an aborted signal before refusing a recording read', () => {
    const store = new RecordingStore(new Context())
    const controller = new AbortController()
    controller.abort(new Error('stop'))
    // Like readImageRequest, the default refusal checks cancellation first and
    // therefore reports an already-aborted signal synchronously.
    expect(() => store.readAudio({
      attachmentId: brandString<AttachmentId>(`sha256:${'a'.repeat(64)}`),
      mediaType: 'audio/wav',
      bytes: 1,
    }, controller.signal)).toThrow('stop')
  })
})

describe('AttachmentStore.saveAudios', () => {
  /** Store whose recording commits are recorded, admitted by this test's policy. */
  class AudioStore extends RecordingStore {
    static policy: { readonly maxAudioBytes: number; readonly maxAudiosPerMessage: number; readonly maxMessageAudioBytes: number } =
      { maxAudioBytes: 1024, maxAudiosPerMessage: 2, maxMessageAudioBytes: 2048 }

    override readonly audioLimits = {
      get maxAudioBytes() { return AudioStore.policy.maxAudioBytes },
      get maxAudiosPerMessage() { return AudioStore.policy.maxAudiosPerMessage },
      get maxMessageAudioBytes() { return AudioStore.policy.maxMessageAudioBytes },
      mediaTypes: ['audio/wav', 'audio/mpeg'] as const,
    }

    readonly saved: number[] = []

    override saveAudio(
      input: { data: Uint8Array; mediaType: string },
    ): Promise<{ attachmentId: AttachmentId; mediaType: never; bytes: number }> {
      this.saved.push(input.data.byteLength)
      return Promise.resolve({
        attachmentId: brandString<AttachmentId>(`sha256:${'b'.repeat(64)}`),
        mediaType: input.mediaType as never,
        bytes: input.data.byteLength,
      })
    }
  }

  it('validates the whole batch before committing any member and keeps input order', async () => {
    const store = new AudioStore(new Context())
    const refs = await store.saveAudios([
      { data: new Uint8Array(1), mediaType: 'audio/wav' },
      { data: new Uint8Array(2), mediaType: 'audio/mpeg' },
    ])
    expect(refs.map(ref => ref.bytes)).toEqual([1, 2])
    expect(store.saved).toEqual([1, 2])
  })

  it('refuses an over-count batch, an over-byte batch, and an unaccepted container', async () => {
    const store = new AudioStore(new Context())
    await expect(store.saveAudios([
      { data: new Uint8Array(1), mediaType: 'audio/wav' },
      { data: new Uint8Array(1), mediaType: 'audio/wav' },
      { data: new Uint8Array(1), mediaType: 'audio/wav' },
    ])).rejects.toMatchObject({ code: 'TOO_MANY_AUDIOS' })
    await expect(store.saveAudios([
      { data: new Uint8Array(1024), mediaType: 'audio/wav' },
      { data: new Uint8Array(1024), mediaType: 'audio/wav' },
      { data: new Uint8Array(1), mediaType: 'audio/wav' },
    ])).rejects.toMatchObject({ code: 'TOO_MANY_AUDIOS' })
    AudioStore.policy = { maxAudioBytes: 1024, maxAudiosPerMessage: 4, maxMessageAudioBytes: 1 }
    await expect(store.saveAudios([
      { data: new Uint8Array(2), mediaType: 'audio/wav' },
    ])).rejects.toMatchObject({ code: 'AUDIOS_TOO_LARGE' })
    AudioStore.policy = { maxAudioBytes: 1024, maxAudiosPerMessage: 4, maxMessageAudioBytes: 2048 }
    await expect(store.saveAudios([
      { data: new Uint8Array(1), mediaType: 'audio/opus' as never },
    ])).rejects.toMatchObject({ code: 'UNSUPPORTED_AUDIO_TYPE' })
    // A refused batch starts no write.
    expect(store.saved).toEqual([])
  })
})

describe('AttachmentStore file admission', () => {
  it('decodes encoded files through the service and exposes attachment errors', async () => {
    const store = new RecordingFileStore(new Context())

    await expect(store.admitEncodedFile({ data: 'AQID', name: 'notes.bin' })).resolves.toMatchObject({
      name: 'notes.bin',
      bytes: 3,
    })
    expect(store.fileInput).toEqual({ data: Uint8Array.of(1, 2, 3), name: 'notes.bin' })
    expect(store.isAttachmentError(new AttachmentError('disk failed', 'ATTACHMENT_WRITE_FAILED'))).toBe(true)
    expect(store.isAttachmentError(new Error('unknown failure'))).toBe(false)
  })
})

describe('isImageAdmissionError', () => {
  it('separates caller-correctable image admission failures from storage faults', () => {
    expect(isImageAdmissionError(new AttachmentError('bad bytes', 'INVALID_IMAGE'))).toBe(true)
    expect(isImageAdmissionError(new AttachmentError('bad base64', 'INVALID_IMAGE_BASE64'))).toBe(true)
    expect(isImageAdmissionError(new AttachmentError('too many', 'TOO_MANY_IMAGES'))).toBe(true)
    expect(isImageAdmissionError(Object.assign(new Error('foreign policy error'), { code: 'IMAGE_TOO_LARGE' }))).toBe(true)
    expect(isImageAdmissionError(new AttachmentError('corrupt object', 'ATTACHMENT_CORRUPT'))).toBe(false)
    expect(isImageAdmissionError(new AttachmentError('disk failed', 'ATTACHMENT_WRITE_FAILED'))).toBe(false)
    expect(isImageAdmissionError(new Error('unknown failure'))).toBe(false)
  })
})

describe('AttachmentError', () => {
  it('is a HarnessError that keeps its literal name and attachment code', () => {
    const cause = new Error('disk full')
    const error = new AttachmentError('disk failed', 'ATTACHMENT_WRITE_FAILED', { cause })
    expect(error).toBeInstanceOf(HarnessError)
    expect(error).toMatchObject({ name: 'AttachmentError', code: 'ATTACHMENT_WRITE_FAILED', message: 'disk failed', cause })
  })
})

describe('isAttachmentError', () => {
  it('recognizes attachment failures from another package installation by code', () => {
    expect(isAttachmentError(new AttachmentError('bad base64', 'INVALID_FILE_BASE64'))).toBe(true)
    expect(isAttachmentError(Object.assign(new Error('foreign storage error'), {
      code: 'ATTACHMENT_WRITE_FAILED',
    }))).toBe(true)
    expect(isAttachmentError(Object.assign(new Error('other failure'), { code: 'OTHER' }))).toBe(false)
    expect(isAttachmentError({ code: 'ATTACHMENT_WRITE_FAILED' })).toBe(false)
  })
})
