// The pi-ai audio projection: a harness recording becomes pi-ai audio content
// only on a request that carries the durable attachment service, and only in the
// roles pi-ai can replay. The wire mapping itself (`input_audio`) lives in the
// vendored pi-ai patch that `patches/@earendil-works__pi-ai@1.9.0.patch` records.

import { describe, expect, it, vi } from 'vitest'
import { brandString } from '@deepseek-ai/dsh-brand'
import { createAssistantMessage, createToolResultMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { ToolCallId } from '@deepseek-ai/dsh-llm'
import type { AttachmentId, AudioAttachmentRef, AttachmentStore, StoredAudioAttachment } from '@deepseek-ai/dsh-attachment'
import type { ContentBlock, GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import { toPiContext } from '../src/context.ts'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'audio-test': { kind: 'audio-test' }
  }
}

const recording: AudioAttachmentRef = {
  attachmentId: brandString<AttachmentId>(`sha256:${'c'.repeat(64)}`),
  mediaType: 'audio/wav',
  bytes: 4,
  name: 'meeting.wav',
}

const second: AudioAttachmentRef = {
  attachmentId: brandString<AttachmentId>(`sha256:${'d'.repeat(64)}`),
  mediaType: 'audio/mpeg',
  bytes: 2,
}

/** Store double plus the read spy the assertions hold. */
interface AudioStoreDouble {
  readonly store: AttachmentStore
  readonly read: ReturnType<typeof vi.fn<(ref: AudioAttachmentRef) => Promise<StoredAudioAttachment>>>
}

/** Store double: only the two members the audio path reads. */
function audioStore(
  read: (ref: AudioAttachmentRef) => Promise<StoredAudioAttachment> = ref => Promise.resolve({ ref, data: Uint8Array.of(1, 2, 3, 4) }),
  maxMessageAudioBytes = 0,
): AudioStoreDouble {
  const spy = vi.fn(read)
  return {
    store: {
      readAudio: spy,
      audioLimits: { maxAudioBytes: 0, maxAudiosPerMessage: 0, maxMessageAudioBytes, mediaTypes: [] },
    } as unknown as AttachmentStore,
    read: spy,
  }
}

const mediaContext = (double: AudioStoreDouble) => ({ attachments: double.store, resolveImageAccess: () => undefined })

function request(messages: GenerateOptions['messages']): GenerateOptions {
  return { provider: 'local-gemma', model: 'gemma-4-E4B-it', messages }
}

function user(content: ContentBlock[]): Message {
  return createUserMessage({ content, source: { kind: 'audio-test' } })
}

describe('pi-ai audio projection', () => {
  it('carries a user recording as pi-ai audio content with its container', async () => {
    const double = audioStore()
    const { read } = double
    const context = await toPiContext(request([
      user([{ type: 'text', text: 'listen' }, { type: 'audio', attachment: recording }]),
    ]), mediaContext(double))
    expect(context.messages).toEqual([{
      role: 'user',
      timestamp: 0,
      content: [
        { type: 'text', text: 'listen' },
        { type: 'audio', data: Buffer.from([1, 2, 3, 4]).toString('base64'), mimeType: 'audio/wav' },
      ],
    }])
    expect(read).toHaveBeenCalledExactlyOnceWith(recording, undefined)
  })

  it('carries a recording a tool result returned, which is the read_audio shape', async () => {
    const callId = brandString<ToolCallId>('read-audio-call')
    const double = audioStore()
    const context = await toPiContext(request([
      createAssistantMessage({
        content: [{ type: 'tool-call', id: callId, name: 'read_audio', arguments: '{"file_path":"meeting.wav"}' }],
        source: { provider: 'local-gemma', model: 'gemma-4-E4B-it' },
      }),
      createToolResultMessage({
        callId,
        content: [
          { type: 'text', text: '<path>meeting.wav</path>' },
          { type: 'audio', attachment: recording },
        ],
        isError: false,
      }),
    ]), mediaContext(double))
    expect(context.messages).toMatchObject([
      { role: 'assistant' },
      {
        role: 'toolResult',
        toolName: 'read_audio',
        content: [
          { type: 'text', text: '<path>meeting.wav</path>' },
          { type: 'audio', mimeType: 'audio/wav' },
        ],
      },
    ])
  })

  it('reads each distinct recording once and keeps the first-appearance order', async () => {
    const double = audioStore()
    const { read } = double
    const context = await toPiContext(request([
      user([{ type: 'audio', attachment: recording }, { type: 'audio', attachment: second }]),
      user([{ type: 'audio', attachment: recording }]),
    ]), mediaContext(double))
    expect(read).toHaveBeenCalledTimes(2)
    expect(context.messages).toHaveLength(2)
  })

  it('refuses a recording without the durable attachment service', () => {
    expect(() => toPiContext(request([
      user([{ type: 'audio', attachment: recording }]),
    ]))).toThrow(/audio input requires the durable attachment service/u)
  })

  it('refuses a recording outside a user or tool message', async () => {
    await expect(async () => toPiContext(request([
      createAssistantMessage({
        content: [{ type: 'audio', attachment: recording }],
        source: { provider: 'local-gemma', model: 'gemma-4-E4B-it' },
      }),
    ]), mediaContext(audioStore()))).rejects.toThrow(/in-history assistant message/u)
  })

  it('names an unnamed recording by its attachment id when the store cannot read it', async () => {
    const double = audioStore(() => Promise.reject(new Error('object missing')))
    await expect(toPiContext(request([
      user([{ type: 'audio', attachment: { attachmentId: recording.attachmentId, mediaType: recording.mediaType, bytes: recording.bytes } }]),
    ]), mediaContext(double))).rejects.toThrow(new RegExp(`could not read recording "${recording.attachmentId}"`, 'u'))
  })

  it('names the recording when the store cannot read it', async () => {
    const double = audioStore(() => Promise.reject(new Error('missing object')))
    await expect(toPiContext(request([
      user([{ type: 'audio', attachment: recording }]),
    ]), mediaContext(double))).rejects.toThrow(/could not read recording "meeting.wav": missing object/u)
  })

  it('reports a non-Error store rejection without inventing a message', async () => {
    // A store provider may reject with a non-Error value; the report must not invent a message.
    // oxlint-disable-next-line typescript/prefer-promise-reject-errors
    const double = audioStore(() => Promise.reject('object missing'))
    await expect(toPiContext(request([
      user([{ type: 'audio', attachment: recording }]),
    ]), mediaContext(double))).rejects.toThrow(/could not read recording "meeting.wav": object missing/u)
  })

  it('refuses a request whose recordings exceed the deployment byte ceiling', async () => {
    const double = audioStore(undefined, 6)
    await expect(toPiContext(request([
      user([{ type: 'audio', attachment: recording }, { type: 'audio', attachment: second }]),
    ]), mediaContext(double))).rejects.toThrow(/over the 6-byte deployment limit/u)
  })
})
