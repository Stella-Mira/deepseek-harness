// @vitest-environment jsdom
// The recording render intent on the web side: the pure audioCardModel derivation
// over a settled call's persisted metadata and raw envelope, and the chat tool row
// that consumes it — the keyed ReadAudioRow composing ToolRow with the recording
// card as its collapsed-by-default expanded body. Also pins the keyed 'read_audio'
// toolview registration (including its `tool.call.audio` child-slot declaration)
// and the text that stays readable when the attachment slot renders nothing.
//
// The recording card needs the same slot indirection the image card does: its
// bytes are a Gateway-authorized attachment, so the row cannot play them itself.

import { afterEach, describe, expect, it, vi } from 'vitest'
import { useDisclosure } from '@deepseek-ai/dsh-client-ui-chat/src/client/chat/use-disclosure.ts'
import { cleanup, fireEvent, render } from '@testing-library/react'
import { contextMenuHook, bindSnapshotSelector, makeTranslate } from '@deepseek-ai/dsh-client-test-runtime'
import { createSnapshotStore } from '@deepseek-ai/dsh-client-store'
import { zh as commonZh } from '@deepseek-ai/dsh-client-locale/src/locales/zh.ts'
import type { StartedToolCall, ToolResultNode } from '@deepseek-ai/dsh-client-ui-chat/client'
import type { SessionListState } from '@deepseek-ai/dsh-api-session-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { PropsRenderSlots } from '@deepseek-ai/dsh-client-ui-slots/client'
import type { MessageAudioLoader } from '@deepseek-ai/dsh-client-ui-conversation/client'
import { zh } from '@deepseek-ai/dsh-client-ui-conversation/src/client/locales.ts'
import { PartialArguments } from '@deepseek-ai/dsh-util-values'
import type { AttachmentId, AudioAttachmentRef } from '@deepseek-ai/dsh-attachment/types'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { ToolAudioOwnerProps, ToolTreeProps } from '../src/client/contract/slots.ts'
import { audioCardModel } from '../src/client/tool/models/audio-card-model.ts'
import { ReadAudioRow, readAudioToolview } from '../src/client/tool/toolviews/read-audio-row.tsx'

afterEach(cleanup)

const SID = 's1' as SessionId
const t: ToolTreeProps['t'] = makeTranslate(zh, commonZh)
const ARGS = '{"file_path":"clips/meeting.wav"}'

/** The envelope read_audio writes beside its audio block. */
const ENVELOPE = '<path>clips/meeting.wav</path>\n<type>audio</type>\n<content>\naudio/wav recording, 32044 bytes\n</content>'

/** The durable reference read_audio persists through presentationMeta. */
const sampleAudio: AudioAttachmentRef = {
  attachmentId: brandString<AttachmentId>('sha256:4ec3c2b1a9d7f8e6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a3928170612a'),
  mediaType: 'audio/wav',
  bytes: 32_044,
  name: 'meeting.wav',
}

/** The persisted presentationMeta payload: the path only. */
const audioMeta = (over?: Record<string, unknown>) => ({ path: 'clips/meeting.wav', ...over })

/** Result content with the audio block replaced, for reference-side cases. */
const withAudio = (attachment: unknown) => [
  { type: 'text', text: ENVELOPE },
  { type: 'audio', attachment },
]

const running = (over?: Partial<StartedToolCall>): StartedToolCall => {
  const argsRaw = over?.argsRaw ?? ARGS
  return {
    phase: 'start' as const, args: PartialArguments.fromText(argsRaw), callId: 'c1', name: 'read_audio', argsRaw,
    turn: 1, step: 1, time: 1_000, subCalls: [], ...over,
  }
}

/**
 * A settled read_audio node carrying the REAL content shape: [text envelope, audio
 * block]. A text-only fixture would hide that the row must not flatten the audio
 * block into JSON under the player.
 */
const settled = (over?: Partial<ToolResultNode>): ToolResultNode => {
  const call = over?.call === undefined ? { name: 'read_audio', argsRaw: ARGS } : over.call
  return {
    kind: 'tool-result', seq: 10, time: 2_000, callId: 'c1',
    name: call?.name ?? '', args: call === null ? PartialArguments.EMPTY : PartialArguments.fromText(call.argsRaw),
    call,
    callTime: 1_000,
    content: [
      { type: 'text', text: ENVELOPE },
      { type: 'audio', attachment: sampleAudio },
    ],
    isError: false,
    meta: audioMeta(), subCalls: [], ...over,
  }
}

/**
 * A renderSlot stub standing in for the attachment presentation plugin's
 * `tool.call.audio` player. The owner is the real `ToolAudioOwnerProps`.
 */
const stubRenderSlot = (): PropsRenderSlots<'tool.call.audio'>['renderSlot'] =>
  // The slot function is an intersection of generic signatures, which a Mock
  // cannot structurally satisfy; the stub only needs the call records.
  vi.fn((_key: 'tool.call.audio', owner: ToolAudioOwnerProps) => (
    <span data-audio-id={owner.attachment.attachmentId} data-audio-cid={owner.attachment.mediaType} />
  )) as never

/** Authenticated loader stand-in; the stub player never resolves it. */
const loadAudio: MessageAudioLoader = vi.fn(() => Promise.reject(new Error('not used')))

describe('audioCardModel', () => {
  it('derives the card from settled recording metadata and its raw envelope', () => {
    expect(audioCardModel(settled())).toEqual({
      path: 'clips/meeting.wav',
      recordings: [{ attachment: sampleAudio }],
      extraText: null,
    })
  })

  it('declines for a running call, a refused call, another tool, or an empty path argument', () => {
    expect(audioCardModel(running())).toBeNull()
    expect(audioCardModel(settled({ isError: true }))).toBeNull()
    expect(audioCardModel(settled({ call: { name: 'read_image', argsRaw: ARGS } }))).toBeNull()
    expect(audioCardModel(settled({ call: { name: 'read_audio', argsRaw: '{"file_path":"  "}' } }))).toBeNull()
  })

  it('falls back to the authored path for a nested call and declines a root call without metadata', () => {
    expect(audioCardModel(settled({ meta: undefined, parentCallId: 'parent' }))?.path).toBe('clips/meeting.wav')
    expect(audioCardModel(settled({ meta: undefined }))).toBeNull()
    expect(audioCardModel(settled({ meta: audioMeta({ path: '' }) }))).toBeNull()
    expect(audioCardModel(settled({ meta: 'not-an-object' }))).toBeNull()
  })

  it('declines a block the card cannot render instead of hiding it', () => {
    const content = [...settled().content, { type: 'reasoning', text: 'thinking' }]
    expect(audioCardModel(settled({ content } as never))).toBeNull()
  })

  it('declines malformed recording references and a missing envelope', () => {
    expect(audioCardModel(settled({ content: withAudio({ ...sampleAudio, attachmentId: '' }) } as never))).toBeNull()
    expect(audioCardModel(settled({ content: withAudio({ ...sampleAudio, mediaType: 'audio/opus' }) } as never))).toBeNull()
    expect(audioCardModel(settled({ content: withAudio({ ...sampleAudio, bytes: 0 }) } as never))).toBeNull()
    expect(audioCardModel(settled({ content: withAudio({ ...sampleAudio, name: 7 }) } as never))).toBeNull()
    expect(audioCardModel(settled({ content: withAudio([]) } as never))).toBeNull()
    expect(audioCardModel(settled({ content: [{ type: 'audio', attachment: sampleAudio }] } as never))).toBeNull()
  })

  it('keeps appended non-envelope text under the player', () => {
    const content = [...settled().content, { type: 'text', text: 'analysis: one speaker' }]
    expect(audioCardModel(settled({ content } as never))?.extraText).toBe('analysis: one speaker')
  })
})

describe('ReadAudioRow', () => {
  const list = () => createSnapshotStore<SessionListState>({
    ids: [SID],
    byId: { [SID]: { id: SID, displayTitle: 'r', running: false, blank: false, updatedAt: 0, cwd: '/w/app' } },
    current: SID,
    phase: 'ready',
    projectionsBySession: {}, jobsBySession: {},
    currentAddress: undefined,
  } as never)

  const rowProps = (
    block: StartedToolCall | ToolResultNode,
    renderSlot?: PropsRenderSlots<'tool.call.audio'>['renderSlot'],
    loader: MessageAudioLoader | null = loadAudio,
  ): Parameters<typeof ReadAudioRow>[0] => ({
    useDisclosure, callId: 'c1', toolName: 'read_audio',
    ...('kind' in block ? { phase: 'result' as const, block: block } : { phase: block.phase, block: block }),
    openFile: vi.fn(), renderSlot, loadAudio: loader ?? undefined,
    useContextMenu: contextMenuHook(), resolveFilePath: path => path,
    sessionId: SID, useSessions: bindSnapshotSelector(list()),
    t,
  } as Parameters<typeof ReadAudioRow>[0])

  const toggleRow = (view: { container: HTMLElement }) => {
    fireEvent.click(view.container.querySelector('[data-expandable]')!)
  }

  it('classifies read_audio into the read family so the row keeps its promises', () => {
    const openFile = vi.fn()
    const view = render(<ReadAudioRow {...rowProps(settled(), stubRenderSlot())} openFile={openFile} />)
    expect(view.container.querySelector('[data-variant]')?.getAttribute('data-variant')).toBe('read')
    expect(view.container.textContent).toContain('读取录音')
    const link = view.container.querySelector('button[class*="fileLink"]')
    expect(link).not.toBeNull()
    fireEvent.click(link!)
    expect(openFile).toHaveBeenCalledWith('clips/meeting.wav')
  })

  it('expands to the player, dispatched through the tool-owned recording slot', () => {
    const renderSlot = stubRenderSlot()
    const view = render(<ReadAudioRow {...rowProps(settled(), renderSlot)} />)
    expect(renderSlot).not.toHaveBeenCalled()
    toggleRow(view)
    expect(renderSlot).toHaveBeenCalledWith('tool.call.audio', { attachment: sampleAudio, loadAudio })
    expect(view.container.querySelector(`[data-audio-id="${sampleAudio.attachmentId}"]`)).not.toBeNull()
  })

  it('never prints the raw attachment object under the player', () => {
    const view = render(<ReadAudioRow {...rowProps(settled(), stubRenderSlot())} />)
    toggleRow(view)
    const text = view.container.textContent ?? ''
    expect(text).not.toContain('"attachmentId"')
    expect(text).not.toContain('"type": "audio"')
    expect(text).not.toContain('<path>')
    expect(text).not.toContain('audio/wav recording')
  })

  it('shows the full path once, then the container and size, under the player', () => {
    const view = render(<ReadAudioRow {...rowProps(settled({ meta: audioMeta({ path: '/w/app/clips/meeting.wav' }) }), stubRenderSlot())} />)
    toggleRow(view)
    const lines = [...view.container.querySelectorAll('[class*="imageMeta"] > div')].map(line => line.textContent)
    expect(lines).toEqual(['/w/app/clips/meeting.wav', 'audio/wav，32044 字节'])
  })

  it('keeps appended non-envelope text under the player', () => {
    const view = render(<ReadAudioRow {...rowProps(settled({
      content: [...settled().content, { type: 'text', text: 'analysis: one speaker' }],
    } as never), stubRenderSlot())} />)
    toggleRow(view)
    expect(view.container.textContent).toContain('analysis: one speaker')
  })

  it('keeps the result text readable when the attachment slot renders nothing', () => {
    const emptySlot = vi.fn(() => null)
    const view = render(<ReadAudioRow {...rowProps(settled(), emptySlot as never)} />)
    toggleRow(view)
    expect(emptySlot).toHaveBeenCalled()
    expect(view.container.textContent).toContain('audio/wav，32044 字节')
  })

  it('degrades to the text body when neither the slot nor the loader is supplied', () => {
    const withoutSlot = render(<ReadAudioRow {...rowProps(settled(), undefined)} />)
    toggleRow(withoutSlot)
    expect(withoutSlot.container.querySelector('[data-audio-id]')).toBeNull()
    cleanup()
    const withoutLoader = render(<ReadAudioRow {...rowProps(settled(), stubRenderSlot(), null)} />)
    toggleRow(withoutLoader)
    expect(withoutLoader.container.querySelector('[data-audio-id]')).toBeNull()
  })

  it('a running call renders the summary row alone', () => {
    const renderSlot = stubRenderSlot()
    render(<ReadAudioRow {...rowProps(running(), renderSlot)} />)
    expect(renderSlot).not.toHaveBeenCalled()
  })

  it('a refusal renders its error without a recording card', () => {
    const renderSlot = stubRenderSlot()
    const view = render(<ReadAudioRow {...rowProps(settled({
      isError: true,
      meta: undefined,
      content: [{ type: 'text', text: 'Error: model "x" does not declare audio input' }],
    } as never), renderSlot)} />)
    expect(renderSlot).not.toHaveBeenCalled()
    expect(view.container.textContent).toContain('does not declare audio input')
  })

  it('registers under the read_audio key of the keyed toolview slot, declaring the recording slot', () => {
    const registered: { name: unknown; key?: unknown; children?: unknown }[] = []
    const ctx = { slots: {
      inject: (_name: string, callback: () => () => void) => callback(),
      register: (options: { name: unknown; key?: unknown; children?: unknown }) => {
        registered.push(options)
        return () => undefined
      },
    } } as never
    // The registrant only reads `slots`, so the fixture stands in for the
    // widened Cordis context.
    readAudioToolview.apply(ctx)
    expect(registered).toMatchObject([{
      name: 'tool.call.toolview',
      key: 'read_audio',
      locale: 'conversation',
      children: { 'tool.call.audio': { kind: 'single', scope: 'session' } },
    }])
    expect(readAudioToolview.inject).toEqual(['slots', 'sessions'])
  })
})
