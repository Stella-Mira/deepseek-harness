// @vitest-environment jsdom
// The default recording slot: one durable reference plus its Gateway-authorized
// loader resolved into a native audio element, with a cached URL adopting
// synchronously and a failed read leaving a retry behind.

import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { AttachmentId, AudioAttachmentRef } from '@deepseek-ai/dsh-attachment/types'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { MessageAudioLoader } from '@deepseek-ai/dsh-client-ui-conversation/client'
import { MessageAudio } from '../src/client/MessageAudio.tsx'

afterEach(cleanup)

const attachment: AudioAttachmentRef = {
  attachmentId: brandString<AttachmentId>(`sha256:${'8'.repeat(64)}`),
  mediaType: 'audio/wav',
  bytes: 32_044,
  name: 'meeting.wav',
}

const named: AudioAttachmentRef = { ...attachment }
const unnamed: AudioAttachmentRef = { attachmentId: attachment.attachmentId, mediaType: 'audio/mpeg', bytes: 12 }

describe('MessageAudio', () => {
  it('plays a cached URL without a round trip', () => {
    const load: MessageAudioLoader = Object.assign(
      vi.fn((_attachment: AudioAttachmentRef) => Promise.reject(new Error('not called'))),
      { peek: () => 'blob:cached' },
    )
    const view = render(<MessageAudio attachment={named} loadAudio={load} />)
    const player = view.container.querySelector('audio')
    expect(player?.getAttribute('src')).toBe('blob:cached')
    expect(player?.getAttribute('preload')).toBe('metadata')
    expect(player?.hasAttribute('controls')).toBe(true)
    expect(player?.getAttribute('data-attachment-id')).toBe(String(named.attachmentId))
    expect(load).not.toHaveBeenCalled()
  })

  it('loads the recording when nothing is cached', async () => {
    let resolve: ((url: string) => void) | undefined
    const load: MessageAudioLoader = vi.fn(
      (_attachment: AudioAttachmentRef) => new Promise<string>((done) => { resolve = done }),
    )
    const view = render(<MessageAudio attachment={named} loadAudio={load} />)
    expect(view.container.querySelector('audio')).toBeNull()
    expect(load).toHaveBeenCalledExactlyOnceWith(named)
    await act(async () => { resolve?.('blob:loaded') })
    await waitFor(() => { expect(view.container.querySelector('audio')?.getAttribute('src')).toBe('blob:loaded') })
  })

  it('ignores a read that settles after the element unmounts', async () => {
    const success = Promise.withResolvers<string>()
    const loadOk: MessageAudioLoader = vi.fn((_attachment: AudioAttachmentRef) => success.promise)
    const view = render(<MessageAudio attachment={named} loadAudio={loadOk} />)
    view.unmount()
    await act(async () => { success.resolve('blob:late') })
    expect(loadOk).toHaveBeenCalledTimes(1)

    const failure = Promise.withResolvers<string>()
    const loadFailed: MessageAudioLoader = vi.fn((_attachment: AudioAttachmentRef) => failure.promise)
    const second = render(<MessageAudio attachment={named} loadAudio={loadFailed} />)
    second.unmount()
    await act(async () => { failure.reject(new Error('late failure')) })
    expect(loadFailed).toHaveBeenCalledTimes(1)
  })

  it('offers a retry named after the recording, and plays once it succeeds', async () => {
    let attempt = 0
    const load: MessageAudioLoader = vi.fn((_attachment: AudioAttachmentRef) => {
      attempt += 1
      return attempt === 1
        ? Promise.reject(new Error('read failed'))
        : Promise.resolve('blob:retried')
    })
    const view = render(<MessageAudio attachment={named} loadAudio={load} />)
    const retry = await view.findByRole('button')
    expect(retry.textContent).toBe('meeting.wav')
    expect(view.container.querySelector('audio')).toBeNull()
    await act(async () => { fireEvent.click(retry) })
    await waitFor(() => { expect(view.container.querySelector('audio')?.getAttribute('src')).toBe('blob:retried') })
    expect(load).toHaveBeenCalledTimes(2)
  })

  it('names the container when a failed read has no recording name', async () => {
    const load: MessageAudioLoader = vi.fn((_attachment: AudioAttachmentRef) => Promise.reject(new Error('read failed')))
    const view = render(<MessageAudio attachment={unnamed} loadAudio={load} />)
    const retry = await view.findByRole('button')
    expect(retry.textContent).toBe('audio/mpeg')
  })
})
