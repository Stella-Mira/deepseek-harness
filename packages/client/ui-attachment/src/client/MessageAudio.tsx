// MessageAudio: the default rendering of one durable recording in a tool card.
//
// The recording's bytes never reach this component: it receives the opaque
// reference and a Gateway-authorized loader, resolves one browser URL through
// that loader (adopting a cached one synchronously when the loader has it), and
// hands the URL to a native audio element. Native controls carry the browser's
// own localized labels, so this component owns no product copy.
//
// Loading is a resource read with a retry, which is why the state is local. The
// URL itself belongs to the Session's attachment cache, which revokes it when the
// binding is released, so this element never revokes a URL another occurrence may
// still display. A failed read leaves the row's own path and size text in place
// instead of adding a second error surface.

import { useEffect, useMemo, useState } from 'react'
import type { MessageAudioOwnerProps } from '@deepseek-ai/dsh-client-ui-conversation/client'
import css from './MessageAudio.module.css'

/**
 * Render one durable recording as a native audio player.
 * @param props.attachment - durable recording reference whose bytes the loader resolves.
 * @param props.loadAudio - Gateway-authorized recording URL loader.
 * @returns the player, or nothing while the first read is pending or after it failed.
 */
export function MessageAudio({ attachment, loadAudio }: MessageAudioOwnerProps) {
  // A cached URL removes the round trip on replay and on re-expansion.
  const cached = useMemo(() => loadAudio.peek?.(attachment) ?? null, [loadAudio, attachment])
  const [loaded, setLoaded] = useState<string | null>(cached)
  const [failed, setFailed] = useState(false)
  // Retry re-arms the load effect below, so every attempt shares one code path.
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (cached !== null) return
    let active = true
    setFailed(false)
    loadAudio(attachment).then((url) => {
      if (active) setLoaded(url)
    }, () => {
      if (active) setFailed(true)
    })
    return () => { active = false }
  }, [attachment, cached, loadAudio, attempt])

  if (loaded === null) {
    return failed
      ? (
        <button type="button" className={css.retry} onClick={() => { setAttempt(value => value + 1) }}>
          {attachment.name ?? attachment.mediaType}
        </button>
      )
      : null
  }
  return (
    <audio
      className={css.player}
      controls
      preload="metadata"
      src={loaded}
      data-attachment-id={String(attachment.attachmentId)}
    />
  )
}
