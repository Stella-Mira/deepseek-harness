/**
 * Session-scoped durable attachment URL cache shared by Conversation targets.
 *
 * One instance serves one media kind: images (composer previews, chat
 * galleries, tool cards) and recordings (tool cards). The read belongs to the
 * Session face, so the cache never learns which RPC served the bytes.
 * @module @deepseek-ai/dsh-client-ui-conversation/client
 */
import type { Context } from '@deepseek-ai/cordis'
import type { AttachmentId, AudioAttachmentRef, ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import type { ISessions, SessionBinding, SessionFace } from '@deepseek-ai/dsh-api-session-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { RemoteResult } from '@deepseek-ai/dsh-typert-protocol'
import { bytesToBase64 } from '@deepseek-ai/dsh-util-crypto'
import { WeakMapWithValues } from '@deepseek-ai/dsh-util-values'

/** One durable reference the cache can turn into a browser URL. */
export interface CachedAttachmentRef {
  readonly attachmentId: AttachmentId
}

/** Successful bytes for one cached attachment, with the media type a Blob needs. */
export interface CachedAttachmentValue<TRef extends CachedAttachmentRef> {
  readonly attachment: TRef & { readonly mediaType: string }
  readonly data: Uint8Array<ArrayBuffer>
}

/** Cache behaviour one media kind parameterizes. */
export interface AttachmentUrlCacheOptions<TRef extends CachedAttachmentRef> {
  /** Media noun used in diagnostics and effect labels (`image`, `recording`). */
  readonly kind: string
  /** Read one attachment through the owning Session's gateway permission scope. */
  readonly read: (session: SessionFace, ref: TRef) => Promise<RemoteResult<CachedAttachmentValue<TRef>>>
}

interface UrlEntry<TRef extends CachedAttachmentRef> {
  readonly binding: SessionBinding
  readonly attachment: TRef
  current?: string
  pending: Promise<string>
}

/** Resolve durable Conversation attachments and release their browser URLs with Session scope. */
export class AttachmentUrlCache<TRef extends CachedAttachmentRef> {
  private readonly entries = new WeakMapWithValues<SessionBinding, Map<string, UrlEntry<TRef>>>()
  private readonly scopeDisposers = new WeakMapWithValues<SessionBinding, () => void>()
  private readonly urls = new Set<string>()
  private disposed = false

  /**
   * @param ctx - Owning ui-conversation fiber.
   * @param sessions - Session Controller object layer.
   * @param options - media noun and the Session read for this kind.
   */
  constructor(
    ctx: Context,
    private readonly sessions: ISessions,
    private readonly options: AttachmentUrlCacheOptions<TRef>,
  ) {
    ctx.effect(() => () => { this.dispose() }, `ui-conversation historical ${options.kind} cache`)
  }

  /**
   * Resolve and cache one stored attachment URL.
   * @param sessionId - Session binding that owns the cached URL lifetime.
   * @param attachment - Durable attachment reference.
   * @returns browser URL valid until the Session binding is released.
   */
  resolve(sessionId: SessionId, attachment: TRef): Promise<string> {
    if (this.disposed) return Promise.reject(new Error(`ui-conversation ${this.options.kind} cache is disposed`))
    const binding = this.sessions.binding(sessionId)
    if (binding === undefined) {
      return Promise.reject(new Error(`ui-conversation: unknown session "${sessionId}"`))
    }
    const entries = this.bindScope(binding)
    const key = attachment.attachmentId
    const cached = entries.get(key)
    if (cached !== undefined) return cached.pending
    const entry: UrlEntry<TRef> = {
      binding,
      attachment,
      pending: Promise.resolve(''),
    }
    entries.set(key, entry)
    entry.pending = this.loadCanonical(key, entry)
    return entry.pending
  }

  /**
   * Return an already-displayable URL without starting a read.
   * @param sessionId - Session binding that owns the cached URL lifetime.
   * @param attachment - Durable attachment reference.
   * @returns current preview or canonical URL when cached.
   */
  peek(sessionId: SessionId, attachment: TRef): string | undefined {
    const binding = this.sessions.binding(sessionId)
    return binding === undefined ? undefined : this.entries.get(binding)?.get(attachment.attachmentId)?.current
  }

  /**
   * Adopt a submission preview while fetching the durable admitted bytes.
   * The preview is available synchronously, then replaced and revoked when
   * the canonical attachment read completes.
   * @param sessionId - Session binding that owns the cached URL lifetime.
   * @param attachment - Durable attachment reference the URL temporarily displays.
   * @param url - browser URL to adopt.
   * @returns whether the cache took ownership.
   */
  seed(sessionId: SessionId, attachment: TRef, url: string): boolean {
    if (this.disposed) return false
    const binding = this.sessions.binding(sessionId)
    if (binding === undefined) return false
    const entries = this.bindScope(binding)
    const key = attachment.attachmentId
    if (entries.has(key)) return false
    const entry: UrlEntry<TRef> = {
      binding,
      attachment,
      current: url,
      pending: Promise.resolve(url),
    }
    this.urls.add(url)
    entries.set(key, entry)
    entry.pending = this.loadCanonical(key, entry).catch((error: unknown) => {
      if (entries.get(key) === entry && entry.current === url) {
        entries.delete(key)
        this.releaseUrl(url)
      }
      throw error
    })
    // Seed begins the durable read before a transcript image necessarily
    // mounts. Keep that legitimate no-consumer path from becoming an
    // unhandled rejection; resolve() still returns the rejecting promise.
    void entry.pending.catch(() => {})
    return true
  }

  private loadCanonical(key: string, entry: UrlEntry<TRef>): Promise<string> {
    return this.options.read(entry.binding.session, entry.attachment)
      .then((result) => {
        if (!result.ok) throw new Error(`${result.error.code}: ${result.error.message}`)
        this.assertLive(key, entry)
        let url: string
        if (typeof URL.createObjectURL !== 'function') {
          url = `data:${result.value.attachment.mediaType};base64,${bytesToBase64(result.value.data)}`
        } else {
          url = URL.createObjectURL(new Blob([result.value.data], { type: result.value.attachment.mediaType }))
        }
        this.assertLive(key, entry)
        this.urls.add(url)
        const previous = entry.current
        entry.current = url
        if (previous !== undefined && previous !== url) this.releaseUrl(previous)
        return url
      })
      .catch((error: unknown) => {
        const entries = this.entries.get(entry.binding)
        if (entries?.get(key) === entry && entry.current === undefined) entries.delete(key)
        throw error
      })
  }

  private assertLive(key: string, entry: UrlEntry<TRef>): void {
    if (this.disposed) throw new Error(`ui-conversation ${this.options.kind} cache was disposed before loading completed`)
    if (this.entries.get(entry.binding)?.get(key) !== entry) {
      throw new Error(`ui-conversation ${this.options.kind} scope was released before loading completed`)
    }
  }

  private bindScope(binding: SessionBinding): Map<string, UrlEntry<TRef>> {
    const existing = this.entries.get(binding)
    if (existing !== undefined) return existing
    const entries = new Map<string, UrlEntry<TRef>>()
    this.entries.set(binding, entries)
    const dispose = binding.ctx.effect(() => () => {
      this.scopeDisposers.delete(binding)
      this.release(binding, entries)
    }, `ui-conversation historical ${this.options.kind} scope`)
    const release = (): void => { void dispose() }
    this.scopeDisposers.set(binding, release)
    return entries
  }

  private release(binding: SessionBinding, entries: Map<string, UrlEntry<TRef>>): void {
    if (this.entries.get(binding) === entries) this.entries.delete(binding)
    for (const entry of entries.values()) {
      if (entry.current !== undefined) this.releaseUrl(entry.current)
    }
    entries.clear()
  }

  private releaseUrl(url: string): void {
    if (!this.urls.delete(url)) return
    revokeUrl(url)
  }

  private dispose(): void {
    if (this.disposed) return
    this.disposed = true
    for (const dispose of [...this.scopeDisposers.values]) dispose()
    this.scopeDisposers.clear()
    for (const url of this.urls) revokeUrl(url)
    this.urls.clear()
    for (const entries of this.entries.values) entries.clear()
    this.entries.clear()
  }
}

/** Resolve durable Conversation images, including composer submission previews. */
export class HistoricalImageCache extends AttachmentUrlCache<ImageAttachmentRef> {
  /**
   * @param ctx - Owning ui-conversation fiber.
   * @param sessions - Session Controller object layer.
   */
  constructor(ctx: Context, sessions: ISessions) {
    super(ctx, sessions, { kind: 'image', read: (session, ref) => session.readAttachment(ref) })
  }
}

/** Resolve durable Conversation recordings. */
export class HistoricalAudioCache extends AttachmentUrlCache<AudioAttachmentRef> {
  /**
   * @param ctx - Owning ui-conversation fiber.
   * @param sessions - Session Controller object layer.
   */
  constructor(ctx: Context, sessions: ISessions) {
    super(ctx, sessions, { kind: 'recording', read: (session, ref) => session.readAudioAttachment(ref) })
  }
}

function revokeUrl(url: string): void {
  if (url.startsWith('blob:')) URL.revokeObjectURL(url)
}
