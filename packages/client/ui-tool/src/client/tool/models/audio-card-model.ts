/** Pure recording-card derivation from raw result content and metadata. @module */
import type { AttachmentId } from '@deepseek-ai/dsh-attachment/types'
import type { AudioAttachmentRef, AudioMediaType } from '@deepseek-ai/dsh-attachment'
import type { ToolCallBlock } from './tool-call-model.ts'
import { parsedToolCall } from './raw-tool-call.ts'

/**
 * The recording-card material one settled call contributes: the read path plus
 * the durable references the attachment slot renders as players.
 *
 * The bytes are not here. `attachmentId` is opaque and provider-owned, so a UI
 * resolves it to a Gateway-authorized URL at render time; this model never parses
 * it nor derives a path from it.
 */
export interface AudioCardModel {
  /** The resolved path as recorded, unshortened; the row summary already shows the short form. */
  path: string
  /** The durable recordings this result returned, in result order. */
  recordings: readonly { readonly attachment: AudioAttachmentRef }[]
  /**
   * Text blocks other than the model-facing envelope (for example, text a
   * post-execute hook appended), joined in order; null when there are none.
   * The envelope itself is not repeated: its path and recording facts are already
   * `path` and `recordings`.
   */
  extraText: string | null
}

/**
 * The persisted `presentationMeta` this card reads: the resolved display path only
 * (the value `read_audio` persisted from its target's display path, not the
 * author-typed `file_path` argument).
 *
 * Root calls persist it; a nested call (a read_audio dispatched from inside
 * run_code) settles without `meta`, so the card falls back to the call's own
 * `file_path` argument for the path.
 *
 * The attachment reference deliberately does NOT come from here. The settled
 * `content` already carries the audio block with its complete reference, so
 * reading the reference from `meta` too would keep two copies of one fact — and a
 * `tools/post-execute` hook that legitimately replaces the result content would
 * leave the stale `meta` copy behind, playing a recording the result no longer
 * returns. `path` is the one fact `content` does not carry.
 */
interface AudioMeta {
  path: string
}

/**
 * Whether a wire value is a usable byte measure.
 * @param value - unvalidated wire value.
 * @returns true when it is a positive integer.
 */
function positiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0
}

/** The envelope `formatAudioReadOutput` writes, matched by shape. */
const AUDIO_ENVELOPE = /^<path>[^\n]*<\/path>\n<type>audio<\/type>\n<content>\n[\s\S]*\n<\/content>$/u

/** The containers a durable audio block may claim; anything else declines.
 *  Hand-written mirror of `AudioMediaType` from dsh-attachment — the wire
 *  boundary needs a runtime check and feature plugins must not import values
 *  from each other; a new member added there must be added here too, or the
 *  decline point below silently degrades that recording to the generic card. */
const AUDIO_MEDIA_TYPES: ReadonlySet<AudioMediaType> = new Set([
  'audio/wav', 'audio/mpeg', 'audio/mp4', 'audio/aac', 'audio/ogg', 'audio/flac', 'audio/webm',
])

/** Runtime membership check; the cast is safe because the set holds exactly the seven members. */
function isAudioMediaType(value: string): value is AudioMediaType {
  return AUDIO_MEDIA_TYPES.has(value as AudioMediaType)
}

/**
 * Narrow the persisted metadata, defensively. Every field arrives unvalidated on
 * replay (an obsolete or hand-edited log reaches here), so any mismatch declines
 * to the generic card rather than throwing. An absent `meta` (a nested call
 * persists none) leaves the path to the call's own `file_path` argument.
 *
 * The attachment id is checked for existence only: it is opaque and
 * provider-owned, and consumers must not parse that representation, so
 * pattern-matching the local content-address form would reject a legitimate id
 * minted by an alternative store.
 * @param meta - persisted presentation metadata of unknown shape.
 * @returns the narrowed path, or null when it does not match.
 */
function audioMeta(meta: unknown): AudioMeta | null {
  if (typeof meta !== 'object' || meta === null || Array.isArray(meta)) return null
  const { path } = meta as Record<string, unknown>
  if (typeof path !== 'string' || path === '') return null
  return { path }
}

/**
 * Narrow every attachment reference carried by the result's audio blocks, in
 * order.
 *
 * The content is the single source of truth for the references: it is what the
 * tool actually returned and what a post-execute hook would replace together
 * with the rest of the content. Every field arrives unvalidated over the wire,
 * so any malformed audio block declines to the generic card rather than
 * rendering a partial player.
 *
 * The attachment id is checked for existence only — it is opaque and
 * provider-owned, so pattern-matching the local content-address form would reject
 * a legitimate id minted by an alternative store.
 * @param content - the settled result's content blocks.
 * @returns the narrowed references, or null when no valid audio block is present.
 */
function audioReferences(content: readonly unknown[]): AudioAttachmentRef[] | null {
  const refs: AudioAttachmentRef[] = []
  for (const part of content) {
    if (typeof part !== 'object' || part === null) continue
    const { type, attachment } = part as { type?: unknown; attachment?: unknown }
    if (type !== 'audio') continue
    if (typeof attachment !== 'object' || attachment === null || Array.isArray(attachment)) return null
    const { attachmentId, mediaType, bytes, name } = attachment as Record<string, unknown>
    if (typeof attachmentId !== 'string' || attachmentId === '') return null
    if (typeof mediaType !== 'string' || !isAudioMediaType(mediaType)) return null
    if (!positiveInteger(bytes)) return null
    if (name !== undefined && typeof name !== 'string') return null
    refs.push({
      attachmentId: attachmentId as AttachmentId,
      mediaType,
      bytes,
      ...name === undefined ? {} : { name },
    })
  }
  return refs.length > 0 ? refs : null
}

/**
 * Join the text blocks other than the recording envelope, in order. A
 * post-execute hook that appends further text blocks keeps them visible under
 * the player instead of being dropped.
 * @param content - the settled result's text blocks.
 * @returns the joined text, or null when there is none.
 */
function extraTexts(content: readonly { type: string; text?: string }[]): string | null {
  const parts = content.flatMap(part => part.type === 'text' && typeof part.text === 'string' && !AUDIO_ENVELOPE.test(part.text)
    ? [part.text]
    : [])
  return parts.length > 0 ? parts.join('\n') : null
}

/**
 * Whether the content carries only blocks the card consumes.
 *
 * `ContentBlock` is a merge-extensible union, so a post-execute hook could
 * append a block of a type this card does not render (reasoning, an extension
 * type, or a non-object). Rendering the card anyway would silently hide that
 * block, so anything beyond a well-formed text or audio object declines to the
 * generic card, which shows the flattened content.
 * @param content - the settled result's content blocks.
 * @returns true when every block is a text or audio object with usable fields.
 */
function fullyRendered(content: readonly unknown[]): boolean {
  return content.every((part) => {
    if (typeof part !== 'object' || part === null) return false
    const { type, text } = part as { type?: unknown; text?: unknown }
    return type === 'audio' || (type === 'text' && typeof text === 'string')
  })
}

/**
 * Derive a settled recording card after validating the call head, persisted
 * metadata (or its argument fallback), and the model-facing recording envelope.
 *
 * The card is result-side only: a call carries no content until `execute`
 * returns, so a running `read_audio` has none and this returns null for it.
 * Both root and nested calls settle as ToolResultNode. Historical nested
 * records without presentation metadata fall back to the call's own
 * `file_path` argument for the path.
 * @param block - running or settled Tool block.
 * @returns the recording-card props, or null for the generic path.
 */
export function audioCardModel(block: ToolCallBlock): AudioCardModel | null {
  // Result-side only: a running call is not a ToolResultNode and carries no
  // content, so it has no card here.
  if (!('kind' in block) || block.isError) return null
  const call = parsedToolCall(block)
  if (call?.name !== 'read_audio') return null
  const { file_path: filePath } = call.args
  if (typeof filePath !== 'string' || filePath.trim() === '') return null
  // Historical nested records without metadata use the authored file_path
  // for the path. A root call with missing or malformed meta declines —
  // malformed tool data falls back to the generic card, which shows the
  // flattened content rather than an author-typed path.
  const metaPath = audioMeta(block.meta)?.path
  const path = metaPath ?? (block.parentCallId !== undefined ? filePath : null)
  if (path === null) return null
  // The card renders only text and audio blocks; a block of any other type must
  // not be silently hidden, so the whole card declines to the generic form.
  if (!fullyRendered(block.content)) return null
  // The references come from the result's own audio blocks, the single source of
  // truth; `meta` contributes only the path, which the content does not carry.
  const refs = audioReferences(block.content)
  if (refs === null) return null
  // A result without the envelope is not a well-formed recording read.
  if (!block.content.some(part => part.type === 'text' && typeof part.text === 'string' && AUDIO_ENVELOPE.test(part.text))) return null
  return {
    path,
    recordings: refs.map(ref => ({ attachment: ref })),
    extraText: extraTexts(block.content),
  }
}
