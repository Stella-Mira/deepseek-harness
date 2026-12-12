/**
 * Verbatim content-addressed local recording storage. A recording is stored
 * byte-for-byte under its sha256 digest, with one hard-linked alias carrying
 * the container extension the stored media type names, so a model or tool that
 * receives the host path can decode it without consulting the reference.
 * @module @deepseek-ai/dsh-attachment-local/audio
 */

import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { AttachmentError, sniffAudioMediaType } from '@deepseek-ai/dsh-attachment'
import type { AttachmentId } from '@deepseek-ai/dsh-attachment/types'
import { brandString } from '@deepseek-ai/dsh-brand'
import type {
  AudioAttachmentLimits,
  AudioAttachmentRef,
  AudioMediaType,
  SaveAudioAttachment,
  StoredAudioAttachment,
} from '@deepseek-ai/dsh-attachment'
import { fileLeafName } from './file-store.ts'
import { publishImmutableAlias, publishImmutableObject } from './store.ts'

const ID_PATTERN = /^sha256:([a-f0-9]{64})$/

/**
 * File extension of each accepted container, used for the stored alias leaf name.
 * Partial because a reference may arrive from a foreign or corrupt log whose
 * media type this build does not accept.
 */
const EXTENSIONS: Readonly<Partial<Record<AudioMediaType, string>>> = {
  'audio/wav': '.wav',
  'audio/mpeg': '.mp3',
  'audio/mp4': '.m4a',
  'audio/aac': '.aac',
  'audio/ogg': '.ogg',
  'audio/flac': '.flac',
  'audio/webm': '.webm',
}

function digest(data: Uint8Array): string {
  return createHash('sha256').update(data).digest('hex')
}

/** Validate one recording reference and return its digest and alias extension. */
function inspectReference(ref: AudioAttachmentRef): { sha256: string; extension: string } {
  const match = ID_PATTERN.exec(String(ref.attachmentId))
  const extension = EXTENSIONS[ref.mediaType]
  if (match?.[1] === undefined || extension === undefined) {
    throw new AttachmentError('Recording attachment reference is invalid.', 'INVALID_ATTACHMENT_REF')
  }
  return { sha256: match[1], extension }
}

/** Canonical object path shared by every alias for one digest. */
function audioObjectPath(root: string, sha256: string): string {
  return join(root, 'audio-objects', sha256.slice(0, 2), sha256)
}

/**
 * Derive the absolute alias path for one stored recording.
 * @param root - absolute `DSH_HOME/attachments/v1` root.
 * @param ref - durable recording reference.
 * @returns provider-local path ending in the container extension, without reading the object.
 * @throws an AttachmentError when the reference digest or media type is invalid.
 */
export function storedAudioPath(root: string, ref: AudioAttachmentRef): string {
  const { sha256, extension } = inspectReference(ref)
  return join(root, 'audio', sha256.slice(0, 2), `${sha256}${extension}`)
}

/**
 * Commit one recording byte-for-byte below a versioned attachment root.
 * @param root - absolute `DSH_HOME/attachments/v1` root.
 * @param input - exact bytes, declared container, and optional display name.
 * @param limits - deployment policy for accepted containers and byte length.
 * @returns the durable content-addressed recording reference.
 * @throws AttachmentError for an unaccepted container, an empty or oversized
 *   recording, and a declared container its own bytes do not match.
 */
export async function saveAudioVerbatim(
  root: string,
  input: SaveAudioAttachment,
  limits: AudioAttachmentLimits,
): Promise<AudioAttachmentRef> {
  if (!limits.mediaTypes.includes(input.mediaType)) {
    throw new AttachmentError(`Recording container ${input.mediaType} is not accepted by this deployment.`, 'UNSUPPORTED_AUDIO_TYPE')
  }
  if (input.data.byteLength === 0) throw new AttachmentError('Recording is empty.', 'INVALID_AUDIO')
  if (input.data.byteLength > limits.maxAudioBytes) {
    throw new AttachmentError('Recording exceeds the configured recording-byte limit.', 'AUDIO_TOO_LARGE')
  }
  const detected = sniffAudioMediaType(input.data)
  if (detected === undefined) {
    throw new AttachmentError('Recording bytes match no accepted container signature.', 'INVALID_AUDIO')
  }
  if (detected !== input.mediaType) {
    throw new AttachmentError('Declared recording container does not match its bytes.', 'AUDIO_TYPE_MISMATCH')
  }
  const sha256 = digest(input.data)
  const ref: AudioAttachmentRef = {
    attachmentId: brandString<AttachmentId>(`sha256:${sha256}`),
    mediaType: input.mediaType,
    bytes: input.data.byteLength,
    ...input.name === undefined ? {} : { name: fileLeafName(input.name) },
  }
  const objectPath = audioObjectPath(root, sha256)
  await publishImmutableObject(root, objectPath, input.data, sha256)
  await publishImmutableAlias(root, objectPath, storedAudioPath(root, ref), sha256)
  return ref
}

/**
 * Read one stored recording and verify its digest, byte length, and container.
 * @param root - absolute `DSH_HOME/attachments/v1` root.
 * @param ref - durable recording reference from the session log.
 * @param signal - optional cancellation for the filesystem read.
 * @returns the exact stored bytes and their reference.
 * @throws AttachmentError when the object is missing, unreadable, or inconsistent with its reference.
 */
export async function readAudioVerbatim(
  root: string,
  ref: AudioAttachmentRef,
  signal?: AbortSignal,
): Promise<StoredAudioAttachment> {
  signal?.throwIfAborted()
  const { sha256 } = inspectReference(ref)
  let data: Uint8Array
  try {
    data = new Uint8Array(await readFile(storedAudioPath(root, ref), { signal }))
  } catch (error) {
    signal?.throwIfAborted()
    if (error instanceof Error && 'code' in error && error.code === 'ENOENT') {
      throw new AttachmentError('Recording attachment object is missing.', 'ATTACHMENT_NOT_FOUND')
    }
    throw new AttachmentError('Unable to read recording attachment.', 'ATTACHMENT_READ_FAILED', { cause: error })
  }
  signal?.throwIfAborted()
  if (digest(data) !== sha256 || data.byteLength !== ref.bytes || sniffAudioMediaType(data) !== ref.mediaType) {
    throw new AttachmentError('Stored recording failed integrity verification.', 'ATTACHMENT_CORRUPT')
  }
  return { ref, data }
}
