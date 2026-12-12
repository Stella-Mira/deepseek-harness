/**
 * The model-facing `read_audio` tool commits a WAV/MP3/M4A/AAC/OGG/FLAC/WebM
 * recording and returns the recording itself to an audio-capable model route.
 * A path without a file extension is identified from its container signature,
 * while the attachment store's own admission stays authoritative. The files of
 * the call's execution host (`ctx.fs` locally) own path resolution and read
 * access; names only declare the container.
 *
 * The route gate is deliberately stricter than the host upload preflight, and
 * symmetric with `read_image`: an audio-reading tool is useful only when the
 * exact calling route can inspect its result, so an unknown capability refuses
 * instead of relying on an adapter failure after filesystem and attachment work.
 * @module @deepseek-ai/dsh-tool-fs/src/read-audio
 */

import { basename, extname } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import { AttachmentError, sniffAudioMediaType } from '@deepseek-ai/dsh-attachment'
import type { AttachmentStore, AudioAttachmentRef, AudioMediaType } from '@deepseek-ai/dsh-attachment'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import { defineTool, ToolArgsError, ToolContextUnavailableError } from '@deepseek-ai/dsh-tools'
import type { GenericCallView, ToolExecution } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-fs'
import { assertNever } from '@deepseek-ai/dsh-util-values'
import { AudioInputError } from './audio-error.ts'
import { resolveRegularReadTarget } from './read-target.ts'
import type { CallFileSelection } from './exec-host.ts'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { AttachmentId } from '@deepseek-ai/dsh-attachment'

/** Extensions `read_audio` accepts; container-signature validation at the attachment service stays authoritative. */
const AUDIO_EXTENSIONS: Readonly<Record<string, AudioMediaType>> = {
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
  '.aac': 'audio/aac',
  '.ogg': 'audio/ogg',
  '.oga': 'audio/ogg',
  '.opus': 'audio/ogg',
  '.flac': 'audio/flac',
  '.webm': 'audio/webm',
}

const AUDIO_VALUE_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: true,
  properties: {
    attachmentId: { type: 'string', required: true },
    mediaType: {
      type: 'string',
      enum: ['audio/wav', 'audio/mpeg', 'audio/mp4', 'audio/aac', 'audio/ogg', 'audio/flac', 'audio/webm'],
      required: true,
    },
    bytes: { type: 'integer', required: true },
    name: { type: 'string' },
  },
} as const

/** The structured outcome declared by the `read_audio` output schema. */
export interface AudioReadValue {
  /** Canonical absolute path in the filesystem provider's execution world. */
  path: string
  audio: {
    attachmentId: string
    mediaType: AudioMediaType
    bytes: number
    name?: string
  }
}

/**
 * Map a model-supplied path to its declared recording container by extension.
 * @param filePath - the raw `file_path` argument (not yet resolved).
 * @returns the declared media type, or undefined when the path does not claim an accepted container.
 */
export function audioMediaTypeForPath(filePath: string): AudioMediaType | undefined {
  return AUDIO_EXTENSIONS[extname(filePath).toLowerCase()]
}

/**
 * Enforce the strict audio-capability gate for the calling route. Resolves the
 * session's latest routed provider/model (request header config, then agent
 * options) and requires the exact resolved route to declare `audio` input explicitly.
 * @param ctx - the plugin context used to resolve the optional `llm` service.
 * @param exec - the tool-execution context supplying the calling agent.
 * @param requestedPath - the raw, not-yet-resolved path rendered in refusal messages.
 * @throws ToolContextUnavailableError when no Agent route or `llm` service is available.
 * @throws AudioInputError `MODEL_DOES_NOT_SUPPORT_AUDIO` when the route does not declare audio input.
 */
export async function assertAudioCapableRoute(ctx: Context, exec: ToolExecution, requestedPath: string): Promise<void> {
  const routed = exec.agent?.session.requestHeader()?.config
  const provider = routed?.provider ?? exec.agent?.options.provider
  const model = routed?.model ?? exec.agent?.options.model
  const llm = ctx.get('llm')
  if (provider === undefined || model === undefined || llm === undefined) {
    throw new ToolContextUnavailableError(`cannot read "${requestedPath}" as audio: the current model route could not be resolved`)
  }
  const active = await llm.resolveModelInfo(provider, model, exec.signal)
  if (active.inputModalities === undefined || !active.inputModalities.includes('audio')) {
    throw new AudioInputError(
      `cannot read "${requestedPath}" as audio: model "${model}" does not declare audio input; switch to an audio-capable model to read recordings`,
      'MODEL_DOES_NOT_SUPPORT_AUDIO',
    )
  }
}

/** Refuse a container outside the deployment's accepted set, naming the offending path. */
function assertDeploymentAccepts(attachments: AttachmentStore, mediaType: AudioMediaType, displayPath: string): void {
  if (!attachments.audioLimits.mediaTypes.includes(mediaType)) {
    throw new AudioInputError(
      `cannot read "${displayPath}": ${mediaType} recordings are not accepted by this deployment`,
      'AUDIO_UNSUPPORTED_FORMAT',
    )
  }
}

/**
 * Re-brand a structured audio outcome into the durable attachment reference an
 * `AudioBlock` carries.
 * @param audio - the recording metadata from the output schema.
 * @returns the branded attachment reference.
 */
export function audioRefFromValue(audio: AudioReadValue['audio']): AudioAttachmentRef {
  return {
    attachmentId: brandString<AttachmentId>(audio.attachmentId),
    mediaType: audio.mediaType,
    bytes: audio.bytes,
    ...audio.name === undefined ? {} : { name: audio.name },
  }
}

/**
 * Format a recording read as the model-facing envelope beside its audio block.
 * @param displayPath - the backend-resolved path rendered in the envelope's `<path>` element.
 * @param audio - the recording metadata to summarize.
 * @returns the model-facing envelope; the recording itself rides the adjacent audio block.
 */
export function formatAudioReadOutput(displayPath: string, audio: AudioReadValue['audio']): string {
  return `<path>${displayPath}</path>
<type>audio</type>
<content>
${audio.mediaType} recording, ${audio.bytes} bytes
</content>`
}

/**
 * Project one structured recording read into its model-facing envelope and audio.
 * @param value - the audio-read outcome.
 * @returns the two content blocks used by native and nested dispatches.
 */
function audioReadContent(value: AudioReadValue): ContentBlock[] {
  return [
    { type: 'text', text: formatAudioReadOutput(value.path, value.audio) },
    { type: 'audio', attachment: audioRefFromValue(value.audio) },
  ]
}

/** Facts about one recording read that a save-failure report names. */
interface SaveFailureFacts {
  displayPath: string
  /** Lower-cased path extension; empty for an extension-less path. */
  extension: string
  mediaType: AudioMediaType
  /** Whether `mediaType` came from the container signature instead of the extension. */
  sniffed: boolean
}

/**
 * Add the read path and the next step to one `saveAudio` rejection. The attachment store
 * classifies its own failures, so an `AttachmentError` keeps its `name` and `code` and only
 * gains a message naming the file and remedy, with the original as `cause`; a code without
 * a remedy, and any value that is not an `AttachmentError`, passes through unchanged.
 * @param error - the value `saveAudio` rejected with.
 * @param attachments - the store whose limits the message names.
 * @param facts - the path and container facts the message names.
 * @returns the error to throw from the tool body.
 */
function saveFailure(error: unknown, attachments: AttachmentStore, facts: SaveFailureFacts): unknown {
  if (!(error instanceof AttachmentError)) return error
  const detail = saveFailureDetail(error, attachments, facts)
  return detail === undefined
    ? error
    : new AttachmentError(`cannot read "${facts.displayPath}": ${detail}`, error.code, { cause: error })
}

/** The model-facing remedy for one attachment rejection, or undefined when the store message stands. */
function saveFailureDetail(error: AttachmentError, attachments: AttachmentStore, facts: SaveFailureFacts): string | undefined {
  const { extension, mediaType, sniffed } = facts
  switch (error.code) {
    case 'UNSUPPORTED_AUDIO_TYPE':
      return `${mediaType} recordings are not accepted by this deployment`
    case 'AUDIO_TOO_LARGE':
      return `the recording exceeds the ${attachments.audioLimits.maxAudioBytes}-byte limit; split or shorten it and read the smaller file`
    case 'INVALID_AUDIO':
      return 'the bytes match no supported WAV/MP3/M4A/AAC/OGG/FLAC/WebM container; the file may be truncated or corrupt'
    case 'AUDIO_TYPE_MISMATCH':
      return sniffed
        ? `the file signature claims ${mediaType}, but the bytes do not match that container; the file may be corrupt`
        : `the ${extension} extension declares ${mediaType}, but the bytes use a different container; rename the file to match its actual format if it is WAV/MP3/M4A/AAC/OGG/FLAC/WebM, or convert it to one of those`
    case 'ATTACHMENT_AUDIO_UNSUPPORTED':
      return 'this deployment\'s attachment store cannot store recordings'
    case 'TOO_MANY_IMAGES':
    case 'IMAGES_TOO_LARGE':
    case 'UNSUPPORTED_IMAGE_TYPE':
    case 'INVALID_IMAGE_BASE64':
    case 'INVALID_IMAGE':
    case 'IMAGE_TYPE_MISMATCH':
    case 'IMAGE_TOO_LARGE':
    case 'IMAGE_TOO_MANY_PIXELS':
    case 'IMAGE_DIMENSION_TOO_LARGE':
    // A batch bound belongs to the seam's batch entry, not to this single-file read.
    case 'TOO_MANY_AUDIOS':
    case 'AUDIOS_TOO_LARGE':
    case 'INVALID_FILE_BASE64':
    case 'INVALID_ATTACHMENT_REF':
    case 'ATTACHMENT_CORRUPT':
    case 'ATTACHMENT_WRITE_FAILED':
    case 'ATTACHMENT_NOT_FOUND':
    case 'ATTACHMENT_READ_FAILED':
    case 'ATTACHMENT_PROJECTION_UNSUPPORTED':
    case 'IMAGE_REQUEST_TOO_LARGE':
    case 'ATTACHMENT_FILES_UNSUPPORTED':
      return undefined
    /* v8 ignore next -- Closed AttachmentErrorCode union; assertNever checks exhaustiveness at compile time. */
    default:
      return assertNever(error.code)
  }
}

/**
 * Register the `read_audio` tool into the given context. The composing plugin
 * owns the attachments gate: `src/index.ts` calls this inside
 * `ctx.inject(['attachments'], …)` so the tool exists only while a durable
 * store is mounted. Execution still re-checks `ctx.get('attachments')` for
 * direct callers and gates on the calling route's declared audio input.
 * @param ctx - the registration scope; execution uses the optional
 *   `attachments`/`llm` services.
 * @param selection - the plugin's selection of each call's files.
 */
export function applyReadAudioTool(ctx: Context, selection: CallFileSelection): void {
  ctx.tools.register(defineTool({
    name: 'read_audio',
    description: 'Read a WAV/MP3/M4A/AAC/OGG/FLAC/WebM file and return the recording itself to this conversation. '
      + 'Only an audio-capable model can hear it; a text-only route is refused instead of receiving bytes it cannot read. '
      + 'Large recordings are not downscaled; split them when a call is refused for size.',
    parameters: {
      file_path: { type: 'string', required: true, description: 'Path to the recording, resolved by the filesystem backend.' },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          path: { type: 'string', required: true, description: 'Canonical absolute path in the filesystem execution world.' },
          audio: AUDIO_VALUE_SCHEMA,
        },
      },
      render: (_args, value) => audioReadContent(value),
      // Persist the resolved path only. The attachment reference is NOT copied
      // here: the settled `content` already carries the audio block with the
      // complete reference, so a second copy would keep two records of one fact —
      // and a `tools/post-execute` hook that legitimately replaces the content
      // would leave the stale copy behind, showing a recording the result no
      // longer returns. The path needs its own structured record because the
      // content carries it only as model-facing envelope text, which the client
      // does not parse.
      presentationMeta: (_args, value) => ({ path: value.path }),
    },
    // Content-addressed attachment writes are idempotent, so concurrent reads
    // of the same file cannot conflict.
    isConcurrencySafe: () => true,
    host: 'bound',
    async execute(args, exec) {
      if (args.file_path.trim().length === 0) throw new ToolArgsError(['file_path must be a non-empty string'])

      // Every pre-read gate runs before any filesystem I/O so a refusal never
      // leaks partial reads or attachment writes. An extension-less path
      // declares no container, so only its signature and deployment media-type
      // checks wait for the bytes.
      const extension = extname(args.file_path).toLowerCase()
      const declared = audioMediaTypeForPath(args.file_path)
      if (declared === undefined && extension !== '') {
        throw new AudioInputError(
          `cannot read "${args.file_path}": the ${extension} extension does not declare a supported recording container; `
          + 'read_audio accepts WAV/MP3/M4A/AAC/OGG/FLAC/WebM files, including extension-less files in those formats',
          'AUDIO_UNSUPPORTED_FORMAT',
        )
      }
      const attachments = ctx.get('attachments')
      if (attachments === undefined) {
        throw new ToolContextUnavailableError(`cannot read "${args.file_path}" as audio: no attachment service is mounted`)
      }
      if (declared !== undefined) assertDeploymentAccepts(attachments, declared, args.file_path)
      await assertAudioCapableRoute(ctx, exec, args.file_path)

      const files = await selection.files(exec)
      const { target, info } = await resolveRegularReadTarget(ctx, files, exec, args.file_path)

      // The tool result is one message carrying one recording, so the
      // per-message aggregate bound applies beside the per-recording bound.
      const byteCap = Math.min(attachments.audioLimits.maxAudioBytes, attachments.audioLimits.maxMessageAudioBytes)
      const data = await files.fs.readBytes(target, exec.signal, byteCap)
      const mediaType = declared ?? sniffAudioMediaType(data)
      if (mediaType === undefined) {
        throw new AudioInputError(
          `cannot read "${target.displayPath}": the file content is not a supported recording container; `
          + 'read_audio accepts WAV/MP3/M4A/AAC/OGG/FLAC/WebM',
          'AUDIO_UNSUPPORTED_FORMAT',
        )
      }
      if (declared === undefined) assertDeploymentAccepts(attachments, mediaType, target.displayPath)
      // Persist before returning: the audio block must reference a durably
      // committed object by the time the tool/result event is appended.
      let ref: AudioAttachmentRef
      try {
        ref = await attachments.saveAudio({ data, mediaType, name: basename(target.displayPath) })
      } catch (error: unknown) {
        throw saveFailure(error, attachments, {
          displayPath: target.displayPath, extension, mediaType, sniffed: declared === undefined,
        })
      }
      ctx.emit('fs/observed', target, { kind: 'present', version: info.version }, exec)
      const value: AudioReadValue = {
        path: files.fs.processPath(target),
        audio: {
          attachmentId: ref.attachmentId,
          mediaType: ref.mediaType,
          bytes: ref.bytes,
          ...ref.name === undefined ? {} : { name: ref.name },
        },
      }
      return value
    },
    // Pure display: a generic card in the read family with a follow-along
    // location on the recording file.
    presentCall(args): GenericCallView {
      return {
        card: 'generic',
        title: `Read audio ${args.file_path}`,
        kind: 'read',
        locations: [{ path: args.file_path }],
      }
    },
  }))
}
