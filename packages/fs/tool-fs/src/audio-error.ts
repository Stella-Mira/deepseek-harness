/** Typed `read_audio` failures. @module @deepseek-ai/dsh-tool-fs/src/audio-error */

import { HarnessError } from '@deepseek-ai/dsh-error'

/**
 * Every `read_audio` failure the tool classifies itself, before the attachment store sees the bytes:
 *
 * - `MODEL_DOES_NOT_SUPPORT_AUDIO`: the calling route does not declare audio input; switch to an audio-capable model.
 * - `AUDIO_UNSUPPORTED_FORMAT`: the extension, the file signature, or the deployment's accepted containers
 *   exclude the format; convert the file to an accepted container or read another file.
 *
 * Failures the attachment store classifies keep their `AttachmentError` codes.
 */
export const AUDIO_INPUT_ERROR_CODES = [
  'MODEL_DOES_NOT_SUPPORT_AUDIO',
  'AUDIO_UNSUPPORTED_FORMAT',
] as const

/** One `read_audio` failure code. */
export type AudioInputErrorCode = typeof AUDIO_INPUT_ERROR_CODES[number]

/** Typed `read_audio` failure; `code` is one of {@link AUDIO_INPUT_ERROR_CODES}. */
export class AudioInputError extends HarnessError {
  override readonly code: AudioInputErrorCode

  /**
   * @param message - model-facing refusal naming the path and the safe next step.
   * @param code - stable failure code.
   * @param options - standard `cause` chaining.
   */
  constructor(message: string, code: AudioInputErrorCode, options?: ErrorOptions) {
    super(message, code, options)
    this.name = 'AudioInputError'
    this.code = code
  }
}
