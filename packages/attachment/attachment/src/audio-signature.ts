/**
 * Container-signature detection for recordings. No decoder is involved: a
 * signature identifies the container a model route must be told, so a
 * deployment can refuse an unsupported one before storing bytes it cannot
 * interpret. Container content below the signature is never parsed.
 * @module @deepseek-ai/dsh-attachment/audio-signature
 */

import type { AudioMediaType } from './types.ts'

function asciiAt(data: Uint8Array, offset: number, length: number): string | undefined {
  if (data.byteLength < offset + length) return undefined
  let text = ''
  for (let index = 0; index < length; index += 1) text += String.fromCharCode(data[offset + index] as number)
  return text
}

function matchesBytes(data: Uint8Array, offset: number, expected: readonly number[]): boolean {
  if (data.byteLength < offset + expected.length) return false
  return expected.every((byte, index) => data[offset + index] === byte)
}

/** Whether one MPEG audio frame header starts at the buffer's first byte. */
function isMpegFrameSync(data: Uint8Array): boolean {
  const first = data[0]
  const second = data[1]
  if (first === undefined || second === undefined) return false
  return first === 0xff && (second & 0xe0) === 0xe0
}

/** Whether one ADTS AAC frame header starts at the buffer's first byte. */
function isAdtsFrameSync(data: Uint8Array): boolean {
  const first = data[0]
  const second = data[1]
  const third = data[2]
  if (first === undefined || second === undefined || third === undefined) return false
  return first === 0xff && (second & 0xf6) === 0xf0 && (third & 0x3c) !== 0
}

/**
 * Identify the recording container declared by one file's signature.
 * @param data - at least the leading bytes of the file.
 * @returns the detected container, or undefined when the bytes match no accepted signature.
 */
export function sniffAudioMediaType(data: Uint8Array): AudioMediaType | undefined {
  // RIFF is shared with other IFF containers, so only its WAVE form is a recording.
  if (matchesBytes(data, 0, [0x52, 0x49, 0x46, 0x46])) return asciiAt(data, 8, 4) === 'WAVE' ? 'audio/wav' : undefined
  if (matchesBytes(data, 0, [0x1a, 0x45, 0xdf, 0xa3])) return 'audio/webm'
  if (matchesBytes(data, 0, [0x49, 0x44, 0x33])) return 'audio/mpeg'
  if (asciiAt(data, 0, 4) === 'fLaC') return 'audio/flac'
  if (asciiAt(data, 0, 4) === 'OggS') return 'audio/ogg'
  if (asciiAt(data, 4, 4) === 'ftyp') return 'audio/mp4'
  // Frame-sync containers carry no ASCII signature; ADTS is checked first so
  // its 0xFFF header is not mistaken for a bare MPEG frame.
  if (isAdtsFrameSync(data)) return 'audio/aac'
  if (isMpegFrameSync(data)) return 'audio/mpeg'
  return undefined
}
