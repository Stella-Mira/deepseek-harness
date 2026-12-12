/** Container-signature detection for recordings: every accepted container and every refusal. */
import { describe, expect, it } from 'vitest'
import { sniffAudioMediaType } from '../src/audio-signature.ts'

function ascii(value: string): Uint8Array {
  return Uint8Array.from(value, character => character.charCodeAt(0))
}

/** One RIFF header whose form field is the given four characters. */
function riff(form: string): Uint8Array {
  return Uint8Array.from([...ascii('RIFF'), 0x00, 0x00, 0x00, 0x00, ...ascii(form), 0x00])
}

describe('sniffAudioMediaType', () => {
  it('identifies every accepted container from its signature', () => {
    expect(sniffAudioMediaType(riff('WAVE'))).toBe('audio/wav')
    expect(sniffAudioMediaType(Uint8Array.from([0x1a, 0x45, 0xdf, 0xa3, 0x9f]))).toBe('audio/webm')
    expect(sniffAudioMediaType(Uint8Array.from([0x49, 0x44, 0x33, 0x04]))).toBe('audio/mpeg')
    expect(sniffAudioMediaType(ascii('fLaC\u0000\u0000'))).toBe('audio/flac')
    expect(sniffAudioMediaType(ascii('OggS\u0000\u0002'))).toBe('audio/ogg')
    expect(sniffAudioMediaType(Uint8Array.from([0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70]))).toBe('audio/mp4')
    expect(sniffAudioMediaType(Uint8Array.from([0xff, 0xf1, 0x50, 0x80]))).toBe('audio/aac')
    expect(sniffAudioMediaType(Uint8Array.from([0xff, 0xfb, 0x90, 0x64]))).toBe('audio/mpeg')
  })

  it('refuses other RIFF containers, unknown bytes, and incomplete signatures', () => {
    expect(sniffAudioMediaType(riff('AVI '))).toBeUndefined()
    expect(sniffAudioMediaType(ascii('RIFF\0\0'))).toBeUndefined()
    expect(sniffAudioMediaType(ascii('plain text, not a recording'))).toBeUndefined()
    expect(sniffAudioMediaType(new Uint8Array())).toBeUndefined()
    expect(sniffAudioMediaType(Uint8Array.from([0xff]))).toBeUndefined()
    // Two bytes already carry a complete MPEG frame sync.
    expect(sniffAudioMediaType(Uint8Array.from([0xff, 0xfb]))).toBe('audio/mpeg')
    expect(sniffAudioMediaType(ascii('fLa'))).toBeUndefined()
    expect(sniffAudioMediaType(ascii('Ogg'))).toBeUndefined()
    expect(sniffAudioMediaType(Uint8Array.from([0, 0, 0]))).toBeUndefined()
    expect(sniffAudioMediaType(Uint8Array.from([0, 0, 0, 0, 0x66, 0x74, 0x79]))).toBeUndefined()
  })
})
