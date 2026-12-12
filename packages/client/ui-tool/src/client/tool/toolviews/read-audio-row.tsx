// read_audio toolview registrant: the keyed toolview hole for the read_audio
// tool. The row composes the shared read-family assembly and feeds it the durable
// recording references as ToolRow's `audio` card material, so each player renders
// through the Tool-owned `tool.call.audio` slot inside the collapsed-by-default
// expanded body — the same unified interaction every other card row has. The
// attachment presentation plugin fills that slot; the tool layer only ever
// supplies the references and the Gateway-authorized loader it received from the
// chat node.
//
// Claiming the `read_audio` key suppresses the generic fallback for EVERY
// read_audio result, so this component must cover all of the tool's shapes, not
// only the happy one: a running call (no result yet), a settled recording, a
// refusal (a text-only route, a missing attachment service, an unreadable file),
// and a cancelled call. Each of those settles without an `audio` card, and the
// row falls back to its text body for them.
//
// Like the read card, the recording card is result-side only: a call carries no
// content until `execute` returns, so a running read_audio shows the summary row
// alone.

import { toolFileInject } from '../file-menu.ts'
import type { Context } from '@deepseek-ai/cordis'
import { audioCardModel } from '../models/audio-card-model.ts'
import { readFamilyRow, type ReadAudioRowProps } from './read-family-row.tsx'
import { CONVERSATION_NS as NS } from '../../locale.ts'

/**
 * read_audio row: the read-family chrome with the durably committed recordings
 * as the row's collapsed-by-default card body, rendered through the
 * `tool.call.audio` slot this entry declares.
 */
export function ReadAudioRow(props: ReadAudioRowProps) {
  const { block, renderSlot, loadAudio } = props
  const { getTriggerProps } = props.useContextMenu()
  return readFamilyRow(props, {
    audio: audioCardModel(block),
    renderSlot,
    loadAudio,
  }, getTriggerProps)
}

/**
 * The read_audio row as a plain registrant plugin following the atomic Tool-view
 * declaration across independent activation and reload lifetimes. Declaring
 * `tool.call.audio` as a child slot authorizes this entry's `renderSlot` to
 * dispatch the players.
 */
export const readAudioToolview = {
  name: 'read-audio-toolview',
  inject: ['slots', 'sessions'],
  /**
   * Register the read_audio row into the Tool-owned keyed view slot.
   * @param ctx - registrant context (disposal rides ctx.effect inside slots.register).
   */
  apply(ctx: Context): void {
    ctx.slots.inject('tool.call.toolview', () =>
      ctx.slots.register({
        name: 'tool.call.toolview',
        key: 'read_audio',
        locale: NS,
        inject: toolFileInject(ctx),
        children: { 'tool.call.audio': { kind: 'single', scope: 'session' } },
      }, ReadAudioRow))
  },
}
