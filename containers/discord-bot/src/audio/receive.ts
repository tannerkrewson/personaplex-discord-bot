import { Readable } from "node:stream";
import {
  EndBehaviorType,
  VoiceConnection,
  VoiceReceiver,
} from "@discordjs/voice";
import prism from "prism-media";
import { createLogger } from "../logger.js";
import { SpeakerManager } from "../speaker-manager.js";
import { Resampler } from "./resampler.js";
import type { PersonaSession } from "../persona-session.js";

const log = createLogger("receive");

export const IN_FRAME_BYTES = 960; // 20 ms of s16le mono @ 24 kHz

interface UserStream {
  userId: string;
  stream: Readable | null;
  decoder: prism.opus.Decoder | null;
  piped: boolean;
}

/**
 * Receive pipeline: Discord Opus (48 kHz stereo) -> prism decoder ->
 * one persistent FFmpeg resampler per session (-> 24 kHz mono) ->
 * 960-byte frames -> PersonaPlex session.
 *
 * Only the active speaker's decoded stream is fed into the shared
 * resampler, implementing the one-active-speaker policy; everyone else is
 * ignored while the lock is held.
 */
export class ReceivePipeline {
  private users = new Map<string, UserStream>();
  private resampler: Resampler;
  private frameBuf = Buffer.alloc(0);
  private framesSent = 0;

  constructor(
    private connection: VoiceConnection,
    private session: PersonaSession,
    private speakers: SpeakerManager,
    private onFrame?: () => void,
  ) {
    this.resampler = new Resampler({
      inRate: 48000,
      inChannels: 2,
      outRate: 24000,
      outChannels: 1,
    });
    this.resampler.stdout.on("data", (chunk: Buffer) => this.handleResampled(chunk));
  }

  get receiver(): VoiceReceiver {
    return this.connection.receiver;
  }

  start() {
    this.resampler.onExitCb((code) => this.handleResamplerExit(code));
    // Speaking events drive the active-speaker policy.
    this.connection.receiver.speaking.on("start", (userId: string) => {
      this.onSpeakingStart(userId);
    });
    this.connection.receiver.speaking.on("end", (userId: string) => {
      this.onSpeakingEnd(userId);
    });
    log.info("receive pipeline started (one persistent resampler)");
  }

  private stopping = false;

  private handleResamplerExit(code: number | null) {
    if (this.stopping) return;
    log.error({ code }, "input resampler exited unexpectedly; re-creating");
    this.recreateResampler();
  }

  /** Replace the ffmpeg resampler and re-pipe any live user streams. */
  private recreateResampler() {
    try {
      this.resampler.close();
    } catch {
      /* ignore */
    }
    this.resampler = new Resampler({
      inRate: 48000,
      inChannels: 2,
      outRate: 24000,
      outChannels: 1,
    });
    this.resampler.stdout.on("data", (chunk: Buffer) => this.handleResampled(chunk));
    this.resampler.onExitCb((code) => this.handleResamplerExit(code));
    for (const u of this.users.values()) {
      if (u.decoder && u.piped && !u.decoder.destroyed) {
        u.decoder.pipe(this.resampler.stdin, { end: false });
      }
    }
    log.info("input resampler re-created");
  }

  private onSpeakingStart(userId: string) {
    if (!this.speakers.acceptStart(userId)) {
      log.debug({ user_id: userId }, "ignoring speaker (locked or bot)");
      return;
    }
    this.speakers.activate(userId);
    this.ensureStream(userId, /*piped=*/ true);
  }

  private onSpeakingEnd(userId: string) {
    this.speakers.noteStopped(userId);
  }

  private ensureStream(userId: string, piped: boolean) {
    let u = this.users.get(userId);
    if (!u) {
      u = { userId, stream: null, decoder: null, piped: false };
      this.users.set(userId, u);
    }
    if (u.stream && !u.stream.destroyed) {
      if (piped && !u.piped) {
        u.decoder!.pipe(this.resampler.stdin, { end: false });
        u.piped = true;
      }
      return;
    }
    log.info({ user_id: userId }, "subscribing user audio");
    const stream = this.connection.receiver.subscribe(userId, {
      end: { behavior: EndBehaviorType.AfterSilence, duration: 500 },
    });
    const decoder = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
    stream.pipe(decoder);
    if (piped) {
      decoder.pipe(this.resampler.stdin, { end: false });
      u.piped = true;
    }
    stream.on("end", () => {
      log.debug({ user_id: userId }, "user stream ended (silence)");
      u!.stream = null;
      u!.decoder = null;
      u!.piped = false;
      this.speakers.noteStreamEnded(userId);
    });
    stream.on("error", (e) => {
      log.warn({ user_id: userId, err: (e as Error).message }, "user stream error");
    });
    u.stream = stream;
    u.decoder = decoder;
  }

  private handleResampled(chunk: Buffer) {
    this.frameBuf = Buffer.concat([this.frameBuf, chunk]);
    while (this.frameBuf.length >= IN_FRAME_BYTES) {
      const frame = Buffer.from(this.frameBuf.subarray(0, IN_FRAME_BYTES));
      this.frameBuf = this.frameBuf.subarray(IN_FRAME_BYTES);
      // The resampler only ever receives PCM from the active speaker's
      // decoder, so every frame here belongs to them.
      if (this.speakers.activeSpeaker) {
        this.session.pushInputFrame(frame);
        this.framesSent++;
        this.onFrame?.();
      }
    }
  }

  get stats() {
    return { frames_sent: this.framesSent, subscribed: this.users.size };
  }

  stop() {
    this.stopping = true;
    for (const u of this.users.values()) {
      try {
        u.decoder?.destroy();
        u.stream?.destroy();
      } catch {
        /* ignore */
      }
    }
    this.users.clear();
    this.resampler.close();
  }
}
