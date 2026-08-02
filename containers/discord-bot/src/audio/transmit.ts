import { PassThrough, Transform } from "node:stream";
import {
  AudioPlayer,
  AudioPlayerStatus,
  AudioResource,
  createAudioPlayer,
  createAudioResource,
  NoSubscriberBehavior,
  StreamType,
  VoiceConnection,
} from "@discordjs/voice";
import prism from "prism-media";
import { createLogger } from "../logger.js";
import { Resampler } from "./resampler.js";

const log = createLogger("transmit");

export const OUT_FRAME_BYTES = 3840; // 20 ms of s16le stereo @ 48 kHz

// Model -> Discord bound. Steady state hovers at ~2-5 frames (drain rate
// equals model production rate); the cap must also absorb the ~1 s voice-
// connection join window at session start (the bot joins on first audio and
// buffers the greeting until the UDP socket is ready).
const OUTPUT_QUEUE_FRAMES = 100; // 2 s ceiling
const FRAME_MS = 20;

export interface TransmitDebugHooks {
  /** Called with every Opus packet the pipeline encodes (diagnostics). */
  onOpus?: (packet: Buffer) => void;
  /** Called once with the Opus resource stream (replaces the player as consumer). */
  onResource?: (stream: NodeJS.ReadableStream) => void;
  /** Skip player.play() (diagnostics): the caller consumes the resource stream itself. */
  noPlayer?: boolean;
}

/**
 * Transmit pipeline: model output (24 kHz mono s16le frames) -> persistent
 * FFmpeg resampler (-> 48 kHz stereo) -> Opus encoder -> AudioResource ->
 * AudioPlayer subscribed once per voice connection.
 *
 * Keeps the resource alive for the entire session; inserts silence frames
 * when the model is temporarily silent so the Discord transmit path stays
 * established. Bounded queue: on overflow the OLDEST whole 20 ms frame is
 * dropped and counted.
 */
export class TransmitPipeline {
  readonly player: AudioPlayer;
  private resource: AudioResource;
  private resampler: Resampler;
  private encoder: Transform;
  private stream: PassThrough;
  private queue: Buffer[] = [];
  private droppedFrames = 0;
  private scheduler: NodeJS.Timeout | null = null;
  private stopped = false;
  private frameCounter = 0;
  private paused = false;
  private speaking = true;
  private silentTicks = 0;
  // RMS below this = silence; after this many consecutive silent 20 ms
  // frames the player is paused (stops packet flow, clears the Discord
  // speaking flag). A direct setSpeaking(false) is insufficient: the
  // connection re-enables speaking on every sent packet.
  private readonly SILENCE_RMS = 200;
  private readonly SPEAKING_OFF_AFTER = 8; // 160 ms

  constructor(private connection: VoiceConnection, private debug?: TransmitDebugHooks) {
    this.player = createAudioPlayer({
      behaviors: {
        noSubscriber: NoSubscriberBehavior.Play,
        // The model stream is effectively infinite; transient pipeline
        // stalls (resampler/encoder backpressure) must never let the
        // default 5-missed-frames (100 ms) rule kill playback permanently.
        maxMissedFrames: 250,
      },
    });
    this.resampler = new Resampler({
      inRate: 24000,
      inChannels: 1,
      outRate: 48000,
      outChannels: 2,
    });
    this.encoder = new prism.opus.Encoder({ rate: 48000, channels: 2, frameSize: 960 });
    // ffmpeg may exit mid-session (e.g., during teardown); pipe writes then
    // raise EPIPE on the encoder/stream. Swallow so the process never dies
    // on an unhandled 'error' event.
    this.encoder.on("error", () => {});
    this.stream = new PassThrough({ objectMode: true, highWaterMark: 512 });
    this.stream.on("error", () => {});
    this.resource = createAudioResource(this.stream, { inputType: StreamType.Opus });
    this.debug?.onResource?.(this.stream);

    this.player.on("error", (err) => {
      log.error({ err: err.message }, "audio player error");
    });
    this.player.on("stateChange", (oldState, newState) => {
      log.info(
        { old: oldState.status, new: newState.status, missed: (newState as { missedFrames?: number }).missedFrames },
        "player state change",
      );
    });
  }

  start() {
    this.connection.subscribe(this.player);
    // ffmpeg (24k mono) -> opus encoder -> resource stream
    const enc = this.encoder as prism.opus.Encoder;
    if (this.debug?.onOpus) {
      this.resampler.stdout.pipe(this.encoder).pipe(this.stream);
      enc.on("data", (pkt: Buffer) => this.debug!.onOpus?.(pkt));
      // The original pipe is still the only writer to `this.stream`; the
      // listener above just observes encoded packets.
    } else {
      this.resampler.stdout.pipe(this.encoder).pipe(this.stream);
    }
    this.player.play(this.resource);
    if (this.debug?.noPlayer) {
      this.player.stop(true);
    }

    // 20 ms monotonic scheduler with drift correction.
    let next = Date.now() + FRAME_MS;
    this.scheduler = setInterval(() => {
      next += FRAME_MS;
      if (next < Date.now() - 50) next = Date.now() + FRAME_MS;
      this.tick();
    }, FRAME_MS);
    this.scheduler.unref();
    log.info("transmit pipeline started (player subscribed, resource alive)");
  }

  /** Push one 24 kHz mono frame (960 bytes) of model output. */
  pushFrame(frame: Buffer) {
    if (this.stopped) return;
    if (this.queue.length >= OUTPUT_QUEUE_FRAMES) {
      this.queue.shift();
      this.droppedFrames++;
      log.warn({ dropped_frames: this.droppedFrames }, "transmit queue overflow, dropped oldest");
    }
    this.queue.push(frame);
  }

  /** Drop any packets still buffered in the resource stream (stale silence). */
  private flushStream() {
    try {
      let chunk: Buffer | null;
      while ((chunk = this.stream.read() as Buffer | null) !== null) {
        // discard
      }
    } catch {
      /* stream may be destroyed */
    }
  }

  /** RMS of a 20 ms s16le mono 24 kHz frame. */
  private isSilent(frame: Buffer): boolean {
    let sumSq = 0;
    const n = Math.floor(frame.length / 2);
    for (let i = 0; i < n; i++) {
      const s = frame.readInt16LE(i * 2);
      sumSq += s * s;
    }
    return Math.sqrt(sumSq / n) < this.SILENCE_RMS;
  }

  get stats() {
    return { queue_frames: this.queue.length, dropped_frames: this.droppedFrames, frames: this.frameCounter };
  }

  private tick() {
    if (this.stopped) return;
    // While the player is paused (speaking=false), skip any queued silence
    // so speech is not delayed by stale silence when the model resumes.
    if (!this.speaking) {
      while (this.queue.length && this.isSilent(this.queue[0])) this.queue.shift();
    }
    const frame = this.queue.length ? this.queue.shift()! : Buffer.alloc(960);
    // Toggle the Discord speaking flag with actual audio activity.
    const silent = this.isSilent(frame);
    if (silent) {
      this.silentTicks++;
      if (this.speaking && this.silentTicks >= this.SPEAKING_OFF_AFTER) {
        this.speaking = false;
        this.flushStream();
        try {
          this.player.pause();
        } catch {
          /* not playing yet */
        }
      }
      // While paused, do NOT feed the resampler: the player isn't reading,
      // so the stream would fill and backpressure the whole pipeline into a
      // deadlock (queue overflow + missed resume).
      if (!this.speaking) return;
    } else {
      this.silentTicks = 0;
      if (!this.speaking) {
        this.speaking = true;
        // Discard anything buffered while paused so speech is not delayed.
        this.flushStream();
        try {
          this.player.unpause();
        } catch {
          /* not paused */
        }
      }
    }
    if (this.paused) return; // stdin full; waiting for drain (bounded pipeline)
    try {
      const ok = this.resampler.write(frame);
      if (!ok) {
        // ffmpeg's stdin is full: pause writes until it drains so the
        // pipeline latency stays bounded. Without this, writes pile up
        // unboundedly, ffmpeg's output stalls, and the player starves.
        this.paused = true;
        this.resampler.drain().then(() => {
          this.paused = false;
        }).catch(() => {});
      }
      this.frameCounter++;
    } catch (e) {
      log.error({ err: (e as Error).message }, "transmit write failed");
    }
  }

  async stop() {
    if (this.stopped) return;
    this.stopped = true;
    if (this.scheduler) clearInterval(this.scheduler);
    this.scheduler = null;
    this.resampler.close();
    try {
      this.encoder.end();
    } catch {
      /* ignore */
    }
    try {
      this.stream.end();
    } catch {
      /* ignore */
    }
    if (this.player.state.status !== AudioPlayerStatus.Idle) {
      this.player.stop(true);
    }
    this.connection.destroy();
  }
}
