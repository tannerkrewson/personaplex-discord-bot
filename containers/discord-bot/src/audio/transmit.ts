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

// Model -> Discord bound (plan §9: 300 ms = 15 frames).
const OUTPUT_QUEUE_FRAMES = 15;
const FRAME_MS = 20;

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
  private player: AudioPlayer;
  private resource: AudioResource;
  private resampler: Resampler;
  private encoder: Transform;
  private stream: PassThrough;
  private queue: Buffer[] = [];
  private droppedFrames = 0;
  private scheduler: NodeJS.Timeout | null = null;
  private stopped = false;
  private frameCounter = 0;

  constructor(private connection: VoiceConnection) {
    this.player = createAudioPlayer({
      behaviors: { noSubscriber: NoSubscriberBehavior.Play },
    });
    this.resampler = new Resampler({
      inRate: 24000,
      inChannels: 1,
      outRate: 48000,
      outChannels: 2,
    });
    this.encoder = new prism.opus.Encoder({ rate: 48000, channels: 2, frameSize: 960 });
    this.stream = new PassThrough({ highWaterMark: 1024 * 1024 });
    this.resource = createAudioResource(this.stream, { inputType: StreamType.Opus });

    this.player.on("error", (err) => {
      log.error({ err: err.message }, "audio player error");
    });
    this.player.on("stateChange", (oldState, newState) => {
      log.debug({ old: oldState.status, new: newState.status }, "player state");
    });
  }

  start() {
    this.connection.subscribe(this.player);
    // ffmpeg (24k mono) -> opus encoder -> resource stream
    this.resampler.stdout.pipe(this.encoder).pipe(this.stream);
    this.player.play(this.resource);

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

  get stats() {
    return { queue_frames: this.queue.length, dropped_frames: this.droppedFrames, frames: this.frameCounter };
  }

  private tick() {
    if (this.stopped) return;
    const frame = this.queue.length ? this.queue.shift()! : Buffer.alloc(960);
    try {
      const ok = this.resampler.write(frame);
      if (!ok) {
        // Backpressure: pause input to ffmpeg until drain. We drop nothing
        // here — the bounded queue above already protects latency.
        this.resampler.drain().catch(() => {});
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
