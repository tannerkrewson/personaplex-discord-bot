import { EventEmitter } from "node:events";
import WebSocket from "ws";
import { loadConfig } from "./config.js";
import { createLogger } from "./logger.js";

const log = createLogger("persona-session");

export const FRAME_BYTES = 960; // 20 ms of s16le mono @ 24 kHz
export const FRAME_MS = 20;

// Bounded queues prevent slow model output from growing memory without limit.
export const INPUT_QUEUE_MS = 200; // Discord -> model
export const OUTPUT_QUEUE_MS = 300; // model -> Discord
export const INPUT_QUEUE_FRAMES = INPUT_QUEUE_MS / FRAME_MS;
export const OUTPUT_QUEUE_FRAMES = OUTPUT_QUEUE_MS / FRAME_MS;

export interface SessionMetrics {
  type: "metrics";
  input_queue_ms: number;
  output_queue_ms: number;
  model_step_ms: number;
  dropped_input_frames: number;
  dropped_output_frames: number;
  uptime_s?: number;
}

export interface PersonaSessionEvents {
  ready: () => void;
  /** One 20 ms PCM frame (960 bytes, s16le mono 24 kHz) of model output. */
  audio: (frame: Buffer) => void;
  text: (text: string) => void;
  metrics: (m: SessionMetrics) => void;
  /** Transport-level failure (dropped connection). Reconnect handled internally. */
  error: (err: Error) => void;
  closed: () => void;
}

export interface PersonaStartOptions {
  voice: string;
  textPrompt: string;
  seed: number;
}

/**
 * Client for the protocol-adapter WebSocket API (raw 24 kHz mono s16le PCM).
 * Maintains bounded input/output frame queues and reconnects with
 * exponential backoff (1 s -> 30 s). Never replays stale audio: queues are
 * reset on every reconnect.
 */
export class PersonaSession extends EventEmitter {
  private ws: WebSocket | null = null;
  private cfg = loadConfig();
  private startOpts: PersonaStartOptions;
  private closed = false;
  private reconnectDelay = 1000;
  private reconnectTimer: NodeJS.Timeout | null = null;
  private inputQueue: Buffer[] = [];
  private outputQueue: Buffer[] = [];
  private droppedInput = 0;
  private droppedOutput = 0;
  private ready = false;
  private pendingStart = false;
  private frameBuf = Buffer.alloc(0);
  private sendScheduled = false;
  private _sessionId = "";
  private startedAt = 0;

  constructor(startOpts?: Partial<PersonaStartOptions>) {
    super();
    this.startOpts = {
      voice: startOpts?.voice ?? this.cfg.PERSONAPLEX_VOICE,
      textPrompt: startOpts?.textPrompt ?? this.cfg.PERSONAPLEX_TEXT_PROMPT,
      seed: startOpts?.seed ?? this.cfg.PERSONAPLEX_SEED,
    };
  }

  get sessionId() {
    return this._sessionId;
  }

  get uptimeMs() {
    return this.startedAt ? Date.now() - this.startedAt : 0;
  }

  get isReady() {
    return this.ready;
  }

  start() {
    this.closed = false;
    this._sessionId = `${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}`;
    this.startedAt = Date.now();
    this.connect();
    return this;
  }

  /** Feed one 20 ms input frame (960 bytes). Drops oldest when over bound. */
  pushInputFrame(frame: Buffer) {
    if (!this.ready) return;
    if (this.inputQueue.length >= INPUT_QUEUE_FRAMES) {
      this.inputQueue.shift();
      this.droppedInput++;
      log.warn({ session_id: this._sessionId, direction: "in" }, "input queue overflow, dropped oldest frame");
    }
    this.inputQueue.push(frame);
    this.scheduleSend();
  }

  /** Feed arbitrary input PCM (fragmented/sized 960-byte frames are framed here). */
  pushInput(data: Buffer) {
    this.frameBuf = Buffer.concat([this.frameBuf, data]);
    while (this.frameBuf.length >= FRAME_BYTES) {
      const frame = this.frameBuf.subarray(0, FRAME_BYTES);
      this.frameBuf = this.frameBuf.subarray(FRAME_BYTES);
      this.pushInputFrame(Buffer.from(frame));
    }
  }

  /** Inject a silence frame (keeps the stream continuous). */
  pushSilence() {
    this.pushInputFrame(Buffer.alloc(FRAME_BYTES));
  }

  close() {
    this.closed = true;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
    this.inputQueue = [];
    this.outputQueue = [];
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        /* ignore */
      }
      this.ws = null;
    }
    this.emit("closed");
  }

  // -- internals -----------------------------------------------------------

  private connect() {
    if (this.closed) return;
    log.info({ session_id: this._sessionId, url: this.cfg.PERSONAPLEX_URL }, "connecting to protocol adapter");
    const ws = new WebSocket(this.cfg.PERSONAPLEX_URL);
    this.ws = ws;

    ws.on("open", () => {
      log.info({ session_id: this._sessionId }, "adapter socket open");
      this.sendStart();
    });

    ws.on("message", (data, isBinary) => this.handleMessage(data as Buffer, isBinary));

    ws.on("close", (code) => {
      log.warn({ session_id: this._sessionId, code }, "adapter connection closed");
      this.handleDisconnect();
    });

    ws.on("error", (err) => {
      log.warn({ session_id: this._sessionId, err: err.message }, "adapter socket error");
      this.emit("error", err);
      this.handleDisconnect();
    });
  }

  private sendStart() {
    const msg = JSON.stringify({
      type: "start",
      input_sample_rate: 24000,
      input_channels: 1,
      output_sample_rate: 24000,
      output_channels: 1,
      sample_format: "s16le",
      voice: this.startOpts.voice,
      text_prompt: this.startOpts.textPrompt,
      seed: this.startOpts.seed,
    });
    this.ws?.send(msg);
    this.pendingStart = true;
  }

  private handleMessage(data: Buffer, isBinary: boolean) {
    if (isBinary) {
      this.pushOutput(data);
      return;
    }
    let obj: Record<string, unknown>;
    try {
      obj = JSON.parse(data.toString("utf8"));
    } catch {
      return;
    }
    switch (obj.type) {
      case "ready": {
        this.ready = true;
        this.reconnectDelay = 1000;
        log.info({ session_id: this._sessionId }, "PersonaPlex session ready");
        this.emit("ready");
        break;
      }
      case "text":
        this.emit("text", String(obj.text ?? ""));
        break;
      case "metrics":
        this.emit("metrics", obj as unknown as SessionMetrics);
        break;
      default:
        log.debug({ obj }, "unhandled adapter message");
    }
  }

  private pushOutput(data: Buffer) {
    if (this.outputQueue.length >= OUTPUT_QUEUE_FRAMES) {
      this.outputQueue.shift();
      this.droppedOutput++;
      log.warn({ session_id: this._sessionId, direction: "out" }, "output queue overflow, dropped oldest frame");
    }
    this.outputQueue.push(Buffer.from(data));
    this.drainOutput();
  }

  private drainOutput() {
    // Send queued frames to listeners synchronously.
    while (this.outputQueue.length) {
      const frame = this.outputQueue.shift();
      if (frame) this.emit("audio", frame);
    }
  }

  private scheduleSend() {
    if (this.sendScheduled) return;
    this.sendScheduled = true;
    setImmediate(() => {
      this.sendScheduled = false;
      this.flushInput();
    });
  }

  private flushInput() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const frames = this.inputQueue;
    this.inputQueue = [];
    for (const f of frames) {
      try {
        this.ws.send(f);
      } catch {
        this.inputQueue.unshift(...frames);
        break;
      }
    }
  }

  private handleDisconnect() {
    this.ready = false;
    this.pendingStart = false;
    // Reset queue state before reconnect; never replay stale audio.
    this.inputQueue = [];
    this.outputQueue = [];
    if (this.closed) return;
    const delay = this.reconnectDelay;
    this.reconnectDelay = Math.min(this.reconnectDelay * 2, 30_000);
    log.info({ session_id: this._sessionId, delay }, "scheduling reconnect");
    this.reconnectTimer = setTimeout(() => this.connect(), delay);
  }
}
