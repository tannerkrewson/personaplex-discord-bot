import { spawn, execFileSync, ChildProcessWithoutNullStreams } from "node:child_process";
import { createLogger } from "../logger.js";

const log = createLogger("resampler");

export interface ResampleArgs {
  /** Input PCM format fed to stdin. */
  inRate: number;
  inChannels: number;
  /** Output PCM format read from stdout. */
  outRate: number;
  outChannels: number;
  sampleFormat?: "s16le";
}

/**
 * One persistent FFmpeg resampler process per session (spawned once, reused
 * for the whole session). Never spawn one per audio packet.
 */
export class Resampler {
  readonly stdout: NodeJS.ReadableStream;
  private proc: ChildProcessWithoutNullStreams | null = null;

  /** Writable side for feeding PCM into ffmpeg. */
  get stdin(): NodeJS.WritableStream {
    if (!this.proc) throw new Error("resampler is not running");
    return this.proc.stdin as unknown as NodeJS.WritableStream;
  }
  private closed = false;
  private onExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | null = null;

  constructor(private args: ResampleArgs) {
    const { inRate, inChannels, outRate, outChannels, sampleFormat = "s16le" } = args;
    this.proc = spawn(
      "ffmpeg",
      [
        "-hide_banner",
        "-loglevel", "error",
        "-f", sampleFormat,
        "-ar", String(inRate),
        "-ac", String(inChannels),
        "-i", "pipe:0",
        "-f", sampleFormat,
        "-ar", String(outRate),
        "-ac", String(outChannels),
        "-acodec", "pcm_s16le",
        "pipe:1",
      ],
      { stdio: ["pipe", "pipe", "pipe"] },
    );
    this.stdout = this.proc.stdout;
    // ffmpeg can exit while a pipe is still writing (teardown, killed
    // process): without a handler the EPIPE 'error' event crashes the bot.
    this.proc.stdin.on("error", (e: Error) => {
      log.debug({ err: e.message }, "resampler stdin error");
    });
    this.proc.stdout.on("error", (e: Error) => {
      log.debug({ err: e.message }, "resampler stdout error");
    });
    this.proc.stderr.on("data", (d: Buffer) => {
      const s = d.toString("utf8").trim();
      if (s) log.debug({ stderr: s }, "ffmpeg");
    });
    this.proc.on("exit", (code, signal) => {
      log.warn({ code, signal }, "ffmpeg resampler exited");
      this.proc = null;
      if (this.onExit) this.onExit(code, signal);
    });
  }

  /** Returns false when backpressure should pause the caller. */
  write(data: Buffer | string): boolean {
    if (!this.proc || this.proc.stdin.destroyed) {
      throw new Error("resampler is not running");
    }
    return this.proc.stdin.write(data);
  }

  /** Backpressure: resolves when stdin drains. */
  drain(): Promise<void> {
    if (!this.proc) return Promise.resolve();
    return new Promise((resolve) => {
      this.proc!.stdin.once("drain", () => resolve());
    });
  }

  /** End stdin (EOF) so ffmpeg flushes buffered output. */
  endInput() {
    if (this.proc && !this.proc.stdin.destroyed) {
      try {
        this.proc.stdin.end();
      } catch {
        /* ignore */
      }
    }
  }

  onExitCb(cb: (code: number | null, signal: NodeJS.Signals | null) => void) {
    this.onExit = cb;
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    if (this.proc) {
      try {
        this.proc.stdin.end();
        setTimeout(() => {
          if (this.proc && this.proc.exitCode === null) this.proc.kill("SIGKILL");
        }, 2000).unref();
      } catch {
        /* ignore */
      }
    }
  }
}

/** Checks that ffmpeg exists on PATH. */
export function checkFfmpeg(): { ok: boolean; version?: string; error?: string } {
  try {
    const out = execFileSync("ffmpeg", ["-version"], { encoding: "utf8", timeout: 10_000 });
    const version = out.split("\n")[0];
    return { ok: true, version };
  } catch (e) {
    return { ok: false, error: (e as Error).message };
  }
}
