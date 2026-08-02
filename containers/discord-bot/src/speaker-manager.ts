import { createLogger } from "./logger.js";

const log = createLogger("speakers");

/**
 * Active-speaker policy (plan §1):
 *   1. Ignore bots, including this bot.
 *   2. First human whose speaking event starts becomes the active speaker.
 *   3. Continue forwarding that member's audio while they speak.
 *   4. Release the lock after releaseMs without packets from that member.
 *   5. Ignore other speakers while the lock is held.
 *   6. Log speaker changes.
 *   7. Model output remains audible while the user speaks (full duplex —
 *      handled by the transmit pipeline, not here).
 *   8. Never feed the bot's own audio back (we never subscribe to it).
 */
export class SpeakerManager {
  private active: string | null = null;
  private releaseTimer: NodeJS.Timeout | null = null;
  private readonly releaseMs: number;
  private readonly ownUserId: string;
  private lastPacketAt = new Map<string, number>();
  private changes = 0;

  constructor(opts: { releaseMs: number; ownUserId: string; isBot?: (id: string) => boolean }) {
    this.releaseMs = opts.releaseMs;
    this.ownUserId = opts.ownUserId;
  }

  get activeSpeaker(): string | null {
    return this.active;
  }

  /** Called on a user's speaking start; returns whether they may become active. */
  acceptStart(userId: string): boolean {
    if (userId === this.ownUserId) return false;
    return this.active === null || this.active === userId;
  }

  /** Activate a user as the active speaker (only after acceptStart). */
  activate(userId: string) {
    if (this.active === userId) {
      this.cancelRelease();
      return;
    }
    this.active = userId;
    this.changes++;
    this.cancelRelease();
    log.info({ user_id: userId, changes: this.changes }, "active speaker set");
  }

  /** Note that a packet/frame was seen from this user (keeps lock warm). */
  notePacket(userId: string) {
    this.lastPacketAt.set(userId, Date.now());
  }

  /** The user stopped producing packets (speaking 'end'). */
  noteStopped(userId: string) {
    if (this.active !== userId) return;
    this.scheduleRelease(userId);
  }

  /** The user's subscribed stream ended (AfterSilence 500 ms). */
  noteStreamEnded(userId: string) {
    if (this.active !== userId) return;
    this.scheduleRelease(userId);
  }

  private scheduleRelease(userId: string) {
    if (this.releaseTimer) return; // already scheduled
    this.releaseTimer = setTimeout(() => {
      this.releaseTimer = null;
      if (this.active === userId) {
        log.info({ user_id: userId }, "active speaker released (silence timeout)");
        this.active = null;
      }
    }, this.releaseMs);
    this.releaseTimer.unref?.();
  }

  private cancelRelease() {
    if (this.releaseTimer) {
      clearTimeout(this.releaseTimer);
      this.releaseTimer = null;
    }
  }

  reset() {
    this.cancelRelease();
    this.active = null;
    this.lastPacketAt.clear();
  }

  get stats() {
    return { active: this.active, changes: this.changes, release_ms: this.releaseMs };
  }
}
