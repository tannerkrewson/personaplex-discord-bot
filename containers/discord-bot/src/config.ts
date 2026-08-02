import "dotenv/config";
import { z } from "zod";

const EnvSchema = z.object({
  DISCORD_TOKEN: z.string().optional().default(""),
  DISCORD_CLIENT_ID: z.string().optional().default(""),
  DISCORD_GUILD_ID: z.string().optional().default(""),
  PERSONAPLEX_URL: z
    .string()
    .default("ws://protocol-adapter:8765/session"),
  PERSONAPLEX_HEALTH_URL: z
    .string()
    .default("http://protocol-adapter:8766"),
  PERSONAPLEX_VOICE: z.string().default("NATF2"),
  PERSONAPLEX_TEXT_PROMPT: z
    .string()
    .default(
      "You are a casual, friendly conversational companion. Speak naturally and briefly. Use backchannels when appropriate. Do not sound like a formal assistant.",
    ),
  PERSONAPLEX_SEED: z.coerce.number().int().default(42424242),
  PERSONAPLEX_MODE: z.string().default("8bit"),
  ACTIVE_SPEAKER_RELEASE_MS: z.coerce.number().int().default(500),
  LOG_LEVEL: z
    .enum(["trace", "debug", "info", "warn", "error", "fatal"])
    .default("info"),
});

export type Config = z.infer<typeof EnvSchema>;

let cached: Config | null = null;

export function loadConfig(): Config {
  if (cached) return cached;
  const parsed = EnvSchema.safeParse(process.env);
  if (!parsed.success) {
    throw new Error(`Invalid environment: ${parsed.error.toString()}`);
  }
  cached = parsed.data;
  return cached;
}

/** The single expected fatal condition for the no-credentials state. */
export function missingDiscordCredentials(cfg: Config): boolean {
  return !cfg.DISCORD_TOKEN || !cfg.DISCORD_CLIENT_ID || !cfg.DISCORD_GUILD_ID;
}
