import pino from "pino";
import { loadConfig } from "./config.js";

export function createLogger(name: string) {
  const cfg = loadConfig();
  return pino({
    name,
    level: cfg.LOG_LEVEL,
    base: undefined,
    timestamp: pino.stdTimeFunctions.isoTime,
  });
}
