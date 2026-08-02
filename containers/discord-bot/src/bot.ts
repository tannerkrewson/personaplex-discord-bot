import {
  ChannelType,
  ChatInputCommandInteraction,
  Client,
  Events,
  GatewayIntentBits,
  REST,
  Routes,
  SlashCommandBuilder,
  VoiceBasedChannel,
  GuildMember,
} from "discord.js";
import {
  joinVoiceChannel,
  VoiceConnection,
  VoiceConnectionStatus,
} from "@discordjs/voice";
import { loadConfig, Config } from "./config.js";
import { createLogger } from "./logger.js";
import { PersonaSession } from "./persona-session.js";
import { SpeakerManager } from "./speaker-manager.js";
import { ReceivePipeline } from "./audio/receive.js";
import { TransmitPipeline } from "./audio/transmit.js";

const log = createLogger("bot");

const VOICE_PRESETS = [
  "NATF0", "NATF1", "NATF2", "NATF3",
  "NATM0", "NATM1", "NATM2", "NATM3",
  "VARF0", "VARF1", "VARF2", "VARF3", "VARF4",
  "VARM0", "VARM1", "VARM2", "VARM3", "VARM4",
];

interface SessionOptions {
  voice: string;
  textPrompt: string;
  seed: number;
}

/** One guild voice-channel session: connection + pipelines + model session. */
class VoiceSession {
  connection: VoiceConnection;
  persona: PersonaSession;
  speakers: SpeakerManager;
  receive: ReceivePipeline;
  transmit: TransmitPipeline;
  private silenceTimer: NodeJS.Timeout | null = null;
  private statusTimer: NodeJS.Timeout | null = null;
  private lastInputAt = 0;
  private startedAt = Date.now();
  private lastMetrics: Record<string, unknown> = {};

  constructor(
    private guildId: string,
    channel: VoiceBasedChannel,
    private opts: SessionOptions,
    private cfg: Config,
    private ownUserId: string,
    private onExit: (reason: string) => void,
  ) {
    this.connection = joinVoiceChannel({
      channelId: channel.id,
      guildId: channel.guild.id,
      adapterCreator: channel.guild.voiceAdapterCreator,
      selfDeaf: false, // must NOT self-deafen: we need to receive audio
      selfMute: false,
    });
    this.speakers = new SpeakerManager({
      releaseMs: cfg.ACTIVE_SPEAKER_RELEASE_MS,
      ownUserId,
    });
    this.persona = new PersonaSession();
    this.receive = new ReceivePipeline(this.connection, this.persona, this.speakers, () => this.noteInputFrame());
    this.transmit = new TransmitPipeline(this.connection);
  }

  async start(): Promise<void> {
    this.connection.on(VoiceConnectionStatus.Disconnected, (state) => {
      log.warn({ guild_id: this.guildId, state: state.status }, "voice disconnected");
      this.onExit("voice-disconnected");
    });
    this.connection.on(VoiceConnectionStatus.Ready, () => {
      log.info({ guild_id: this.guildId }, "voice connection ready");
    });

    this.persona.on("ready", () => {
      log.info({ guild_id: this.guildId, session_id: this.persona.sessionId }, "model session ready");
    });
    this.persona.on("audio", (frame) => this.transmit.pushFrame(frame));
    this.persona.on("text", (text) => log.info({ guild_id: this.guildId, direction: "out", text }, "model text"));
    this.persona.on("metrics", (m) => {
      this.lastMetrics = { ...m, model_step_ms: m.model_step_ms };
    });
    this.persona.on("error", (err) => log.warn({ guild_id: this.guildId }, "session error: %s", err.message));

    this.persona.start();
    this.receive.start();
    this.transmit.start();

    // Silence injector: guarantee the adapter keeps receiving 20 ms frames
    // even when no one is speaking (keeps the model stream continuous).
    this.lastInputAt = Date.now();
    this.silenceTimer = setInterval(() => {
      if (Date.now() - this.lastInputAt >= 20) {
        this.persona.pushSilence();
      }
    }, 20);
    this.silenceTimer.unref();

    // Periodic live diagnostics: player/queue state every 5 s.
    this.statusTimer = setInterval(() => {
      const st = this.status();
      log.info(
        {
          guild_id: this.guildId,
          model_ready: st.model_ready,
          active_speaker: st.active_speaker,
          input_q: st.queues.input_queue_ms,
          output_q: st.queues.output_queue_ms,
          model_step_ms: st.queues.model_step_ms,
          dropped_in: st.queues.dropped_input_frames,
          dropped_out: st.queues.dropped_output_frames,
          tx_queue: st.transmit.queue_frames,
          tx_dropped: st.transmit.dropped_frames,
          tx_frames: st.transmit.frames,
          rx_frames: st.receive.frames_sent,
        },
        "session status",
      );
    }, 5000);
    this.statusTimer.unref();
  }

  noteInputFrame() {
    this.lastInputAt = Date.now();
  }

  status() {
    return {
      session_id: this.persona.sessionId,
      model_ready: this.persona.isReady,
      active_speaker: this.speakers.activeSpeaker,
      voice: this.opts.voice,
      uptime_s: Math.round((Date.now() - this.startedAt) / 1000),
      queues: this.lastMetrics,
      receive: this.receive.stats,
      transmit: this.transmit.stats,
      speakers: this.speakers.stats,
    };
  }

  async stop() {
    if (this.silenceTimer) clearInterval(this.silenceTimer);
    if (this.statusTimer) clearInterval(this.statusTimer);
    this.persona.close();
    this.receive.stop();
    await this.transmit.stop();
  }
}

export class Bot {
  private cfg = loadConfig();
  private client = new Client({
    intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildVoiceStates],
  });
  private session: VoiceSession | null = null;
  private sessionOptions: SessionOptions = {
    voice: this.cfg.PERSONAPLEX_VOICE,
    textPrompt: this.cfg.PERSONAPLEX_TEXT_PROMPT,
    seed: this.cfg.PERSONAPLEX_SEED,
  };

  async start(): Promise<void> {
    this.registerHandlers();
    await this.registerCommands();
    await this.client.login(this.cfg.DISCORD_TOKEN);
    log.info("bot logged in");
  }

  private registerHandlers() {
    this.client.once(Events.ClientReady, (c) => {
      log.info(`logged in as ${c.user.tag} (${c.user.id})`);
    });

    this.client.on(Events.InteractionCreate, async (interaction) => {
      if (!interaction.isChatInputCommand()) return;
      const command = interaction.commandName;
      try {
        switch (command) {
          case "join":
            await this.cmdJoin(interaction);
            break;
          case "leave":
            await this.cmdLeave(interaction);
            break;
          case "status":
            await this.cmdStatus(interaction);
            break;
          case "reset":
            await this.cmdReset(interaction);
            break;
          case "persona":
            await this.cmdPersona(interaction);
            break;
          case "voice":
            await this.cmdVoice(interaction);
            break;
        }
      } catch (e) {
        log.error({ err: (e as Error).message }, "command failed");
        await interaction.reply({
          content: `Command failed: ${(e as Error).message}`,
          ephemeral: true,
        }).catch(() => {});
      }
    });
  }

  private async cmdJoin(interaction: ChatInputCommandInteraction) {
    if (this.session) {
      await interaction.reply({ content: "Already in a voice session. Use /reset or /leave.", ephemeral: true });
      return;
    }
    const member = interaction.member as GuildMember | null;
    const channel = member?.voice?.channel;
    if (!channel) {
      await interaction.reply({ content: "You are not in a voice channel.", ephemeral: true });
      return;
    }
    await interaction.deferReply();
    const session = new VoiceSession(
      interaction.guildId!,
      channel,
      this.sessionOptions,
      this.cfg,
      this.client.user!.id,
      (reason) => {
        log.warn({ guild_id: interaction.guildId, reason }, "voice session exited; destroying");
        this.session = null;
      },
    );
    this.session = session;
    await session.start();
    await interaction.editReply({
      content: `Joined ${channel.name} and opened a PersonaPlex session (voice=${this.sessionOptions.voice}).`,
    });
  }

  private async cmdLeave(interaction: ChatInputCommandInteraction) {
    if (!this.session) {
      await interaction.reply({ content: "No active session.", ephemeral: true });
      return;
    }
    const s = this.session;
    this.session = null;
    await s.stop();
    await interaction.reply({ content: "Left the voice channel and closed the PersonaPlex session." });
  }

  private async cmdStatus(interaction: ChatInputCommandInteraction) {
    if (!this.session) {
      await interaction.reply({ content: "No active session.", ephemeral: true });
      return;
    }
    const s = this.session;
    const st = s.status();
    await interaction.reply({
      content:
        `**Status**\n` +
        `- Model ready: ${st.model_ready}\n` +
        `- Active speaker: ${st.active_speaker ?? "none"}\n` +
        `- Voice: ${st.voice}\n` +
        `- Session: ${st.session_id}\n` +
        `- Uptime: ${st.uptime_s}s\n` +
        `- Queues: ${JSON.stringify(st.queues)}\n` +
        `- Speaker changes: ${st.speakers.changes}`,
      ephemeral: true,
    });
  }

  private async cmdReset(interaction: ChatInputCommandInteraction) {
    if (!this.session) {
      await interaction.reply({ content: "No active session.", ephemeral: true });
      return;
    }
    const old = this.session;
    this.session = null;
    await old.stop();
    // Recreate the model session without leaving Discord.
    const member = interaction.member as GuildMember | null;
    const channel = member?.voice?.channel;
    if (!channel) {
      await interaction.reply({ content: "You are no longer in a voice channel.", ephemeral: true });
      return;
    }
    const session = new VoiceSession(
      interaction.guildId!,
      channel,
      this.sessionOptions,
      this.cfg,
      this.client.user!.id,
      () => { this.session = null; },
    );
    this.session = session;
    await session.start();
    await interaction.reply({ content: "PersonaPlex session recreated." });
  }

  private async cmdPersona(interaction: ChatInputCommandInteraction) {
    const prompt = interaction.options.getString("prompt", true);
    this.sessionOptions = { ...this.sessionOptions, textPrompt: prompt };
    if (this.session) {
      const old = this.session;
      this.session = null;
      await old.stop();
    }
    await interaction.reply({
      content: "Persona updated for the next session. Reconnect with /join.",
      ephemeral: true,
    });
  }

  private async cmdVoice(interaction: ChatInputCommandInteraction) {
    const preset = interaction.options.getString("preset", true);
    if (!VOICE_PRESETS.includes(preset)) {
      await interaction.reply({ content: `Invalid preset. Choose one of: ${VOICE_PRESETS.join(", ")}`, ephemeral: true });
      return;
    }
    this.sessionOptions = { ...this.sessionOptions, voice: preset };
    if (this.session) {
      const old = this.session;
      this.session = null;
      await old.stop();
    }
    await interaction.reply({
      content: `Voice set to ${preset} for the next session. Reconnect with /join.`,
      ephemeral: true,
    });
  }

  private commandDefs() {
    return [
      new SlashCommandBuilder().setName("join").setDescription("Join your voice channel and open a PersonaPlex session"),
      new SlashCommandBuilder().setName("leave").setDescription("Leave the voice channel and close the session"),
      new SlashCommandBuilder().setName("status").setDescription("Show session and model status"),
      new SlashCommandBuilder().setName("reset").setDescription("Recreate the PersonaPlex session without leaving Discord"),
      new SlashCommandBuilder()
        .setName("persona")
        .setDescription("Set the next session's text prompt")
        .addStringOption((o) => o.setName("prompt").setDescription("New persona prompt").setRequired(true)),
      new SlashCommandBuilder()
        .setName("voice")
        .setDescription("Choose a PersonaPlex voice preset")
        .addStringOption((o) =>
          o.setName("preset").setDescription("Voice preset").setRequired(true).addChoices(
            ...VOICE_PRESETS.map((v) => ({ name: v, value: v })),
          ),
        ),
    ];
  }

  private async registerCommands() {
    const { DISCORD_CLIENT_ID, DISCORD_GUILD_ID } = this.cfg;
    if (!DISCORD_CLIENT_ID || !DISCORD_GUILD_ID) return;
    const rest = new REST().setToken(this.cfg.DISCORD_TOKEN!);
    try {
      await rest.put(Routes.applicationGuildCommands(DISCORD_CLIENT_ID, DISCORD_GUILD_ID), {
        body: this.commandDefs().map((c) => c.toJSON()),
      });
      log.info("slash commands registered for guild %s", DISCORD_GUILD_ID);
    } catch (e) {
      log.warn({ err: (e as Error).message }, "failed to register slash commands");
    }
  }
}
