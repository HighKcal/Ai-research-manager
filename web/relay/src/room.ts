// Only the outer envelope is visible here. No URL dispatch, data API or queues.
import { DurableObject } from "cloudflare:workers";

type Env = {
  ROOM: DurableObjectNamespace<PersonalRoom>;
  APP_ORIGIN: string;
  RELEASE: string;
  PC_SHA256: string;
  TRIAL_UNTIL?: string;
};

const ID = /^[a-f0-9]{32}$/;
const hex = (bytes: Uint8Array) =>
  Array.from(bytes, (v) => v.toString(16).padStart(2, "0")).join("");
const randomId = () => hex(crypto.getRandomValues(new Uint8Array(16)));
const encoder = new TextEncoder();
const refused = (status: number) => new Response(null, { status });

function available(env: Env) {
  if (env.TRIAL_UNTIL === undefined) return true;
  const deadline = Number(env.TRIAL_UNTIL);
  const now = Date.now();
  return (
    /^\d{13}$/.test(env.TRIAL_UNTIL) &&
    now < deadline &&
    deadline <= now + 3_600_000
  );
}

async function recognized(env: Env, authorization: string) {
  if (
    !/^Bearer [A-Za-z0-9_-]{43}$/.test(authorization) ||
    !/^[a-f0-9]{64}$/.test(env.PC_SHA256)
  )
    return false;
  const hash = await crypto.subtle.digest(
    "SHA-256",
    encoder.encode(authorization.slice(7)),
  );
  return crypto.subtle.timingSafeEqual(
    encoder.encode(hex(new Uint8Array(hash))),
    encoder.encode(env.PC_SHA256),
  );
}

export default {
  async fetch(request: Request, env: Env) {
    if (!available(env)) return refused(410);
    const url = new URL(request.url);
    if (
      !ID.test(env.RELEASE) ||
      request.method !== "GET" ||
      url.protocol !== "https:" ||
      url.pathname !== "/v2/" + env.RELEASE ||
      url.search ||
      url.hash ||
      request.headers.get("Upgrade")?.toLowerCase() !== "websocket"
    )
      return refused(404);
    const origin = request.headers.get("Origin");
    const auth = request.headers.get("Authorization");
    if (
      auth !== null
        ? origin !== null || !(await recognized(env, auth))
        : !origin || origin !== env.APP_ORIGIN
    )
      return refused(403);

    // Never pass any client-supplied headers or PC credentials to the room.
    const room = env.ROOM.get(env.ROOM.idFromName("personal"));
    return room.fetch("https://room.invalid/" + (auth ? "pc" : "phone"), {
      headers: { Upgrade: "websocket" },
    });
  },
} satisfies ExportedHandler<Env>;

type Seat = {
  role: "pc" | "waiting" | "phone";
  release: string;
  generation: string;
  channel: string;
  alias: string;
  until: number;
  window: number;
  bytes: number;
  frames: number;
  joins: number;
};

function state(ws: WebSocket): Seat {
  return ws.deserializeAttachment();
}

function control(ws: WebSocket, value: object) {
  ws.send(JSON.stringify(value));
}

function shut(ws: WebSocket, code = 4000) {
  try {
    ws.serializeAttachment(null);
  } catch {
    // A closing socket may no longer accept attachments.
  }
  try {
    ws.close(code, "closed");
  } catch {
    // The peer may already have disconnected.
  }
}

function parse(input: string) {
  if (input.length > 256) throw Error();
  const body = JSON.parse(input);
  if (!body || typeof body !== "object" || Array.isArray(body)) throw Error();
  return body;
}

function windowFor(s: Seat, stamp: number) {
  if (stamp - s.window >= 60_000) {
    s.window = stamp;
    s.frames = s.bytes = s.joins = 0;
  }
}
function withinBudget(s: Seat, size: number, stamp: number) {
  windowFor(s, stamp);
  s.bytes += size;
  return (
    ++s.frames <= 900 && s.bytes <= (s.role === "pc" ? 16 : 8) * 1024 * 1024
  );
}

export class PersonalRoom extends DurableObject<Env> {
  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    // A cold start must be able to reconstruct the exact pair from attachments.
    const all = ctx
      .getWebSockets()
      .filter((ws) => ws.readyState === WebSocket.OPEN);
    const seats = all.map(state);
    const pcs = seats.filter((s) => s?.role === "pc");
    const phones = seats.filter((s) => s?.role === "phone");
    const pc = pcs[0];
    if (
      all.length &&
      (!available(env) ||
        pcs.length !== 1 ||
        phones.length > 1 ||
        seats.some(
          (s) =>
            !s || s.release !== env.RELEASE || s.generation !== pc.generation,
        ) ||
        ((pc.channel || phones.length) &&
          (phones.length !== 1 ||
            !pc.channel ||
            phones[0].channel !== pc.channel ||
            phones[0].alias !== pc.alias)))
    ) {
      for (const ws of all) shut(ws);
    }
  }

  private sockets(role?: Seat["role"]) {
    return this.ctx
      .getWebSockets()
      .filter(
        (ws) =>
          ws.readyState === WebSocket.OPEN &&
          state(ws) &&
          (!role || state(ws).role === role),
      );
  }

  async fetch(request: Request) {
    if (!available(this.env)) return refused(410);
    const desktop = new URL(request.url).pathname === "/pc";
    const pc = this.sockets("pc")[0];
    if (!desktop) {
      if (!pc) return refused(503);
      if (this.sockets("waiting").length >= 2) return refused(429);
    } else {
      for (const old of this.sockets()) {
        shut(old, 4001);
      }
    }
    const pair = new WebSocketPair();
    const ws = pair[1];
    const stamp = Date.now();
    const seat: Seat = {
      role: desktop ? "pc" : "waiting",
      release: this.env.RELEASE,
      generation: desktop ? randomId() : state(pc).generation,
      alias: "",
      channel: "",
      until: desktop ? 0 : stamp + 10000,
      window: stamp,
      bytes: 0,
      frames: 0,
      joins: 0,
    };
    this.ctx.acceptWebSocket(ws);
    ws.serializeAttachment(seat);
    if (desktop) control(ws, { type: "ready", generation: seat.generation });
    if (!desktop || this.env.TRIAL_UNTIL) await this.arm();
    return new Response(null, { status: 101, webSocket: pair[0] });
  }

  private async arm() {
    const deadlines = this.sockets("waiting").map((ws) => state(ws).until);
    if (this.env.TRIAL_UNTIL) deadlines.push(Number(this.env.TRIAL_UNTIL));
    if (deadlines.length)
      await this.ctx.storage.setAlarm(Math.min(...deadlines));
  }

  async alarm() {
    if (!available(this.env)) {
      for (const ws of this.sockets()) shut(ws, 4008);
      return;
    }
    for (const ws of this.sockets("waiting"))
      if (state(ws).until <= Date.now()) shut(ws, 4008);
    await this.arm();
  }

  private drop(ws: WebSocket, code = 4000) {
    const s = state(ws);
    shut(ws, code);
    if (!s || s.role === "waiting") return;
    for (const other of this.sockets()) {
      const target = state(other);
      if (s.generation !== target.generation) continue;
      if (s.role === "pc") shut(other, 4001);
      else if (target.role === "pc" && target.channel === s.channel) {
        target.channel = "";
        other.serializeAttachment(target);
        control(other, { type: "close", channel: s.channel });
      }
    }
  }

  webSocketClose(ws: WebSocket) {
    this.drop(ws);
  }

  webSocketError(ws: WebSocket) {
    this.drop(ws);
  }

  webSocketMessage(ws: WebSocket, input: string | ArrayBuffer) {
    try {
      const s = state(ws);
      const now = Date.now();
      if (!available(this.env)) return this.drop(ws, 4008);
      if (!s || s.release !== this.env.RELEASE) return this.drop(ws);
      if (
        !withinBudget(
          s,
          typeof input === "string" ? input.length * 4 : input.byteLength,
          now,
        )
      ) {
        this.drop(ws, 4029);
        return;
      }
      ws.serializeAttachment(s);
      const pc = this.sockets("pc")[0];
      if (!pc || state(pc).generation !== s.generation) return this.drop(ws);

      if (typeof input === "string") {
        const msg = parse(input);
        if (msg.type === "health" && s.role !== "waiting") {
          control(ws, { type: "health" });
          return;
        }
        if (msg.type === "close" && s.role === "pc") {
          const phone = this.sockets("phone")[0];
          if (phone && state(phone).channel === msg.channel) this.drop(phone);
          return;
        }
        if (
          msg.type !== "join" ||
          typeof msg.alias !== "string" ||
          (msg.alias !== "" && !ID.test(msg.alias))
        )
          return this.drop(ws);
        if (s.role === "pc") {
          if (
            !Number.isSafeInteger(msg.until) ||
            (msg.alias
              ? msg.until <= now || msg.until > now + 91 * 86400000
              : msg.until !== 0)
          ) {
            return this.drop(ws);
          }
          if (s.alias !== msg.alias) {
            for (const phone of this.sockets("phone")) this.drop(phone, 4001);
            s.channel = "";
          }
          s.alias = msg.alias;
          s.until = msg.until;
          ws.serializeAttachment(s);
          control(ws, { type: "join", alias: s.alias });
          return;
        }
        if (s.role !== "waiting" || s.until <= now) return this.drop(ws, 4008);
        const host = state(pc);
        if (!host.alias || host.alias !== msg.alias || host.until <= now)
          return this.drop(ws, 4003);
        windowFor(host, now);
        if (++host.joins > 12) return this.drop(ws, 4029);
        for (const previous of this.sockets("phone")) this.drop(previous, 4001);
        s.role = "phone";
        s.alias = host.alias;
        s.until = host.until;
        s.channel = host.channel = randomId();
        pc.serializeAttachment(host);
        ws.serializeAttachment(s);
        const ready = {
          type: "ready",
          generation: s.generation,
          channel: s.channel,
          alias: s.alias,
        };
        control(pc, ready);
        control(ws, ready);
        return;
      }

      // Frame = current connection id (16 bytes), then one opaque Noise message.
      if (
        s.role === "waiting" ||
        input.byteLength <= 16 ||
        input.byteLength > 32768
      )
        return this.drop(ws);
      if (hex(new Uint8Array(input, 0, 16)) !== s.channel) return; // stale connection
      const other = s.role === "pc" ? this.sockets("phone")[0] : pc;
      if (!other || state(other).channel !== s.channel) return;
      if (state(pc).until <= now || other.bufferedAmount > 2 * 1024 * 1024)
        return this.drop(s.role === "pc" ? other : ws, 4008);
      other.send(input);
    } catch {
      this.drop(ws);
    }
  }
}
