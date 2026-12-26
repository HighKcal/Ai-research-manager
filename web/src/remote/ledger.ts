import {
  outstanding,
  passkey,
  reserve,
  resolveOp,
  type Options,
} from "./identity";
import { checkRelease, RemoteError, uid, type Link } from "./link";
import type { Params, Review, Evaluation } from "../types";

export type Action =
  | "task.start"
  | "task.steer"
  | "task.stop"
  | "conversation.open"
  | "conversation.close"
  | "review.decide"
  | "review.answer"
  | "batch.create"
  | "run.retry"
  | "run.cancel"
  | "citation.note"
  | "push.subscribe"
  | "push.unsubscribe"
  | "session.logout";
export type Input = {
  version: number;
  project_id?: string;
  [key: string]: unknown;
};
export type Receipt = {
  state: string;
  op_id: string;
  operation: "recorded" | "closed";
  kind?: string;
  project_id?: string;
  request_id?: string;
  task_id?: string;
  run_id?: string;
  citation_id?: string;
  run_ids?: string[];
  delivery?: string;
  effect?: string;
};
export type Plan = {
  name: string;
  seed: number | string;
  device: string;
  min_vram_mib: number;
  evaluation: Evaluation;
  parameters: Params;
  revision_id: string;
  content_hash: string;
  argv: string[];
  cwd: string;
  required_outputs: string[];
  baseline: number | string | null;
  depends_on: number | string | null;
  gpu_uuid: string | null;
  limits: {
    timeout_s: number | null;
    memory_limit_mib: number | null;
    vram_limit_mib: number | null;
    sharing: string | null;
  };
};
type Preview = {
  action: Action;
  project: string;
  project_id: string;
  input: Input;
  target?: Review["target"];
  plans?: Plan[];
  count?: number;
  revision_id?: string;
  mode?: string;
  title?: string;
  task_id?: string;
  request_id?: string;
  conversation_id?: string;
  run_id?: string;
  codex?: {
    model: string;
    remaining: number;
    requests_left: number;
    expires_at: number;
  };
};
export type Challenge = {
  preview: Preview;
  options: Options;
  expires_at: number;
};
export type Pending = {
  action: Action;
  input: Input & { op_id: string };
  challenge: Challenge;
};
export type Recovery = { missing: string } | { receipt: Receipt } | undefined;

const isRisky = (action: Action, input: Input) =>
  action === "review.decide"
    ? input.decision === "accept"
    : [
        "conversation.open",
        "task.start",
        "task.steer",
        "review.answer",
        "batch.create",
        "run.retry",
      ].includes(action);

// Only the opaque ID survives a crash. A different tab cannot replace the reservation.
export class Ledger {
  private install: string;
  private link: Pick<Link, "request" | "serverTime">;
  private signal: AbortSignal;
  private checking = false;
  private pending?: Pending;
  private missing?: string;
  constructor(
    install: string,
    link: Pick<Link, "request" | "serverTime">,
    signal: AbortSignal,
  ) {
    this.install = install;
    this.link = link;
    this.signal = signal;
    signal.addEventListener(
      "abort",
      () => {
        this.discard();
        this.missing = undefined;
      },
      { once: true },
    );
  }
  private active() {
    this.signal.throwIfAborted();
    if (document.hidden || !navigator.onLine)
      throw new RemoteError(503, "channel_closed");
  }
  private async exclusive<T>(op: () => Promise<T>) {
    this.active();
    if (this.checking) throw new RemoteError(409, "busy");
    this.checking = true;
    try {
      return await op();
    } finally {
      this.checking = false;
    }
  }
  discard() {
    this.pending = undefined;
  }
  async recover(): Promise<Recovery> {
    return this.exclusive(async () => {
      this.discard();
      this.missing = undefined;
      const op = await outstanding(this.install);
      this.active();
      if (!op) return;
      if (!/^[a-f0-9]{32}$/.test(op))
        throw new RemoteError(409, "operation_storage");
      try {
        const receipt = await this.link.request<Receipt>("operation.read", {
          op_id: op,
        });
        this.active();
        await this.resolve(receipt, op);
        return { receipt };
      } catch (e) {
        if (
          e instanceof RemoteError &&
          e.fromPC &&
          e.status === 404 &&
          e.message === "not_recorded"
        ) {
          this.missing = op;
          return { missing: op };
        }
        throw e;
      }
    });
  }
  async closeMissing(original: string) {
    return this.exclusive(async () => {
      if (
        original !== this.missing ||
        (await outstanding(this.install)) !== original
      )
        throw new RemoteError(409, "read_original_first");
      await checkRelease();
      this.active();
      this.missing = undefined;
      const op_id = uid();
      const closed = await this.link.request<
        Receipt & { original_op_id: string }
      >("operation.close", { op_id, version: 0, original_op_id: original });
      this.active();
      if (closed.op_id !== op_id || closed.original_op_id !== original)
        throw new RemoteError(503, "invalid_receipt");
      // The original ID is still reserved if either response disappears.
      const receipt = await this.link.request<Receipt>("operation.read", {
        op_id: original,
      });
      this.active();
      await this.resolve(receipt, original);
      return receipt;
    });
  }
  private async resolve(receipt: Receipt, op: string) {
    if (
      receipt.op_id !== op ||
      !["recorded", "closed"].includes(receipt.operation)
    )
      throw new RemoteError(503, "invalid_receipt");
    await resolveOp(this.install, op);
  }
  async begin(action: Action, values: Input): Promise<Pending | Receipt> {
    return this.exclusive(async () => {
      const input = { ...structuredClone(values), op_id: uid() };
      if (this.pending || this.missing || (await outstanding(this.install)))
        throw new RemoteError(409, "check_receipt");
      this.active();
      if (!isRisky(action, input)) return this.submit(action, input);
      const challenge = await this.link.request<Challenge>("confirm.options", {
        action,
        input,
      });
      this.active();
      if (
        challenge.preview.action !== action ||
        challenge.preview.project_id !== input.project_id
      )
        throw new RemoteError(409, "confirmation_changed");
      const pending = { action, input, challenge };
      this.pending = pending;
      return pending;
    });
  }
  async confirm(pending: Pending): Promise<Receipt> {
    return this.exclusive(async () => {
      if (
        pending !== this.pending ||
        pending.challenge.expires_at <= this.link.serverTime
      )
        throw new RemoteError(410, "challenge_expired");
      this.discard();
      const { action, input, challenge } = pending;
      const credential = await passkey(challenge.options, false, this.signal);
      this.active();
      const proof = await this.link.request<{
        confirmation: string;
        expires_at: number;
      }>("confirm.finish", { action, input, credential });
      this.active();
      if (
        !proof.confirmation ||
        proof.expires_at !== challenge.expires_at ||
        proof.expires_at <= this.link.serverTime
      )
        throw new RemoteError(410, "challenge_expired");
      return this.submit(action, input, proof.confirmation);
    });
  }
  private async submit(
    action: Action,
    input: Input & { op_id: string },
    proof?: string,
  ) {
    await checkRelease();
    this.active();
    const op = input.op_id;
    await reserve(this.install, op);
    this.active();
    let receipt: Receipt;
    try {
      receipt = await this.link.request<Receipt>(action, input, proof);
    } catch (e) {
      // Relay errors and transport failures cannot establish a business outcome.
      if (
        e instanceof RemoteError &&
        e.fromPC &&
        e.status >= 400 &&
        e.status < 500 &&
        e.message !== "key_reused"
      )
        await resolveOp(this.install, op);
      throw e;
    }
    this.active();
    await this.resolve(receipt, op);
    return receipt;
  }
}
