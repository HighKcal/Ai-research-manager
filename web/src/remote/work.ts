import type {
  Citation,
  Comparison,
  Conversation,
  Log,
  Note,
  PaperMeta,
  Params,
  Read,
  RefLocation,
  RequestRow,
  Review,
  Run,
  Session,
  Specification,
  State,
  Task,
} from "../types";
import {
  Ledger,
  type Action,
  type Input,
  type Pending,
  type Receipt,
} from "./ledger";
import { RemoteError, type Link } from "./link";

export type Me = Pick<
  Session,
  | "device_id"
  | "role"
  | "name"
  | "worker"
  | "push_key"
  | "subscription"
  | "subscription_gone"
  | "subscriptions_version"
  | "version"
  | "expires_at"
  | "idle_until"
>;
export type Page<T> = { rows: T[]; next: number | null };
export type Entry = State & {
  project_id: string;
  name: string;
  permissions: Record<"codex" | "experiments" | "notes" | "logs", boolean>;
};
export type Form = Pick<
  Specification,
  | "entry"
  | "parameters"
  | "evaluation"
  | "dataset"
  | "split"
  | "min_vram_mib"
  | "training"
> & {
  research: boolean;
  seed: number | string;
  gpu: boolean;
  defaults: Params;
};
export type Project = Entry & {
  scope_hash: string;
  branch: string | null;
  worker: Me["worker"];
  simulation: boolean;
  codex: Partial<{
    model: string;
    revision_id: string;
    remaining: number;
    requests_left: number;
    expires_at: number;
  }>;
  can_submit: boolean;
  can_open: boolean;
  form: Form | null;
};
export type Thread = Pick<
  Conversation,
  | "conversation_id"
  | "revision_id"
  | "title"
  | "version"
  | "state"
  | "created_at"
> & { mode: "codex" | "simulation"; can_start: boolean; can_close: boolean };
export type Revision = {
  revision_id: string;
  content_hash: string;
  commit_id: string | null;
  created_at: number;
};
export type Job = Omit<Task, "turn_id" | "reason">;
export type TaskView = Task & {
  can_stop: boolean;
  can_steer: boolean;
  diff?: string;
  result?: string;
  requests: Page<
    Pick<RequestRow, "request_id" | "kind" | "state" | "delivery"> & {
      effect: string;
    }
  >;
  intents: Page<
    State & {
      intent_id: string;
      action: string;
      text: string | null;
      reason: string | null;
    }
  >;
  items: Page<
    State & { item_id: string; item_type: string; text: string | null }
  >;
};
export type ReviewView = RequestRow &
  Pick<
    Review,
    | "target_hash"
    | "epoch"
    | "control_version"
    | "closed_at"
    | "item_state"
    | "effect"
    | "exit_code"
    | "decided_at"
    | "written_at"
    | "attempted_at"
    | "item_id"
    | "reason"
  > & {
    target: Review["target"] | null;
    complete: boolean;
    can_accept: boolean;
    can_decline: boolean;
    can_answer: boolean;
  };
export type EvidenceLink = {
  application_id: string;
  path: string;
  symbol?: string;
  observation?: string;
  limitations?: string;
  citation_id: string;
};
export type RunView = Run & {
  can_retry: boolean;
  can_cancel: boolean;
  plan_hash: string;
  project_version: number;
  plan: null | {
    argv: string[];
    cwd: string;
    required_outputs: string[];
    min_vram_mib: number;
  };
  evidence: EvidenceLink[];
};
export type Reference = Pick<
  Citation,
  "citation_id" | "state" | "version" | "location" | "edition_id"
> &
  Pick<PaperMeta, "paper_id" | "title" | "identifier"> & { label: string };
export type ReferenceView = Reference &
  Pick<Citation, "content" | "reason" | "verified_version"> & {
    authors: string;
    stage: string;
    edition_state: string;
    notes: Page<Note>;
    code: Page<
      Omit<EvidenceLink, "citation_id"> & {
        run_id?: string;
        revision_id: string;
        commit_id: string | null;
      }
    >;
  };
export type CodeLink = Pick<
  EvidenceLink,
  "application_id" | "path" | "symbol" | "citation_id"
> & { title: string; location: RefLocation };
export type Snapshot = {
  project: Project;
  tasks: Page<Job>;
  conversations: Page<Thread>;
  runs: Page<Run>;
  citations: Page<Reference>;
  revisions: Page<Revision>;
};
type Inbox = Page<RequestRow> & { projects: Entry[] };
type Section = "tasks" | "runs" | "citations" | "conversations" | "revisions";
export type Place = {
  page:
    | "inbox"
    | "projects"
    | "device"
    | "project"
    | Section
    | "task"
    | "review"
    | "notice"
    | "run"
    | "citation"
    | "code"
    | "log"
    | "compare";
  pid?: string;
  id?: string;
  history?: boolean;
  all?: boolean;
  offset?: number;
  stream?: "stdout" | "stderr";
  baseline?: string;
  metric?: string;
};
type Detail =
  | { kind: "summary"; snapshot: Snapshot }
  | { kind: "task"; task: TaskView }
  | { kind: "review"; review: ReviewView }
  | { kind: "run"; run: RunView }
  | { kind: "citation"; citation: ReferenceView }
  | { kind: "code"; code: Page<CodeLink> }
  | { kind: "log"; log: Omit<Log, keyof Read> }
  | {
      kind: "compare";
      pair: Omit<Comparison, keyof Read> & { private_changes: string[] };
    };
export type Loaded = {
  me: Me;
  inbox: Inbox;
  at: Place;
  updated: number;
  project?: Project;
  detail?: Detail;
};
type Screen = {
  data?: Loaded;
  busy: boolean;
  issue?: string;
  feedback?: Receipt;
  missing?: string;
  pending?: Pending;
};
type Steps = { generation: string; after: number };
type Resume = { device: string; generation: string; at: Place };
let resume: Resume | undefined;

const home: Place = { page: "inbox" };
const sections: Section[] = [
  "tasks",
  "runs",
  "citations",
  "conversations",
  "revisions",
];

function message(e: unknown) {
  if (
    e instanceof DOMException &&
    ["NotAllowedError", "AbortError"].includes(e.name)
  )
    return "본인 확인을 취소했거나 시간이 지났습니다. 제출하지 않았습니다.";
  if (e instanceof RemoteError) {
    const labels: Record<string, string> = {
      worker_required: "PC에서 작업자를 먼저 시작하세요.",
      queue_unavailable: "PC에서 대기열 상태를 확인하세요.",
      pc_form_only: "이 조건은 PC에서 실험 양식을 확인한 뒤 실행하세요.",
      gpu_transformer: "이 실험은 PC에서 전용 GPU 실행 계획으로 시작하세요.",
      gpu_probe_reserved:
        "탐색용 실행은 PC의 GPU 계획에서만 시작할 수 있습니다.",
      codex_not_allowed: "PC에서 Codex의 허용 범위와 기한을 확인하세요.",
      active_work: "진행 중인 대화를 먼저 마쳐 주세요.",
      check_receipt: "미확정 작업이 있습니다. 먼저 처리 기록을 확인하세요.",
      passkey: "패스키 확인에 실패했습니다. 제출하지 않았습니다.",
      operation_storage:
        "설치 저장소 상태를 확인할 수 없습니다. PC에서 처리 이력을 대조하세요.",
      answer_first: "먼저 대기 중인 요청을 처리하세요.",
      read_original_first: "먼저 PC의 접수 여부를 다시 확인하세요.",
      invalid_endpoint: "이 설치에서 Apple 웹 푸시를 사용할 수 없습니다.",
    };
    const errors: Record<number, string> = {
      403: "PC에서 허용한 범위를 확인하세요.",
      404: "이 항목을 열 수 없습니다. 권한과 최신 상태를 확인하세요.",
      409: "상태가 변경됐습니다. 최신 내용을 다시 검토하세요.",
      410: "기한이 지났습니다. 최신 상태를 확인하세요.",
      413: "한 번에 볼 수 있는 크기를 넘었습니다. PC에서 검토하세요.",
      422: "입력값과 프로젝트 양식을 확인하세요.",
      429: "연결 한도에 도달했습니다. 잠시 후 다시 시도하세요.",
    };
    return (
      labels[e.message] ??
      errors[e.status] ??
      "PC의 응답을 확인할 수 없습니다. 최신 상태를 조회하세요."
    );
  }
  return "기기 저장소 또는 연결 상태를 확인하세요. 변경을 자동으로 다시 보내지 않습니다.";
}

function route(r: Receipt, previous: Place): Place {
  if (!r.project_id || r.kind === "restricted" || r.operation === "closed")
    return previous;
  const pid = r.project_id;
  if (r.request_id) return { page: "review", pid, id: r.request_id };
  if (r.task_id) return { page: "task", pid, id: r.task_id };
  if (r.citation_id) return { page: "citation", pid, id: r.citation_id };
  if (r.run_id) return { page: "run", pid, id: r.run_id };
  return { page: r.run_ids ? "runs" : "conversations", pid };
}

// One instance per authenticated channel. Persist no route, draft or result in browser storage.
export class Work {
  private screen: Screen = { busy: false };
  private subscribers = new Set<() => void>();
  private ledger: Ledger;
  private link: Link;
  private signal: AbortSignal;
  private identity: Me;
  private cursor: Steps;
  private dirty = false;
  private nextAutomatic = 0;
  private timeout = 0;
  private timer = 0;
  private reconnect: () => void;
  private fail: (e: unknown) => void;
  private notice?: string;
  constructor(
    link: Link,
    me: Me,
    signal: AbortSignal,
    reconnect: () => void,
    fail: (e: unknown) => void,
  ) {
    this.link = link;
    this.identity = me;
    this.signal = signal;
    this.reconnect = reconnect;
    this.fail = fail;
    this.ledger = new Ledger(me.device_id, link, signal);
    this.cursor = link.checkpoint;
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(this.timer);
        clearTimeout(this.timeout);
        this.link.onchanged = undefined;
        this.screen = { busy: true };
        this.subscribers.clear();
      },
      { once: true },
    );
    link.onchanged = () => {
      if (this.dirty) return;
      this.dirty = true;
      this.schedule();
    };
  }
  current = () => this.screen;
  subscribe = (listener: () => void) => {
    this.subscribers.add(listener);
    return () => {
      this.subscribers.delete(listener);
    };
  };
  get clock() {
    return this.link.serverTime;
  }
  get aborted() {
    return this.signal.aborted;
  }
  private patch(next: Partial<Screen>) {
    if (this.aborted) return;
    this.screen = { ...this.screen, ...next };
    this.subscribers.forEach((s) => s());
  }
  private schedule() {
    clearTimeout(this.timer);
    if (
      this.aborted ||
      this.screen.busy ||
      this.screen.pending ||
      this.screen.missing
    )
      return;
    if (this.notice) {
      this.timer = window.setTimeout(() => this.openNotice(this.notice), 0);
      return;
    }
    this.timer = window.setTimeout(
      () => {
        this.nextAutomatic = performance.now() + 3000;
        this.refresh();
      },
      this.dirty
        ? Math.max(350, this.nextAutomatic - performance.now())
        : 45_000,
    );
  }
  private async perform(fn: () => Promise<void>) {
    if (this.aborted || this.screen.busy || document.hidden) return;
    this.patch({ busy: true, issue: undefined });
    try {
      await fn();
    } catch (e) {
      if (this.aborted) return;
      this.ledger.discard();
      this.notice = undefined;
      if (
        e instanceof RemoteError &&
        (e.status === 401 ||
          (e.status === 403 &&
            [
              "installation_required",
              "remote_disabled",
              "remote_restarted",
            ].includes(e.message)))
      ) {
        this.reconnect();
        return;
      }
      if (
        e instanceof RemoteError &&
        ((!e.fromPC && [403, 429, 503].includes(e.status)) ||
          e.message === "release_changed")
      ) {
        this.fail(e);
        return;
      }
      this.patch({
        issue: message(e),
        pending: undefined,
        feedback: undefined,
      });
      if (e instanceof RemoteError && [403, 404, 409, 410].includes(e.status)) {
        this.patch({ data: undefined });
      }
    } finally {
      this.patch({ busy: false });
      this.schedule();
    }
  }
  start(ref?: string) {
    const initial =
      resume?.device === this.identity.device_id &&
      resume?.generation === this.cursor.generation
        ? resume.at
        : home;
    this.notice = ref;
    void this.perform(() => this.load(initial, true));
  }
  openNotice(ref?: string) {
    this.notice = ref;
    if (this.screen.busy || this.aborted) return;
    this.ledger.discard();
    this.patch({ pending: undefined, feedback: undefined });
    void this.perform(() => this.load(home));
  }
  private async load(where: Place, initial = false) {
    this.dirty = false;
    const me = initial
      ? this.identity
      : await this.link.request<Me>("session.me");
    if (me.device_id !== this.identity.device_id || me.role !== "mobile")
      throw new RemoteError(403, "installation_required");
    this.signal.throwIfAborted();
    clearTimeout(this.timeout);
    this.timeout = window.setTimeout(
      this.reconnect,
      Math.max(0, Math.min(me.expires_at, me.idle_until) - this.clock + 25),
    );
    const recovery = await this.ledger.recover();
    this.signal.throwIfAborted();
    if (recovery && "missing" in recovery) {
      this.patch({
        data: undefined,
        missing: recovery.missing,
        feedback: undefined,
      });
      return;
    }
    this.patch({ missing: undefined });
    if (recovery) {
      this.patch({ feedback: recovery.receipt });
      where = route(recovery.receipt, where);
    }
    const feed = await this.link.request<{ reset: boolean; next: number }>(
      "changes.read",
      this.cursor,
    );
    if (feed.reset) where = home;
    this.cursor = { ...this.cursor, after: feed.next };
    const ref = this.notice;
    this.notice = undefined;
    if (ref) {
      const n = await this.link.request<
        Pick<RequestRow, "project_id" | "request_id">
      >("notice.read", { ref });
      where = {
        page: "notice",
        id: n.request_id,
        pid: n.project_id,
        history: true,
      };
    }
    const inbox = await this.link.request<Inbox>("inbox.read", {
      all_states: !!where.all,
      history: !!where.history,
      offset: where.page === "inbox" ? where.offset : 0,
    });
    const result: Loaded = { me, inbox, at: where, updated: this.clock };
    if (where.pid) {
      if (!inbox.projects.some((p) => p.project_id === where.pid))
        throw new RemoteError(404, "not_found", true);
      const section = sections.includes(where.page as Section)
        ? where.page
        : "summary";
      const snapshot = await this.link.request<Snapshot>("project.snapshot", {
        project_id: where.pid,
        history: !!where.history,
        section,
        offset: section === "summary" ? 0 : where.offset,
      });
      result.project = snapshot.project;
      result.detail = await this.detail(where, snapshot);
    }
    this.signal.throwIfAborted();
    resume = {
      at: where,
      device: me.device_id,
      generation: this.cursor.generation,
    };
    this.patch({ data: { ...result, updated: this.clock } });
  }
  private async detail(at: Place, snapshot: Snapshot): Promise<Detail> {
    const owner = { project_id: at.pid, history: !!at.history };
    const id = at.id;
    const offset = at.offset;
    switch (at.page) {
      case "notice":
      case "review":
        return {
          kind: "review",
          review: await this.link.request("review.read", {
            ...owner,
            request_id: id,
          }),
        };
      case "task":
        return {
          kind: "task",
          task: await this.link.request("task.read", {
            ...owner,
            task_id: id,
            offset,
          }),
        };
      case "run":
        return {
          kind: "run",
          run: await this.link.request("run.read", { ...owner, run_id: id }),
        };
      case "citation":
        return {
          kind: "citation",
          citation: await this.link.request("citation.read", {
            ...owner,
            citation_id: id,
            offset,
          }),
        };
      case "code":
        return {
          kind: "code",
          code: await this.link.request("code.read", {
            ...owner,
            revision_id: id,
            offset,
          }),
        };
      case "log":
        return {
          kind: "log",
          log: await this.link.request("log.read", {
            ...owner,
            run_id: id,
            offset,
            stream: at.stream,
          }),
        };
      case "compare":
        return {
          kind: "compare",
          pair: await this.link.request("run.compare", {
            ...owner,
            baseline_id: at.baseline,
            target_id: id,
            metric: at.metric,
          }),
        };
      default:
        return { kind: "summary", snapshot };
    }
  }
  go = (at: Place) => {
    if (this.screen.pending || this.screen.missing || this.screen.busy) return;
    this.patch({ feedback: undefined });
    void this.perform(async () => {
      await this.load(at);
      window.scrollTo(0, 0);
    });
  };
  refresh = () => {
    if (!this.screen.pending)
      void this.perform(() => this.load(this.screen.data?.at ?? home));
  };
  write = (action: Action, input: Input) => {
    if (!this.screen.data || this.screen.pending || this.screen.missing) return;
    void this.perform(async () => {
      const result = await this.ledger.begin(action, input);
      if ("challenge" in result) {
        this.patch({ pending: result, feedback: undefined });
        window.scrollTo(0, 0);
      } else await this.after(result, action);
    });
  };
  cancel = () => {
    if (this.screen.busy) return;
    this.ledger.discard();
    this.patch({ pending: undefined });
    this.schedule();
  };
  confirm = () => {
    const pending = this.screen.pending;
    if (pending)
      void this.perform(async () =>
        this.after(await this.ledger.confirm(pending), pending.action),
      );
  };
  closeMissing = () => {
    const op = this.screen.missing;
    if (op)
      void this.perform(async () =>
        this.after(await this.ledger.closeMissing(op)),
      );
  };
  private async after(receipt: Receipt, action?: Action) {
    if (action === "session.logout") {
      resume = undefined;
      this.reconnect();
      return;
    }
    if (action === "push.unsubscribe" && !this.aborted) {
      try {
        const reg = await navigator.serviceWorker.getRegistration();
        const sub = await reg?.pushManager.getSubscription();
        if (sub && !this.aborted && !document.hidden) await sub.unsubscribe();
      } catch {
        this.patch({
          issue: "PC 발송을 해지했습니다. 기기 알림 설정도 확인하세요.",
        });
      }
    }
    this.signal.throwIfAborted();
    this.patch({ pending: undefined, feedback: receipt, missing: undefined });
    await this.load(route(receipt, this.screen.data?.at ?? home));
    window.scrollTo(0, 0);
  }
}
