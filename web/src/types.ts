export type State = { version: number; state: string };
export interface Read {
  as_of_seq: number;
  generation: string;
  server_time: number;
}
export interface Session extends Read {
  role: "admin" | "mobile";
  name: string;
  device_id: string;
  session_id: string;
  subscription:
    | (State & {
        subscription_id: string;
        created_at: number;
        other_origin: boolean;
      })
    | null;
  subscription_gone: boolean;
  subscriptions_version: number;
  last_notice: { state: string; created_at: number } | null;
  csrf: string;
  version: number;
  expires_at: number;
  idle_until: number;
  private: boolean;
  worker: "present" | "stopped" | "unknown";
  push_key: string | null;
  codex_worker?: boolean;
  codex_failure?: string | null;
}
export type ResearchOptions = {
  arguments: string[];
  exclusive: boolean;
  timeout_s: number | null;
  memory_limit_mib: number | null;
  vram_limit_mib: number | null;
  min_vram_mib: number | null;
};
export interface Specification {
  root?: string;
  cwd: string;
  name: string;
  files: string[];
  entry: string | null;
  parameters: Record<string, (number | string)[]>;
  data: string[];
  dataset: string;
  split: string;
  simulation: boolean;
  training?: "cpu" | "cuda" | null;
  research?:
    | (ResearchOptions & {
        seed: number | string;
        venv: string | boolean | null;
        sharing: "available" | "desktop" | "exclusive";
        editable_arguments: boolean;
        inputs: string[] | Record<string, string>;
        defaults: Record<string, string>;
      })
    | null;
  research_environment?: {
    python: string;
    versions: Record<string, string>;
    site_hash: string;
    file_count: number;
  };
  training_environment?: {
    torch: string;
    lock: string;
    timeout_s: number;
    vram_limit_bytes: number | null;
  };
  gpu_uuid: string | null;
  min_vram_mib: number;
  evaluation: {
    metric: string;
    definition: string;
    unit: string;
    direction: string;
    denominator: number;
    aggregation: string;
    interval: string;
    source: string;
  };
  required_outputs: string[];
}
export interface Root {
  root_id: string;
  name: string;
  spec: Specification;
  proof: { branch: string | null; instructions: Record<string, string> };
  scope_hash: string;
}
export interface Project extends Root, State {
  project_id: string;
  gpu_profiles?: import("./gpu").Profile[];
  gpu_control?: { enabled: boolean; version: number };
  gpu_plans?: import("./gpu").PlanPage;
  arguments: Record<string, string[]>;
  codex?: {
    reason: string | null;
    model?: string;
    trial?: boolean;
    trial_request?: string | null;
    trial_steer?: string | null;
    permit?: string;
    revision_id?: string;
    expires_at?: number;
    remaining?: number;
    requests_left?: number;
  };
  created_at: number;
  form_version: number;
}
export interface Revision {
  revision_id: string;
  project_id: string;
  content_hash: string;
  created_at: number;
  manifest: {
    commit: string | null;
    files: Record<string, string>;
    changes: Record<string, Record<string, string>>;
    branch: string | null;
  };
}
export type Registration = Pick<Project, "project_id" | "name" | "version">;
export type Recovery = Registration & {
  registered_root: string;
  reason: string;
  conversation: Pick<
    Conversation,
    "conversation_id" | "state" | "version"
  > | null;
  task: Pick<Task, "task_id" | "state" | "control_version"> | null;
  plans: (State & {
    name: string;
    gpu_plan_id: string;
    consent_hash: string;
    run_id: string | null;
  })[];
};
export interface Snapshot extends Read {
  papers: Paper[];
  papers_version: number;
  paper?: PaperDetail;
  citations?: Citation[];
  revision?: Read & Revision & { citations: Citation[] };
  batches: Batch[];
  run?: RunDetail;
  comparison?: Comparison;
  logs?: Log[];
  queue?: Pick<
    Run,
    "run_id" | "project_id" | "version" | "name" | "state" | "reason"
  >[];
  recovery?: Recovery[];
  slot?: string;
  tasks: Task[];
  conversations: Conversation[];
  requests: RequestRow[];
  review?: Review;
  currentTask?: TaskDetail;
  projects: Project[];
  projects_version: number;
  project?: Project;
  revisions?: Revision[];
  roots?: Root[];
  devices_version?: number;
  devices?: {
    device_id: string;
    name: string;
    role: string;
    revoked_at: number | null;
    version: number;
    expires_at: number | null;
  }[];
  boot_id?: string;
  queue_version?: number;
  paused?: boolean;
  next_cursor: string | null;
}
export type Change = Read & { reset: boolean; more: boolean; next: number };
export type Receipt = State &
  Record<string, string> & { op_id: string; operation: string };
export type Page =
  | "home"
  | "papers"
  | "experiments"
  | "tasks"
  | "inbox"
  | "code"
  | "admin"
  | "settings";
export type Route = {
  page: Page;
  notice?: string;
  dialog?: string;
  project?: string;
  id?: string;
  history?: boolean;
  baseline?: string;
};
export type Operation = (
  path: string,
  version: number,
  data?: Record<string, unknown>,
) => Promise<Receipt | undefined>;
export type Workspace = {
  me: Session;
  snap: Snapshot;
  route: Route;
  go: (next: Route) => void;
  readExtra: <T>(path: string, signal?: AbortSignal) => Promise<T>;
  runFilters: Record<string, string>;
  filterRuns: (batch: string, state: string) => void;
  write: Operation;
  busy: boolean;
  refresh: () => void;
};

export interface Conversation extends State {
  source_files?: Record<string, string>;
  conversation_id: string;
  project_id: string;
  revision_id: string;
  title: string;
  thread_id: string | null;
  epoch: string;
  created_at: number;
  account: string;
  cwd: string;
  reason: string | null;
}
export interface Task extends State {
  task_id: string;
  conversation_id: string;
  project_id: string;
  control_version: number;
  instruction: string;
  turn_id: string | null;
  reason: string | null;
  created_at: number;
  ended_at: number | null;
}
export interface RequestRow extends State {
  project_id: string;
  task_id: string;
  request_id: string;
  kind: string;
  instruction: string;
  expires_at: number;
  delivery: string;
  conversation_id: string;
  created_at: number;
}
export interface TaskDetail extends Task, Read {
  diff: string;
  result: string;
  items: (State & {
    item_id: string;
    item_type: string;
    remote_id: string;
    output: string;
  })[];
  requests: (Pick<
    RequestRow,
    "request_id" | "state" | "delivery" | "kind" | "version"
  > & { effect: string; closed_at: number | null })[];
  intents: (State & {
    intent_id: string;
    action: string;
    text: string;
    reason: string;
  })[];
}
export interface ReviewFile {
  path: string;
  name: string;
  before: string;
  after: string;
  before_hash: string | null;
  after_hash: string;
}
export interface Review extends RequestRow, Read {
  target: {
    project_id: string;
    conversation_id: string;
    epoch: string;
    scope: string;
    scope_hash: string;
    task_id: string;
    item_id: string;
    changes?: { path: string; kind: { type: string } }[];
    account: string;
    files?: ReviewFile[];
    command?: string;
    network?: { host: string; protocol: string; port?: number };
    params: {
      reason?: string;
      cwd?: string;
      kind?: string;
      permissions?: Record<string, unknown>;
    };
    cwd: string;
    policy: string;
    thread_id: string;
    turn_id: string;
    blocked?: string;
    questions?: {
      id: string;
      header: string;
      question: string;
      options: { label: string; description: string }[];
    }[];
  };
  epoch: string;
  control_version: number;
  task_state: string;
  conversation_state: string;
  item_id: string;
  target_hash: string;
  can_accept: number;
  reason: string | null;
  decided_at: number | null;
  attempted_at: number | null;
  written_at: number | null;
  closed_at: number | null;
  item_state: string | null;
  effect: string;
  exit_code: number | null;
  decision_by: string | null;
  seal: {
    at: number;
    exit_code: number | null;
    files: {
      path: string;
      hash: string | null;
      matches: "before" | "after" | "different";
    }[];
  } | null;
}
export type DeviceKind = "cpu" | "gpu";
export type Params = Record<string, number | string>;
export type Hypothesis = {
  direction: "lower" | "higher";
  threshold: number;
  statement: string;
};
export type Condition = {
  name: string;
  form_version: number;
  parameters: Params;
  seed: number | string;
  research?: ResearchOptions;
  revision_id: string;
  device: DeviceKind;
  baseline: number | string | null;
  depends_on: number | null;
  hypothesis: Hypothesis | null;
};
export type Evaluation = Specification["evaluation"] & {
  dataset: string;
  split: string;
};
export type Run = State &
  Omit<Condition, "depends_on" | "baseline"> & {
    run_id: string;
    batch_id: string;
    project_id: string;
    position: number;
    baseline_id: string | null;
    dependency_id: string | null;
    gpu_attempt?: import("./gpu").AttemptTag;
    retry_of: string | null;
    reason: string | null;
    created_at: number;
    started_at: number | null;
    ended_at: number | null;
    exit_code: number | null;
    signal: number | null;
    collection: string | null;
    collection_reason: string | null;
    partial: boolean;
    metrics: (Evaluation & { value: number }) | null;
    actual_revision_id: string | null;
    evaluation: Evaluation;
  };
export type Batch = State & {
  batch_id: string;
  project_id: string;
  title: string;
  created_at: number;
  runs: Run[];
  counts: Record<string, number>;
};
export interface TrainingResult {
  backend: "cpu" | "cuda";
  torch: string;
  steps: number;
  loss: number;
  initial: number;
  history: number[];
  peak_bytes: number | null;
  gradient: number;
  before: number[];
  after: number[];
}
export interface GpuSummary {
  schema: number;
  legacy?: boolean;
  scope: "service_cgroup";
  quality: "complete" | "partial" | "missing" | "invalid";
  source: "measured" | "simulated" | "unknown";
  trace_hash: string | null;
  sample_count: number;
  missing_count: number;
  max_gap_ms: number | null;
  run_peak_b: number | null;
  free_min_b: number | null;
  ram_peak_b: number | null;
  details: {
    reason?: string;
    duration_ms?: number;
    peak_offset_ms?: number | null;
    cuda_window?: {
      quality: string;
      samples?: number;
      peak_b?: number | null;
      max_gap_ns?: number | null;
      unresolved_tail?: number;
      boundaries?: Array<{
        edge: [number, string, number, number];
        pid_b: number;
        ram_b: number;
        free_b: number;
      }>;
    };
    vram_window?: {
      before_first: number;
      between: number;
      after_last: number;
      first_ms: number;
      last_ms: number;
    };
    before?: number;
    after?: number;
    errors?: Record<string, number>;
    cpu_delta_usec?: number | null;
    memory_peak_b?: number | null;
    external_count_max?: number | null;
    external_peak_b?: number | null;
    pressure?: import("./gpu").Pressure;
    failure?: import("./gpu").Failure;
    report?: import("./gpu").ControlEvidence & {
      checkpoint?: import("./gpu").Checkpoint;
      status?: string;
      first_update?: number;
      updates?: number;
    };
    memory_events?: Record<string, number> | null;
    attributed?: boolean;
    uuid?: string;
    driver?: string;
  };
}
export type RunDetail = Read &
  Run & {
    gpu_choice?: import("./gpu").Choice | null;
    probe_status?: string | null;
    training: TrainingResult | null;
    plan: Condition & {
      gpu?: import("./gpu").AttemptTag;
      research?: ResearchOptions & {
        sharing: "available" | "desktop" | "exclusive";
      };
      training?: "cpu" | "cuda";
      min_vram_mib: number;
      argv: string[];
      cwd: string;
      evaluation: Evaluation;
      environment: Record<string, unknown>;
    };
    citations: Citation[];
    plan_hash: string;
    actual: Record<string, unknown> | null;
    pid: number | null;
    boot: string | null;
    invocation: string | null;
    unit: string | null;
    consumed_at: number | null;
    history: {
      occurred_at: number;
      state: string;
      reason: string | null;
      drift:
        | {
            name: string;
            expected: unknown;
            observed: unknown;
          }[]
        | null;
      version: number;
    }[];
    gpu_summary?: GpuSummary | null;
    recent_pressure?: import("./gpu").Pressure | null;
    resource_source?: "simulated" | "measured" | "unknown" | null;
    resource_error?: string | null;
    resources: {
      at: number;
      mono_ns?: number | null;
      cpu_usec: number | null;
      memory_bytes: number | null;
      gpu: Record<string, unknown> | null;
      errors: string[];
    }[];
    artifacts: {
      artifact_id: string;
      name: string;
      size: number;
      sha256: string;
    }[];
    observations: Record<string, unknown> | null;
  };
export type Comparison = Read & {
  base: Run;
  target: Run;
  changed: Record<string, [unknown, unknown]>;
  delta: number | null;
  unit: string;
  reason: string | null;
  direction: string | null;
  hypothesis: string;
  incompatible: string[];
  comparability?: "controlled" | "qualified" | "new_condition" | "incompatible";
  control_differences?: Record<string, unknown>;
  requested_vs_applied?: { purpose: string }[];
  evidence_ids?: string[];
  resource_delta?: {
    throughput: number | null;
    run_peak_b: number | null;
    duration_ms: number | null;
    unit: string | null;
  } | null;
  excluded_cost?: (import("./gpu").GPUPlan["cost"] | null)[];
};
export type Log = Read & {
  text: string;
  stream: string;
  size: number;
  offset: number;
  next: number;
  missing: boolean;
  truncated: boolean;
};
export type NoteKind =
  "author" | "personal" | "ai_summary" | "ai_translation" | "reproduction";
export type Note = {
  kind: NoteKind;
  body: string;
  created_at: number;
  note_id: string;
};
export type RefLocation = {
  section: string;
  printed_page: string;
  pdf_page: number | null;
  equation: string;
  table: string;
  figure: string;
};
export type PaperMeta = {
  paper_id: string;
  title: string;
  authors: string;
  identifier: string;
};
export type Paper = PaperMeta & {
  version: number;
  candidates: string[];
  editions: Edition[];
};
export type Edition = State & {
  edition_id: string;
  paper_id: string;
  label: string;
  stage: string;
  source: string;
  checked_on: string | null;
  scope: string;
  original?: string | null;
  sha256: string | null;
};
export type DetailedEdition = Edition & {
  notes: Note[];
  citations: Citation[];
  verifications: {
    edition_version: number;
    state: string;
    reason: string | null;
    recorded_at: number;
    evidence: Partial<Edition>;
  }[];
};
export type PaperDetail = PaperMeta &
  Read & { version: number; editions: DetailedEdition[] };
export type Citation = State & {
  citation_id: string;
  project_id: string;
  edition_id: string;
  project_name: string;
  project_state: string;
  previous_id: string | null;
  location: RefLocation;
  content: string;
  reason: string;
  review_hash: string;
  verified_version: number | null;
  confirmed_at: number | null;
  detached_at: number | null;
  edition: Edition;
  paper: PaperMeta;
  notes: Note[];
  applications: Application[];
};
export type Application = Pick<
  Revision,
  "manifest" | "content_hash" | "revision_id" | "project_id"
> & {
  version: number;
  application_id: string;
  citation_id: string;
  path: string;
  symbol: string;
  results: {
    result_id: string;
    run_id: string;
    observation: string;
    limitations: string;
    run: Run;
  }[];
};
