import { currentRead } from "./network";
import type { Condition, Read } from "./types";
export type Pair = [number, number];
export type Profile = {
  profile_id: string;
  profile_hash: string;
  revision_id: string;
  version: number;
  spec: {
    level: "L1" | "L2" | "L3";
    adapter?: string | null;
    cuda_trial?: "bounded-v1";
    allocator_test?: "allocation-test-v1";
    workload: string;
    shape?: { bucket?: string | null };
    pairs: Pair[];
    effective_batch: number;
    bindings: { micro: string; accum: string; purpose?: string };
    fixed: string[];
    restart: "none" | "from_start" | "checkpoint";
  };
};
export type Policy = {
  mode: "recommend" | "auto" | "reproduce";
  allow: "micro_accum_pair"[];
  pairs: Pair[];
  headroom_mib: number;
  independent: string[];
  advice?: "off" | "agent";
  goal?: "throughput" | "memory";
  max_probes?: number;
  probe_timeout_s?: number;
  probe_total_s?: number;
  allow_unmeasured_probe?: boolean;
  max_extra_runs?: number;
  reuse?: "none" | "from_start" | "checkpoint";
  online_change?: boolean;
  cuda_control?: "margin" | "trial_reserve";
  valid_for_s?: number;
};
type Calibration = {
  run_ids: string[];
  verified: number;
  confirmed_oom: number;
  comparisons: number;
  underestimates: number;
  median_absolute_error_b: number | null;
  max_excess_b: number | null;
};

export function calibrationRates(
  c: Pick<
    Calibration,
    "run_ids" | "comparisons" | "underestimates" | "confirmed_oom"
  >,
) {
  const rate = (n: number, total: number) =>
    `${n}/${total}건 (${Math.round((n * 1000) / total) / 10}%)`;
  return [
    c.comparisons
      ? "과소 예측 " + rate(c.underestimates, c.comparisons)
      : "비교할 예측 상단 없음",
    c.run_ids.length
      ? "CUDA 메모리 부족 확인 " + rate(c.confirmed_oom, c.run_ids.length)
      : "확인할 본 학습 없음",
  ];
}
export type Candidate = {
  candidate_id: string;
  pair: Pair;
  condition: Condition;
  differences: Record<string, [unknown, unknown]>;
  eligible: boolean;
  reason: string;
  memory: {
    state_b: number;
    floor_b: number;
    logits_b: number | null;
    activation_b: number | null;
  };
  probe_estimate?: {
    peak_b: number;
    points: { micro: number; peak_b: number; run_id: string }[];
  };
  prediction: {
    calibration?: Calibration;
    ids: string[];
    observation_ids: string[];
    observed_lower_b: number | null;
    upper_b: number | null;
    reusable: boolean;
    throughput: number | null;
    range: [number, number] | null;
  };
};
const adviceLabels: Record<string, string> = {
  available: "요약 준비 완료",
  ready: "요청 전 확인",
  requested: "모의 조언 처리 중",
  verified: "모의 조언 검증 완료",
  unknown: "응답 확인 불가 · 다시 보내지 않습니다",
  limited: "요청 한도 도달",
  invalid: "검증하지 못한 답변을 제외했습니다",
  expired: "동의 기한 또는 조건 만료",
  stale: "분석 대상 변경으로 제외",
};
export const adviceStatus = (state: string) =>
  adviceLabels[state] ?? "조언 상태 미확인";
export type AdviceRef = {
  conversation_id: string;
  task_id: string;
  input_hash: string;
  result_hash: string;
  source_run_id: string | null;
  candidate_ids: string[];
  evidence_ids: string[];
};
type Projection = {
  limits: {
    account: "simulation";
    model: "airm-gpu-mock-v1";
    max_tasks: 1;
    max_requests: 1;
    valid_for_s: 300;
  };
  input_hash: string;
  bytes: number;
  source_run_id: string | null;
  summary: {
    revision_id: string;
    preview_hash: string;
    candidates: Pick<Candidate, "candidate_id" | "pair" | "eligible">[];
    locations: { lines: Pair; kind: string; evidence_id: string }[];
    truncated: boolean;
    observation: null | {
      source: "measured" | "simulated" | "unknown";
      quality: string;
      peak_b: number | null;
      free_min_b: number | null;
      missing: number;
      samples: number;
      gap_ns: number | null;
      failure: string | null;
      pressure_episodes: number | null;
    };
  };
};
export type Consultation = Projection & {
  state:
    | "ready"
    | "requested"
    | "verified"
    | "unknown"
    | "invalid"
    | "limited"
    | "expired"
    | "stale";
  project_id: string;
  conversation_id: string;
  epoch: string;
  version: number;
  expires_at: number;
  requests_left: number;
  consent_hash?: string;
  requested_at: number | null;
  result_hash?: string;
  result?: {
    revision_id: string;
    input_hash: string;
    expected_effect: string;
    risks: string[];
    verification: string[];
    candidate_ids: string[];
    findings: { lines: Pair; evidence_id: string; confidence: string }[];
  };
};
export type Advisory =
  | { state: "disabled" | "unavailable" }
  | (Projection & { state: "available" })
  | Consultation;

export function adviceLink(
  view?: Preview,
  selected?: string,
): { advice_hash?: string } {
  const a = view?.advisory;
  if (
    view?.policy.advice === "agent" &&
    selected &&
    /^[a-f0-9]{64}$/.test(selected) &&
    a?.state === "verified" &&
    a.result_hash === selected &&
    a.summary.preview_hash === view.preview_hash &&
    a.summary.revision_id === view.requested.revision_id &&
    a.result?.input_hash === a.input_hash &&
    a.result.revision_id === a.summary.revision_id
  )
    return { advice_hash: selected };
  return {};
}
export type Preview = Read & {
  advisory?: Advisory;
  draft_blocked?: string | null;
  preview_hash: string;
  profile_hash: string | null;
  project_version: number;
  level: string;
  requested: Condition;
  policy: Policy;
  locked: string[];
  budget: {
    free_b: number | null;
    minimum_b: number;
    headroom_b: number;
    limit_b: number | null;
    capacity_b: number | null;
    source: string;
    availability: string;
  };
  host: {
    ram_b: number | null;
    disk_b: number | null;
    ancestors_checked: boolean;
  };
  observed_at: number;
  warnings: string[];
  recommended_id: string | null;
  candidates: Candidate[];
  static: { source: string; locations: { line: number; kind: string }[] };
  argv: string[];
};
export type Selection = {
  advice_hash?: string;
  version: number;
  profile_id: string;
  original_condition: Condition;
  preview_hash: string;
  selected_candidate_id: string;
  policy: Policy;
};
export type BatchReview = {
  view: Preview;
  profile_id: string;
  advice_hash?: string;
};

export function selectCandidate(
  original_condition: Condition,
  { view, profile_id, advice_hash }: BatchReview,
  item: Candidate,
): Selection {
  return {
    version: view.project_version,
    profile_id,
    original_condition,
    preview_hash: view.preview_hash,
    selected_candidate_id: item.candidate_id,
    policy: view.policy,
    ...adviceLink(view, advice_hash),
  };
}

// A snapshot belongs to the exact edited row. A clone, an edited condition
// and a later project generation all need their own calculation.
export function commonChoices(
  rows: Condition[],
  reviews: ReadonlyMap<Condition, BatchReview>,
  latest: Read,
  version: number,
) {
  const groups = new Map<Condition, BatchReview>();
  let sequence: number | undefined;
  for (const row of rows) {
    if (row.device !== "gpu") continue;
    const review = reviews.get(row);
    if (!review) return;
    const { view } = review;
    sequence ??= view.as_of_seq;
    if (
      view.as_of_seq !== sequence ||
      view.policy.mode !== "recommend" ||
      !view.profile_hash ||
      view.project_version !== version ||
      !currentRead(view, latest, latest.as_of_seq)
    )
      return;
    groups.set(row, review);
  }
  if (groups.size < 2) return;
  const first = groups.values().next().value!;
  const choices = [];
  for (const { pair } of first.view.candidates) {
    const [mb, ga] = pair;
    const matches = ([m, g]: Pair) => m === mb && g === ga;
    const selected = new Map<Condition, Selection>();
    const replacements = new Map<Condition, Condition>();
    let unanimous = true;
    for (const [row, review] of groups) {
      const { view } = review;
      const item = view.candidates.find((c) => matches(c.pair));
      if (
        !item?.eligible ||
        !view.policy.pairs.some(matches) ||
        item.condition.device !== "gpu" ||
        item.condition.revision_id !== row.revision_id
      )
        break;
      unanimous &&= item.candidate_id === view.recommended_id;
      replacements.set(row, item.condition);
      selected.set(item.condition, selectCandidate(row, review, item));
    }
    if (selected.size === groups.size)
      choices.push({
        pair,
        unanimous,
        rows: rows.map((row) => replacements.get(row) ?? row),
        selected,
      });
  }
  return choices;
}

export type Choice = {
  profile_id: string;
  requested: Condition;
  basis: {
    advice?: AdviceRef;
    advice_unavailable?: boolean;
    selected: Candidate;
    locked: string[];
    observed_at: number;
    policy: Policy;
    profile_hash: string;
  };
  preview_hash: string;
};
export const permittedPairs = (pairs: Pair[], allowed: string[]) =>
  pairs.filter((p) => allowed.includes(p.join("×")));
export const activeChoice = (
  choice: Selection,
  version: number,
  profiles: string[],
) => choice.version === version && profiles.includes(choice.profile_id);
export function choicePayload(
  rows: Condition[],
  selected: Map<Condition, Selection>,
) {
  const gpu_choices = rows.flatMap((row, i) => {
    const choice = selected.get(row);
    if (!choice) return [];
    const { version: _, ...wire } = choice;
    return [{ position: i + 1, ...wire }];
  });
  return gpu_choices.length ? { gpu_choices } : {};
}
const grades: Record<string, string> = {
  controlled: "통제 조건 충족",
  qualified: "비교에 제한 있음",
  new_condition: "별도 연구 조건",
  incompatible: "비교 불가",
};
export const grade = (value?: string) =>
  value ? (grades[value] ?? "통제 여부 미확인") : "";

export const initialBudget = {
  probes: "0",
  timeout: "120",
  total: "300",
  valid: "28800",
  unmeasured: false,
  restart: false,
  checkpoint: false,
  online: "off" as "off" | "shrink_next" | "save_and_exit",
  cudaControl: undefined as Policy["cuda_control"],
  goal: "throughput" as "throughput" | "memory",
};
export type BudgetInput = typeof initialBudget;
export const validMargin = (mib: number) =>
  Number.isInteger(mib) && mib >= 0 && mib <= 2 ** 31;
export function planPolicy(
  mode: Policy["mode"],
  base: Pick<Policy, "allow" | "pairs" | "headroom_mib" | "independent">,
  limits: BudgetInput,
): Policy | undefined {
  const integer = (s: string, min: number, max: number) =>
    /^\d+$/.test(s) && Number(s) >= min && Number(s) <= max;
  if (!validMargin(base.headroom_mib)) return;
  if (mode === "recommend") return { ...base, mode };
  if (!integer(limits.valid, 1, 604800)) return;
  const valid_for_s = Number(limits.valid);
  if (mode === "reproduce")
    return { ...base, mode, pairs: [], allow: [], valid_for_s };
  if (
    (limits.online !== "off" &&
      (limits.restart ||
        limits.checkpoint ||
        base.headroom_mib === 0 ||
        (limits.online === "shrink_next" &&
          (base.pairs.length < 2 || !Number(limits.probes))))) ||
    (limits.restart && (limits.checkpoint || base.pairs.length < 2)) ||
    !integer(limits.probes, 0, 32) ||
    !integer(limits.timeout, 1, 86400) ||
    !integer(limits.total, 1, 86400) ||
    (Number(limits.probes) > 0 && Number(limits.total) < Number(limits.timeout))
  )
    return;
  const pause = limits.checkpoint || limits.online === "save_and_exit";
  const physical = limits.online !== "off" && limits.cudaControl;
  if (
    physical &&
    (!limits.unmeasured ||
      Number(limits.probes) < base.pairs.length ||
      base.headroom_mib < 1025 ||
      base.headroom_mib > 8192)
  )
    return;
  return {
    ...base,
    mode,
    ...(limits.online !== "off" && { online_change: true }),
    ...(physical && { cuda_control: physical }),
    goal: limits.goal,
    max_probes: Number(limits.probes),
    probe_timeout_s: Number(limits.timeout),
    probe_total_s: Number(limits.total),
    allow_unmeasured_probe: Number(limits.probes) > 0 && limits.unmeasured,
    max_extra_runs: limits.restart || pause ? 1 : 0,
    reuse: limits.restart ? "from_start" : pause ? "checkpoint" : "none",
    valid_for_s,
  };
}
export const finalRun = (r: { state: string }) =>
  ["succeeded", "failed", "cancelled", "interrupted", "skipped"].includes(
    r.state,
  );
export const canDraft = (
  row: Condition,
  runs: { run_id: string; state: string; gpu_attempt?: AttemptTag }[] = [],
) =>
  row.depends_on === null &&
  (row.baseline === null ||
    runs.some((r) => r.run_id === row.baseline && !isProbe(r) && finalRun(r)));
export type AttemptTag = {
  gpu_plan_id: string;
  purpose: "probe" | "train" | "retry" | "resume";
  ordinal: number;
};
export const isProbe = (r: { gpu_attempt?: AttemptTag }) =>
  r.gpu_attempt?.purpose === "probe";
export type Pressure = {
  headroom_b: number;
  active: boolean;
  episodes: number;
  external_baseline_b: number | null;
  external_jump_b: number | null;
};
export type Failure = {
  allocator_test?: true;
  class: string;
  guard: string | null;
  phase: string | null;
  requested_b: number | null;
  cuda_evidence: boolean;
  rising: boolean;
  reducible: boolean;
};
export type Checkpoint = {
  next_update: number;
  manifest_hash: string;
  bytes: number;
};
export type ControlEvidence = {
  cuda_control?: Policy["cuda_control"];
  control?: {
    state: "applied" | "rejected" | "unknown" | "idle";
    action: "save_and_exit" | "shrink_next";
    ack?: {
      seq: number | null;
      after_update: number;
      applied_update: number | null;
      reason: string | null;
    } | null;
    request_hash?: string | null;
  } | null;
  segments?: { start: number; end: number; pair: Pair }[] | null;
  segment_work?: { updates: number; samples: number; tokens: number }[] | null;
};
export type Attempt = AttemptTag & {
  run_id: string;
  retry_of?: string | null;
  resume_from_run_id?: string | null;
  manifest_hash?: string | null;
  state: string;
  reason: string | null;
  verdict: string | null;
  started_at: number | null;
  consumed_at: number | null;
  selection: {
    pair: Pair;
    prediction: Candidate["prediction"];
    budget: Preview["budget"];
    required_b: number;
    max_probed_micro: number | null;
    estimated_s: [number, number] | null;
    reason: string;
    timeout_s: number | null;
    fixed_reason?: string;
    control_probe?: string;
  };
  measurement: ControlEvidence & {
    duration_ms: number | null;
    source: string | null;
    quality: string | null;
    cuda_quality?: string;
    peak_b: number | null;
    error_b: number | null;
    throughput: number | null;
    timed_ms?: number | null;
    timed_units?: number | null;
    tokens?: number | null;
    unit: string | null;
    probe_status: string | null;
    report_status: string | null;
    checkpoint?: Checkpoint | null;
    first_update?: number | null;
    updates?: number | null;
    combined?: {
      source: string;
      throughput: number;
      timed_units: number;
      tokens: number;
      updates: number;
      timed_ms: number;
      resume_first_ms?: number;
    } | null;
    failure?: Failure | null;
    pressure?: Pressure | null;
  };
};
export type GPUPlan = {
  advice_unavailable?: boolean;
  gpu_plan_id: string;
  version: number;
  state: string;
  reason: string | null;
  profile_id: string;
  revision_id: string;
  prior_plan_id: string | null;
  project_id: string;
  scope_hash: string;
  consent_hash: string;
  expires_at: number;
  next_check_at: number | null;
  requested: Condition;
  policy: Policy;
  issued: number;
  remaining: number;
  max_starts: number;
  grant: {
    adapter?: "t23-transformer-8-v1";
    cuda_trial?: "bounded-v1";
    allocator_test?: "allocation-test-v1";
    advice?: AdviceRef;
    profile_hash: string;
    environment_hash: string;
    content_hash: string;
    project_version: number;
    gpu_uuid: string;
    level: string;
    argv: string[];
    locked: string[];
    original_micro: number;
    online?: {
      action: "save_and_exit" | "shrink_next";
      headroom_b: number;
      valid_until_update: number;
      source: "simulated" | "measured";
      cuda_control?: Policy["cuda_control"];
    };
    checkpoint?: {
      pause_at: number;
      max_copy_b: number;
      additional_ram_b: number;
      additional_vram_b: number;
    };
    limits: Record<string, unknown>;
    candidates: Pick<Candidate, "pair" | "differences" | "candidate_id">[];
  };
  pairs: Pair[];
  attempts: Attempt[];
  cost: {
    observed_ms: {
      probe: number;
      failed_main: number;
      successful_main: number;
      checkpoint?: number;
    };
    prepare_ms: number;
    cleanup_ms: number;
    unmeasured_runs: number;
    elapsed_ms: number | null;
    effective?: { tokens: number; tokens_per_second: number } | null;
    includes_simulation?: boolean;
    probes_left: number;
    probes_issued: number;
    probe_time_left_ms: number | null;
    extra_left: number;
    closed: boolean;
    missing_phases: Record<string, number>;
  };
  history?: {
    state: string;
    version: number;
    actor_kind: string;
    reason: string | null;
    time: number;
  }[];
};
export type PlanPage = { plans: GPUPlan[]; next_cursor: string | null };

export function maxProbed(attempts: Attempt[]): number | null {
  const accepted = attempts
    .filter((a) => a.purpose === "probe" && a.verdict === "passed")
    .map((a) => a.selection.pair[0]);
  return accepted.length ? Math.max(...accepted) : null;
}
