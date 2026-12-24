import type { Condition, Read } from "./types";
export type Pair = [number, number];
export type Profile = {
  profile_id: string;
  profile_hash: string;
  revision_id: string;
  version: number;
  spec: {
    level: "L1" | "L2" | "L3";
    workload: string;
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
  valid_for_s?: number;
};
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
  prediction: {
    ids: string[];
    observation_ids: string[];
    observed_lower_b: number | null;
    upper_b: number | null;
    reusable: boolean;
    throughput: number | null;
    range: [number, number] | null;
  };
};
export type Preview = Read & {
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
  version: number;
  profile_id: string;
  original_condition: Condition;
  preview_hash: string;
  selected_candidate_id: string;
  policy: Policy;
};
export type Choice = {
  profile_id: string;
  requested: Condition;
  basis: {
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
