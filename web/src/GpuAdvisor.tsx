import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { memory } from "./GpuObservation";
import { AdviceRecord, GpuConsultation } from "./GpuConsultation";
import {
  adviceLink,
  calibrationRates,
  selectCandidate,
  validMargin,
  type BatchReview,
  permittedPairs,
  grade,
  initialBudget,
  planPolicy,
  canDraft,
} from "./gpu";
import type { Candidate, Choice, Policy, Preview, Selection } from "./gpu";
import type { Comparison, Condition, Read, Workspace } from "./types";
import { api, currentRead, Fault, explain } from "./network";
import { short, time } from "./ui";

const messages: Record<string, string> = {
  profile_required:
    "프로필 없이 실행할 수 있습니다. 변경 후보는 PC에서 등록한 뒤 확인할 수 있습니다.",
  edited_arguments: "명령 인자가 등록 양식과 달라 직접 확인이 필요합니다.",
  variable_locked: "마이크로배치 또는 누적 횟수가 독립변수로 잠겨 있습니다.",
  no_permission: "허용할 조합을 선택하세요.",
  variable_groups: "동일한 유효 단위 묶음을 확인하지 못했습니다.",
  original_pair: "원안의 배치와 누적 횟수를 등록한 조합에 맞추세요.",
  training_only: "일반 학습용 인자를 선택하세요.",
  internal_unverified:
    "프로필은 선언값입니다. 실제 학습 단계와 손실 분모는 미확인입니다.",
  gpu_coexistence: "다른 앱 사용 중 · 여유 범위에서 공존 가능",
  gpu_pressure: "장치 부하가 높아 속도가 달라질 수 있습니다.",
  gpu_telemetry: "온도 또는 사용률 미측정",
  low_vram: "장치 여유가 적습니다.",
  absent: "장치 없음 · 시작 대기",
  probe_error: "장치 조회 실패 · 시작 대기",
  insufficient_memory: "시작 하한 미달 · 여유 대기",
  requires_start_window: "선택한 공유 조건을 시작 직전에 다시 확인합니다.",
  local_only: "외부 전송 없이 로컬 근거만 사용합니다.",
  capacity: "안전 여유 또는 상한 초과",
  ram_capacity: "RAM 필요량이 현재 여유 또는 상한을 초과합니다.",
  disk_capacity: "예상 출력이 저장 여유를 초과합니다.",
  estimate_only: "선언값으로 계산한 하한만 확인",
  history: "검증한 단계 이력",
  observed_lower: "과거 관측 하한만 확인 · 상단 미확정",
};
const message = (k: string) => messages[k] ?? k;
const example = {
  schema: 1,
  level: "L1",
  workload: "transformer",
  model: {
    total: 100000000,
    trainable: 100000000,
    weights: "fp32",
    grads: "fp32",
    master: "none",
    optimizer: "adamw_fp32",
    autocast: "bf16",
  },
  shape: {
    unit: "samples",
    tokens_max: 512,
    vocab: 32000,
    valid_tokens: "loss_mask",
  },
  bindings: { micro: "mb", accum: "ga", purpose: "phase" },
  pairs: [
    [1, 16],
    [2, 8],
    [4, 4],
    [8, 2],
  ],
  effective_batch: 16,
  fixed: ["seed", "optimizer", "dataset", "split"],
  loss_reduction: "sum_over_valid_tokens",
  probe_value: "probe",
  train_value: "train",
};

export function ProfileManager({ w }: { w: Workspace }) {
  const p = w.snap.project!;
  const revisions = w.snap.revisions ?? [];
  const [rid, revision] = useState(revisions[0]?.revision_id ?? "");
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  if (
    !p.spec.research ||
    !p.spec.gpu_uuid ||
    p.state !== "active" ||
    !revisions.length
  )
    return null;
  const admin = w.me.role === "admin" && !w.me.private;
  const profiles = p.gpu_profiles ?? [];
  const control = p.gpu_control;
  async function register() {
    let spec: unknown;
    try {
      spec = JSON.parse(draft);
    } catch {
      setError("JSON 형식과 따옴표를 확인하세요.");
      return;
    }
    setError("");
    if (
      await w.write("/projects/" + p.project_id + "/gpu-profiles", p.version, {
        revision_id: rid,
        scope_hash: p.scope_hash,
        spec,
      })
    )
      setDraft("");
  }
  return (
    <details className="panel gpu-panel">
      <summary>
        GPU 학습 프로필
        {profiles.length > 0 && (
          <>
            {" "}
            ·{" "}
            <b>
              {profiles[0].spec.level} · {profiles[0].spec.workload}
            </b>
            {profiles.length > 1 && " 외 " + (profiles.length - 1) + "개"}
          </>
        )}
      </summary>
      <p>
        코드 버전과 기존 명령 인자에 맞춘 배치 조합입니다. 등록해도 실행되지는
        않습니다.
      </p>
      {control && (
        <div className="entry">
          <b>이 서버의 GPU 계획 · {control.enabled ? "켜짐" : "꺼짐"}</b>
          <p>
            모든 프로젝트에 적용됩니다. 끄면 아직 시작권을 쓰지 않은 계획과 추가
            발급을 중지합니다. 시작한 작업은 계속 추적합니다.
          </p>
          {admin && (
            <button
              type="button"
              disabled={w.busy}
              onClick={() => {
                if (
                  !control.enabled ||
                  confirm(
                    "모든 프로젝트의 추가 GPU 실행과 대기 중인 위임을 중지할까요?",
                  )
                )
                  void w.write("/gpu-control", control.version, {
                    enabled: !control.enabled,
                  });
              }}
            >
              {control.enabled ? "GPU 계획 끄기" : "GPU 계획 켜기"}
            </button>
          )}
        </div>
      )}
      {profiles.map((r) => (
        <section className="entry" key={r.profile_id}>
          <b>
            {r.spec.level} · {r.spec.workload} · {short(r.profile_id)}
          </b>
          <p>
            코드 {short(r.revision_id)} · 유효 배치 {r.spec.effective_batch} ·{" "}
            {r.spec.pairs.map((x) => x.join(" × ")).join(", ")}
          </p>
          <details>
            <summary>잠금과 등록 내용</summary>
            <code>{r.profile_hash}</code>
            <pre>{JSON.stringify(r.spec, null, 2)}</pre>
            {admin && (
              <button
                type="button"
                disabled={w.busy}
                onClick={() =>
                  void w.write(
                    "/gpu-profiles/" + r.profile_id + "/retire",
                    r.version,
                  )
                }
              >
                향후 사용 중지
              </button>
            )}
          </details>
        </section>
      ))}
      {admin ? (
        <div className="stack">
          <label>
            대상 코드 버전
            <select value={rid} onChange={(e) => revision(e.target.value)}>
              {revisions.map((r) => (
                <option key={r.revision_id} value={r.revision_id}>
                  {short(r.revision_id)} · {time(r.created_at)}
                </option>
              ))}
            </select>
          </label>
          <p>등록된 인자</p>
          <pre>{JSON.stringify(p.spec.research.arguments)}</pre>
          <label>
            프로필 JSON
            <textarea
              className="mono"
              rows={8}
              spellCheck={false}
              placeholder="등록한 양식의 매개변수 이름과 자료형을 사용하세요."
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <div className="actions">
            <button
              type="button"
              disabled={!!draft}
              onClick={() => setDraft(JSON.stringify(example, null, 2))}
            >
              예시 불러오기
            </button>
            <button
              type="button"
              disabled={
                !draft ||
                w.busy ||
                !revisions.some((r) => r.revision_id === rid)
              }
              onClick={() => void register()}
            >
              프로필 등록
            </button>
          </div>
        </div>
      ) : (
        <small>등록과 사용 중지는 PC 관리 화면에서 할 수 있습니다.</small>
      )}
    </details>
  );
}

function Differences({ values }: { values: Candidate["differences"] }) {
  return (
    <div>
      {Object.entries(values).map(([k, [a, b]]) => (
        <div className="mono" key={k}>
          {k} · {JSON.stringify(a)} → {JSON.stringify(b)}
        </div>
      ))}
      {!Object.keys(values).length && "원안 유지"}
    </div>
  );
}
export function Applied({
  selected,
  row,
}: {
  selected: Selection;
  row: Condition;
}) {
  const prior = selected.original_condition.parameters;
  const values: Candidate["differences"] = {};
  for (const [k, b] of Object.entries(row.parameters))
    if (prior[k] !== b) values[k] = [prior[k], b];
  return (
    <div className="gpu-applied">
      <b>추천 적용됨</b>
      {selected.advice_hash && (
        <p>모의 조언 근거 · {short(selected.advice_hash)}</p>
      )}
      <Differences values={values} />
      <small>
        프로필 {short(selected.profile_id)} · 조건 편집 시 추천 연결 해제
      </small>
    </div>
  );
}
function HistoryEvidence({ candidate }: { candidate: Candidate }) {
  const { prediction, probe_estimate: estimate } = candidate;
  const c = prediction.calibration;
  if (estimate)
    return (
      <div>
        <p>시험 순서 참고 · 내삽값 {memory(estimate.peak_b)}</p>
        <small>
          같은 입력·커널 구간으로 지정한 두 개 이상 크기의 관측값을
          이용했습니다. 실행 허용량에는 반영하지 않습니다.
        </small>
        <details>
          <summary>내삽 근거</summary>
          {estimate.points.map((point) => (
            <p key={point.run_id}>
              마이크로배치 {point.micro} · {memory(point.peak_b)}
              <br />
              <code>{point.run_id}</code>
            </p>
          ))}
        </details>
      </div>
    );
  if (!c) return null;
  return (
    <div>
      <p>
        최근 본 학습 {c.run_ids.length}건 중 {c.verified}건의 측정값을
        검증했습니다.
      </p>
      {calibrationRates(c).map((label) => (
        <div key={label}>{label}</div>
      ))}
      {c.comparisons > 0 && (
        <small>
          최대 초과 {memory(c.max_excess_b)} · 절대 오차 중앙값{" "}
          {memory(c.median_absolute_error_b)}
        </small>
      )}
      {prediction.throughput != null && prediction.range && (
        <p>
          워밍업 제외 처리량 중앙값 {prediction.throughput.toFixed(1)} 유효
          토큰/초 ({prediction.range.map((v) => v.toFixed(1)).join(" ~ ")})
        </p>
      )}
    </div>
  );
}
export function ChoiceRecord({ choice: c }: { choice: Choice }) {
  const { selected: s } = c.basis;
  return (
    <section className="panel gpu-panel">
      <h3>추천 선택 근거</h3>
      <AdviceRecord
        link={c.basis.advice}
        unavailable={c.basis.advice_unavailable}
      />
      <p>
        {s.pair.join(" × ")} · {message(s.reason)} · {time(c.basis.observed_at)}
      </p>
      <Differences values={s.differences} />
      <p>
        상태 하한 {memory(s.memory.state_b)} · 예측 상단{" "}
        {memory(s.prediction.upper_b)}
      </p>
      <p>과거 관측 하한 {memory(s.prediction.observed_lower_b)}</p>
      <HistoryEvidence candidate={s} />
      <details>
        <summary>원안과 잠금 내역</summary>
        <p>관측 실행 {s.prediction.observation_ids.join(", ") || "없음"}</p>
        <p>잠금 {c.basis.locked.join(", ")}</p>
        <pre>{JSON.stringify(c.requested, null, 2)}</pre>
        <code>{c.preview_hash}</code>
      </details>
    </section>
  );
}
function difference(value: number | null | undefined, unit: string, scale = 1) {
  if (value == null) return "비교 불가";
  return (
    (value / scale).toLocaleString("ko-KR", {
      signDisplay: "exceptZero",
      maximumSignificantDigits: 6,
    }) +
    "\u00a0" +
    unit
  );
}

export function ControlDifferences({ c }: { c: Comparison }) {
  if (!c.comparability) return null;
  const delta = c.resource_delta;
  return (
    <section className="entry gpu-panel">
      <h3>{grade(c.comparability)}</h3>
      {c.comparability !== "controlled" && (
        <p>
          통제되지 않은 차이가 있거나 근거가 부족해 가설 판정을 보류했습니다.
        </p>
      )}
      <p>
        대상 − 기준 · 실행 본문 {difference(delta?.duration_ms, "초", 1000)} ·
        전체 관측 피크 {difference(delta?.run_peak_b, "MiB", 2 ** 20)}
      </p>
      <p>
        첫 갱신 제외 처리량 차이{" "}
        {difference(delta?.throughput, (delta?.unit ?? "tokens") + "/s")}.
        {delta?.throughput != null &&
          c.requested_vs_applied?.some((r) => r.purpose === "resume") &&
          " 재개한 실행은 저장 전 구간과 재개 직후 첫 갱신을 포함합니다."}{" "}
        외부 부하에 따라 달라질 수 있습니다.
      </p>
      {c.excluded_cost?.some((cost) => cost?.includes_simulation) && (
        <small>
          모의 결과가 포함됐습니다. 모의 본문 시간은 계획의 실제 경과 시간과
          다를 수 있습니다.
        </small>
      )}
      {c.excluded_cost?.map(
        (cost, i) =>
          cost?.closed &&
          cost.elapsed_ms != null && (
            <small key={i}>
              {i ? "대상" : "기준"} 계획 전체 · 시험·대기 포함{" "}
              {(cost.elapsed_ms / 1000).toLocaleString("ko-KR")}초
              {cost.effective && (
                <>
                  {" "}
                  ·{" "}
                  {cost.effective.tokens_per_second.toLocaleString("ko-KR", {
                    maximumFractionDigits: 2,
                  })}{" "}
                  토큰/초
                </>
              )}
            </small>
          ),
      )}
      <details>
        <summary>통제 차이와 적용 근거</summary>
        <pre>
          {JSON.stringify(
            {
              통제차이: c.control_differences,
              원안과적용: c.requested_vs_applied,
              제외비용: c.excluded_cost,
              자원차이: c.resource_delta,
              근거: c.evidence_ids,
            },
            null,
            2,
          )}
        </pre>
      </details>
    </section>
  );
}

export function GpuAdvisor({
  w,
  row,
  selected,
  apply,
  share,
  observe,
  floor,
  mode,
  changeMode,
  prior,
  single,
  done,
}: {
  w: Workspace;
  mode: Policy["mode"];
  changeMode: (v: Policy["mode"]) => void;
  prior?: import("./gpu").GPUPlan;
  single: boolean;
  done: () => void;
  row: Condition;
  selected?: Selection;
  observe: (view: Read) => void;
  floor: number;
  share?: (row: Condition, review: BatchReview) => () => void;
  apply: (row: Condition, decision?: Selection) => void;
}) {
  const p = w.snap.project!;
  const profiles = (p.gpu_profiles ?? []).filter(
    (r) => r.revision_id === row.revision_id,
  );
  // Pin the actual choice while other devices register or retire profiles.
  const [id, choose] = useState(
    prior?.profile_id ?? profiles[0]?.profile_id ?? "",
  );
  const profile = profiles.find((r) => r.profile_id === id);
  const transformer = profile?.spec.adapter === "t23-transformer-8-v1";
  const packedTokens =
    transformer && profile.spec.shape?.bucket === "packed_tokens96_384";
  const [space, headroom] = useState("768");
  const [locked, independent] = useState<string[]>(
    prior?.policy.independent ?? [],
  );
  const [subset, permit] = useState<string[]>();
  const pairs = profile?.spec.pairs ?? [];
  const allowed = subset ?? pairs.map((x) => x.join("×"));
  const [pending, setPending] = useState(false);
  const [error, issue] = useState("");
  const [result, show] = useState<{
    data: Preview;
    stamp: string;
    serial: number;
  }>();
  const previewNumber = useRef(0);
  const running = useRef<AbortController | undefined>(undefined);
  const [limits, editLimits] = useState(initialBudget);
  const planning = mode !== "recommend";
  const available = !!(single && p.gpu_control?.enabled && profile);
  const [consult, optIn] = useState(false);
  const [attachment, attach] = useState<string>();
  const optional = p.spec.simulation && mode !== "reproduce";
  const advice = optional && consult;
  const margin = /^\d+$/.test(space) ? Number(space) : Number.NaN;
  const local = planPolicy(
    mode,
    {
      allow: ["micro_accum_pair"],
      pairs: permittedPairs(pairs, allowed),
      independent: locked,
      headroom_mib: margin,
    },
    limits,
  );
  const policy: Policy | undefined =
    local && advice ? { ...local, advice: "agent" } : local;
  const independentRow = canDraft(
    row,
    w.snap.batches.flatMap((b) => b.runs),
  );
  const trialReady =
    !transformer ||
    (String(row.seed) === "179" &&
      (mode !== "auto" ||
        (limits.unmeasured &&
          Number(limits.probes) > 0 &&
          Number(limits.probes) <= allowed.length &&
          Number(limits.timeout) <= 40 &&
          (limits.goal === "memory" ||
            (packedTokens &&
              allowed.length === 2 &&
              Number(limits.probes) === 2)))));
  const allowedPlan =
    trialReady &&
    available &&
    independentRow &&
    (mode !== "auto" ||
      (profile?.spec.level !== "L1" && !!policy?.pairs.length));
  const body = {
    project_version: p.version,
    scope_hash: p.scope_hash,
    condition: row,
    profile_id: profile?.profile_id,
    policy,
  };
  const stamp = JSON.stringify([
    w.me.session_id,
    w.snap.generation,
    p.gpu_control?.version,
    body,
  ]);
  useEffect(
    () => () => {
      running.current?.abort();
      running.current = undefined;
    },
    [stamp],
  );
  useEffect(() => {
    setPending(false);
    attach(undefined);
    show(undefined);
    issue("");
  }, [stamp]);
  const preview =
    result?.stamp === stamp && currentRead(result.data, w.snap, floor)
      ? result.data
      : undefined;
  const linked = adviceLink(preview, attachment);
  const profileId = profile?.profile_id;
  useLayoutEffect(() => {
    if (share && preview && profileId && !selected && !planning)
      return share(row, {
        view: preview,
        profile_id: profileId,
        ...adviceLink(preview, attachment),
      });
  }, [share, preview, profileId, selected, planning, row, attachment]);
  const measured =
    preview?.budget.source === "measured" &&
    profile?.spec.cuda_trial === "bounded-v1";
  const canMeasure =
    measured &&
    limits.unmeasured &&
    Number(limits.probes) >= allowed.length &&
    margin >= 1025 &&
    margin <= 8192;
  const canAdjust =
    (preview?.budget.source === "simulated" || canMeasure) &&
    preview?.level === "L3" &&
    preview.draft_blocked === null;
  async function calculate() {
    if (
      !policy ||
      w.busy ||
      document.hidden ||
      !navigator.onLine ||
      running.current
    )
      return;
    const controller = new AbortController();
    running.current = controller;
    setPending(true);
    attach(undefined);
    show(undefined);
    issue("");
    try {
      const data = await api<Preview>(
        "/projects/" + p.project_id + "/gpu-preview",
        { body, csrf: w.me.csrf, signal: controller.signal },
      );
      if (controller.signal.aborted || document.hidden || !navigator.onLine)
        return;
      if (
        !currentRead(data, w.snap, w.snap.as_of_seq) ||
        data.project_version !== p.version ||
        data.profile_hash !== (profile?.profile_hash ?? null)
      )
        throw new Fault(409, "stale");
      observe(data);
      show({ data, stamp, serial: ++previewNumber.current });
    } catch (e) {
      if (!controller.signal.aborted) {
        issue((e as Error).message);
        if (e instanceof Fault && [401, 403, 409, 410].includes(e.status))
          w.refresh();
      }
    } finally {
      if (running.current === controller) {
        running.current = undefined;
        setPending(false);
      }
    }
  }
  async function saveDraft() {
    if (
      !planning ||
      !preview ||
      preview.draft_blocked !== null ||
      !profile ||
      !allowedPlan ||
      !policy ||
      w.busy ||
      document.hidden ||
      !navigator.onLine
    )
      return;
    const saved = await w.write(
      "/projects/" + p.project_id + "/gpu-plans",
      p.version,
      {
        condition: row,
        profile_id: profile.profile_id,
        policy,
        preview_hash: preview.preview_hash,
        ...linked,
        scope_hash: p.scope_hash,
        ...(prior ? { prior_plan_id: prior.gpu_plan_id } : {}),
      },
    );
    if (saved) done();
  }
  if (selected)
    return (
      <section className="gpu-panel">
        <Applied selected={selected} row={row} />
        <div className="actions">
          <button
            type="button"
            onClick={() => apply(selected.original_condition)}
          >
            원안으로 복귀
          </button>
          <button type="button" onClick={() => apply({ ...row })}>
            현재 값으로 자유 실행
          </button>
        </div>
      </section>
    );
  return (
    <details className="gpu-panel">
      <summary>GPU 설정 검토</summary>
      {transformer ? (
        <p>
          T23 가변 길이 Transformer는 계획 전용입니다. 시드 179, 유효 배치 32로
          원안을 재현하거나 자동 선택할 수 있습니다. 시험은 4회, 본 학습은 8회
          갱신합니다. 기본값은 여유 우선입니다.
        </p>
      ) : (
        <p>
          기본은 자유 실행입니다. 추천 계산은 조건을 바꾸거나 실행을 등록하지
          않습니다.
        </p>
      )}
      {id && !profile && (
        <p role="alert">
          선택한 프로필이 폐기됐습니다. 새 프로필을 직접 선택하세요.
        </p>
      )}
      <div className="fields">
        {profiles.length > 0 && (
          <label>
            프로필
            <select
              value={profile?.profile_id ?? ""}
              onChange={(e) => {
                optIn(false);
                choose(e.target.value);
                permit(undefined);
                editLimits(initialBudget);
                changeMode("recommend");
              }}
            >
              {!profile && (
                <option value="" disabled>
                  프로필 선택
                </option>
              )}
              {profiles.map((r) => (
                <option key={r.profile_id} value={r.profile_id}>
                  {r.spec.level} · {r.spec.workload} · {short(r.profile_id)}
                </option>
              ))}
            </select>
          </label>
        )}
        <label>
          남길 여유 (MiB)
          <input
            type="text"
            inputMode="numeric"
            value={space}
            aria-invalid={!validMargin(margin)}
            onChange={(e) => headroom(e.target.value)}
          />
        </label>
        {!validMargin(margin) && (
          <small role="alert">
            추천을 계산하려면 남길 여유를 0~2,147,483,648 사이의 정수로
            입력하세요.
          </small>
        )}
      </div>
      {available && (
        <label>
          실행 방식
          <select
            value={mode}
            onChange={(e) => {
              optIn(false);
              changeMode(e.target.value as Policy["mode"]);
              editLimits(
                transformer
                  ? {
                      ...initialBudget,
                      goal: "memory",
                      timeout: "40",
                      total: "200",
                      valid: "300",
                    }
                  : initialBudget,
              );
            }}
          >
            <option value="recommend">
              {transformer ? "계획 방식 선택" : "자유 실행 · 직접 추천 선택"}
            </option>
            {profile?.spec.level !== "L1" && (
              <option value="auto">자동 선택 · 한도 지정</option>
            )}
            <option value="reproduce">원안 재현 · 여유 대기</option>
          </select>
        </label>
      )}
      {planning && (
        <>
          {profile?.spec.allocator_test && (
            <p role="alert">
              격리된 할당기 제한 시험입니다. 시험 2건 뒤 본 실행에서 128 MiB를
              넘는 입력 버퍼를 요청하면 의도적으로 실패합니다. 시작 전 전용 PC
              허가가 필요합니다.
            </p>
          )}
          {profile?.spec.cuda_trial && (
            <p>
              이 합성 예제는 RTX 5060 Ti 8GB 실측용입니다. 시작 여유 5,120 MiB
              이상, VRAM 3,072 MiB·RAM 6,144 MiB·{transformer ? 40 : 120}초
              이내에서 단계별 확인을 기다립니다. 이 대기 시간도 실행 비용에
              포함됩니다.
            </p>
          )}
          {!available && (
            <p role="alert">등록된 프로필과 서버의 계획 설정을 확인하세요.</p>
          )}
          {!independentRow && (
            <p role="alert">
              실행 의존성은 없음으로, 비교 기준은 없음 또는 종료한 실행으로
              지정하세요.
            </p>
          )}
          <div className="fields">
            <label>
              시작 권한 유효 시간 (초)
              <input
                inputMode="numeric"
                value={limits.valid}
                onChange={(e) =>
                  editLimits({ ...limits, valid: e.target.value })
                }
              />
            </label>
            {mode === "auto" && (
              <>
                <label>
                  선택 목표
                  <select
                    value={limits.goal}
                    disabled={transformer && !packedTokens}
                    onChange={(e) =>
                      editLimits({
                        ...limits,
                        goal:
                          e.target.value === "memory" ? "memory" : "throughput",
                      })
                    }
                  >
                    <option value="throughput">처리량 우선</option>
                    <option value="memory">여유 우선</option>
                  </select>
                </label>
                <label>
                  시험 횟수 상한
                  <input
                    inputMode="numeric"
                    value={limits.probes}
                    onChange={(e) =>
                      editLimits({
                        ...limits,
                        probes: e.target.value,
                        unmeasured: false,
                        restart: false,
                        checkpoint: false,
                        online: "off",
                      })
                    }
                  />
                </label>
                <label>
                  시험 한 건 (초)
                  <input
                    inputMode="numeric"
                    value={limits.timeout}
                    onChange={(e) =>
                      editLimits({ ...limits, timeout: e.target.value })
                    }
                  />
                </label>
                <label>
                  시험 전체 (초)
                  <input
                    inputMode="numeric"
                    value={limits.total}
                    onChange={(e) =>
                      editLimits({ ...limits, total: e.target.value })
                    }
                  />
                </label>
              </>
            )}
          </div>
          {mode === "auto" ? (
            <>
              <div className="gpu-options">
                <label>
                  <input
                    type="checkbox"
                    disabled={!(Number(limits.probes) > 0)}
                    checked={limits.unmeasured}
                    onChange={(e) =>
                      editLimits({ ...limits, unmeasured: e.target.checked })
                    }
                  />
                  미측정 후보 시험 허용
                </label>
                {profile?.spec.level === "L3" &&
                  profile.spec.restart === "checkpoint" && (
                    <label>
                      <input
                        type="checkbox"
                        checked={limits.checkpoint}
                        disabled={limits.online !== "off"}
                        onChange={(e) =>
                          editLimits({
                            ...limits,
                            checkpoint: e.target.checked,
                          })
                        }
                      />
                      4회 갱신 후 저장하고 한 번 재개
                    </label>
                  )}
                {profile?.spec.restart === "from_start" && (
                  <label>
                    <input
                      type="checkbox"
                      checked={limits.restart}
                      disabled={allowed.length < 2}
                      onChange={(e) =>
                        editLimits({ ...limits, restart: e.target.checked })
                      }
                    />
                    CUDA 메모리 부족 시 처음부터 1회 재시도
                  </label>
                )}
              </div>
              {profile?.spec.level === "L3" &&
                profile.spec.restart === "checkpoint" &&
                (limits.checkpoint || limits.online === "save_and_exit") && (
                  <p>
                    합성 예제에서만 선택할 수 있습니다. 저장 후 종료한 실행을
                    보존하고 새 ID로 같은 조합을 5회차부터 이어갑니다. 추가
                    시작은 한 건이며 복원할 수 없으면 중단합니다.
                  </p>
                )}
              {profile?.spec.level === "L3" &&
                profile.spec.cuda_trial === "bounded-v1" &&
                limits.online === "off" && (
                  <p>
                    실제 CUDA 도중 조절은 기본으로 꺼져 있습니다. 미측정 후보
                    시험을 허용하고 시험 상한을 선택한 조합 수 이상, 여유를
                    1,025~8,192 MiB로 정한 뒤 미리 보세요.
                  </p>
                )}
              {profile?.spec.level === "L3" &&
                profile.spec.restart === "checkpoint" &&
                (canAdjust || limits.online !== "off") && (
                  <>
                    <label>
                      {measured ||
                      (limits.online !== "off" && limits.cudaControl)
                        ? "실제 CUDA 실행 중 조절"
                        : "모의 실행 중 조절"}
                      <select
                        value={limits.online}
                        disabled={limits.checkpoint}
                        onChange={(e) =>
                          editLimits({
                            ...limits,
                            online: e.target.value as typeof limits.online,
                            cudaControl:
                              (measured || limits.cudaControl) &&
                              e.target.value !== "off"
                                ? "margin"
                                : undefined,
                          })
                        }
                      >
                        <option value="off">끄기 · 실행 사이에서만 선택</option>
                        <option
                          value="shrink_next"
                          disabled={
                            !canAdjust ||
                            allowed.length < 2 ||
                            !(Number(limits.probes) > 0) ||
                            !(margin > 0)
                          }
                        >
                          여유 부족 시 배치 축소
                        </option>
                        <option
                          value="save_and_exit"
                          disabled={!canAdjust || !(margin > 0)}
                        >
                          여유 부족 시 저장 후 한 번 재개
                        </option>
                      </select>
                    </label>
                    {limits.online !== "off" && limits.cudaControl && (
                      <label>
                        <input
                          type="checkbox"
                          checked={limits.cudaControl === "trial_reserve"}
                          onChange={(e) =>
                            editLimits({
                              ...limits,
                              cudaControl: e.target.checked
                                ? "trial_reserve"
                                : "margin",
                            })
                          }
                        />
                        시험용 여유 기준 8,192 MiB 적용
                      </label>
                    )}
                    {limits.online !== "off" && (
                      <p>
                        {limits.cudaControl === "trial_reserve"
                          ? "실제 CUDA에서 8,192 MiB를 조절 기준으로만 사용합니다. 메모리가 충분해도 작동합니다. "
                          : limits.cudaControl
                            ? "실제 CUDA의 프로세스 소속과 단계가 확인된 표본만 사용합니다. "
                            : "모의 장치 전용입니다. "}
                        여유 메모리가 기준 미만인 표본이 세 번 이어지면
                        {limits.online === "save_and_exit"
                          ? " 4회 갱신 직후에만 저장하고 종료합니다. 늦은 요청은 무시합니다."
                          : " 1~9회 갱신 직후 다음 묶음부터 한 번만 축소합니다. 같은 계획에서 통과한 더 작은 조합이 없으면 유지합니다."}
                        {!preview &&
                          " 변경한 조건으로 계획을 다시 미리 보세요."}
                      </p>
                    )}
                  </>
                )}
              {profile?.spec.restart === "from_start" && (
                <p>
                  두 조합 이상 허용해야 재시도를 선택할 수 있습니다. 확인된 CUDA
                  메모리 부족으로 실패한 경우에만 더 작은 조합을 검토합니다.
                  시험은 남은 시험 횟수에서, 본 학습은 추가 1건에서 차감합니다.
                  저장 지점은 사용하지 않습니다.
                </p>
              )}
              <p>
                {transformer && limits.goal === "throughput"
                  ? "처리량 우선은 두 조합을 모두 허용하고 시험 상한을 2건으로 지정하세요. 한 건당 40초 이내에서 미측정 후보 시험을 허용하세요."
                  : transformer
                    ? "허용 조합 수 이내로 시험을 1~2건 지정하고 한 건당 40초 이내에서 미측정 후보 시험을 허용하세요."
                    : "시험은 최대 32건입니다. 검증한 이력이 없으면 시험 통과가 필요합니다."}{" "}
                실패하거나 시작하지 못한 시도도 발급할 때 차감됩니다.
              </p>
            </>
          ) : (
            <p>
              원래 조합을 고정합니다. 검증한 이력이 없다면 최소 여유 VRAM을
              설정하세요.
            </p>
          )}
          {transformer && String(row.seed) !== "179" && (
            <p role="alert">시드를 179로 지정하세요.</p>
          )}
          {!policy && (
            <p role="alert">
              유효 시간은 1~604800초입니다.{" "}
              {transformer
                ? "시험 시간은 한 건당 최대 40초입니다."
                : "시험은 0~32건, 시험 시간은 1~86400초입니다."}{" "}
              전체 시간은 한 건 이상이어야 합니다.
            </p>
          )}
        </>
      )}
      {profile && mode !== "reproduce" && (
        <>
          <p>허용 조합 · 마이크로배치 × 누적 횟수</p>
          <div className="gpu-options">
            {pairs.map((x) => {
              const k = x.join("×");
              return (
                <label key={k}>
                  <input
                    type="checkbox"
                    checked={allowed.includes(k)}
                    onChange={(e) => {
                      editLimits({
                        ...limits,
                        restart: false,
                        checkpoint: false,
                        online: "off",
                      });
                      permit(
                        e.target.checked
                          ? [...allowed, k]
                          : allowed.filter((s) => s !== k),
                      );
                    }}
                  />
                  {k}
                </label>
              );
            })}
          </div>
          <details>
            <summary>독립변수 지정 · {locked.length}개</summary>
            <p>
              연구에서 의도적으로 바꾼 변수를 표시하세요. 이 변수는 자동으로
              조정하지 않습니다.
            </p>
            <div className="gpu-options">
              {Object.keys(row.parameters).map((k) => (
                <label key={k}>
                  <input
                    type="checkbox"
                    aria-label={"독립변수 " + k}
                    checked={locked.includes(k)}
                    onChange={(e) =>
                      independent(
                        e.target.checked
                          ? [...locked, k]
                          : locked.filter((s) => s !== k),
                      )
                    }
                  />
                  {k}
                </label>
              ))}
            </div>
          </details>
        </>
      )}
      {optional && (
        <div className="gpu-options">
          <label>
            <input
              type="checkbox"
              checked={advice}
              onChange={(e) => optIn(e.target.checked)}
            />
            모의 조언 검토
          </label>
        </div>
      )}
      {advice && (
        <small>
          계산으로 전달할 요약을 미리 봅니다. 요청은 별도로 동의해야 합니다.
        </small>
      )}
      <button
        type="button"
        disabled={
          pending ||
          w.busy ||
          !policy ||
          (planning ? !allowedPlan : transformer)
        }
        onClick={() => void calculate()}
      >
        {pending ? "확인 중…" : planning ? "계획 미리보기" : "추천 계산"}
      </button>
      {error && <p role="alert">{error}</p>}
      {/* Each calculation owns its conversation, including lookup errors. A
          newer snapshot may hide candidates while the same ticket is polled. */}
      {advice && result?.stamp === stamp && (
        <GpuConsultation
          key={result.serial}
          w={w}
          view={preview}
          profile={profile?.profile_id}
          selected={attachment}
          select={attach}
        />
      )}
      {preview && (
        <div aria-label="GPU 후보와 예산" role="region" className="stack">
          <Budget data={preview} />
          {preview.candidates.map((c) => (
            <div key={c.candidate_id} className="gpu-candidate">
              <div className="spread">
                <b>
                  {c.pair.join(" × ")}
                  {c.candidate_id === preview.recommended_id ? " · 추천" : ""}
                </b>
                <small>{message(c.reason)}</small>
              </div>
              <Differences values={c.differences} />
              <p>
                상태 {memory(c.memory.state_b)} · 예측 상단{" "}
                {memory(c.prediction.upper_b)}
              </p>
              <small>
                활성값 {memory(c.memory.activation_b)} · logits{" "}
                {memory(c.memory.logits_b)} · 관측 하한{" "}
                {memory(c.prediction.observed_lower_b)} · 예측 이력{" "}
                {c.prediction.ids.length}건
              </small>
              <HistoryEvidence candidate={c} />
              {(c.prediction.calibration ||
                c.prediction.ids.length > 0 ||
                c.prediction.observation_ids.length > 0) && (
                <details>
                  <summary>과거 실행과 예측 근거</summary>
                  <pre>{JSON.stringify(c.prediction, null, 2)}</pre>
                </details>
              )}
              {!planning && policy && (
                <button
                  type="button"
                  disabled={!c.eligible || !profile || w.busy}
                  onClick={() => {
                    if (profile && !document.hidden && navigator.onLine)
                      apply(
                        c.condition,
                        selectCandidate(
                          row,
                          {
                            view: preview,
                            profile_id: profile.profile_id,
                            ...linked,
                          },
                          c,
                        ),
                      );
                  }}
                >
                  {c.pair.join(" × ")} 선택
                </button>
              )}
            </div>
          ))}
          {planning && preview.draft_blocked && (
            <p role="alert">{explain(preview.draft_blocked)}</p>
          )}
          {planning &&
            preview.draft_blocked === null &&
            policy &&
            preview.candidates.length > 0 && (
              <div className="gpu-candidate">
                <b>
                  시험 최대 {policy.max_probes ?? 0}건 · 본 실행 1건 · 추가 시작{" "}
                  {policy.max_extra_runs ?? 0}건
                </b>
                <p>
                  초안은 실행되지 않습니다. 다음 화면에서 범위와 기한을 확인하고
                  수락하세요.
                </p>
                <button
                  type="button"
                  className="primary"
                  disabled={w.busy || !allowedPlan}
                  onClick={() => void saveDraft()}
                >
                  GPU 계획 초안 만들기
                </button>
              </div>
            )}
        </div>
      )}
    </details>
  );
}
function Budget({ data: d }: { data: Preview }) {
  const b = d.budget;
  return (
    <>
      <p>
        {d.level} ·{" "}
        {b.source === "simulated"
          ? "모의"
          : b.source === "measured"
            ? "실측"
            : "장치 미확인"}{" "}
        · {time(d.observed_at)}
      </p>
      <div className="gpu-values">
        <div>
          <small>예측에 쓸 VRAM</small>
          <strong>{memory(b.capacity_b)}</strong>
        </div>
        <div>
          <small>장치 여유</small>
          <strong>{memory(b.free_b)}</strong>
        </div>
        <div>
          <small>RAM 참고값</small>
          <strong>{memory(d.host.ram_b)}</strong>
        </div>
      </div>
      <small>
        장치 여유에서 {memory(b.headroom_b)}를 빼고 실행 상한(
        {b.limit_b === null ? "없음" : memory(b.limit_b)})까지 사용합니다. 시작
        하한 {memory(b.minimum_b)}은 별도로 확인합니다. 메모리 사용량은 보장되지
        않습니다.
      </small>
      <small>
        저장 여유 {memory(d.host.disk_b)}
        {!d.host.ancestors_checked && " · 상위 RAM 한도 미확인"}
      </small>
      {d.warnings.map((k) => (
        <small key={k}>{message(k)}</small>
      ))}
      <details>
        <summary>잠금과 코드 위치</summary>
        <p>{d.locked.join(", ")}</p>
        {d.static.locations.map((l, i) => (
          <div key={i}>
            {l.line}행 · {l.kind}
          </div>
        ))}
        <pre>{JSON.stringify(d.argv)}</pre>
        <code>{d.preview_hash}</code>
      </details>
    </>
  );
}
