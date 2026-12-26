import { useState } from "react";
import { currentRead, explain } from "./network";
import { short, time, label } from "./ui";
import type { Read, Workspace } from "./types";
import {
  maxProbed,
  type Attempt,
  type AttemptTag,
  type GPUPlan,
  type PlanPage,
} from "./gpu";
import {
  memory,
  FailureInfo,
  PressureInfo,
  ControlInfo,
} from "./GpuObservation";
import { reasonText, source } from "./comparison";
import { AdviceRecord } from "./GpuConsultation";
import { GPUComparison } from "./GpuComparison";

const states: Record<string, string> = {
  draft: "수락 대기",
  pending: "배정 준비",
  waiting: "자원 대기",
  active: "시도 발급됨",
  completed: "완료",
  stopped: "추가 실행 중지",
  review: "검토 필요",
  passed: "시험 통과",
  failed: "실패",
  unverified: "검증 미완료",
  verified: "내부 검증 완료",
  probe_next: "순차 시험",
  probe_smaller: "더 작은 조합 시험",
  checkpoint_exit: "협력 저장 후 종료",
  gpu_resume: "저장 지점에서 재개",
  gpu_smaller_retry: "더 작은 조합으로 처음부터",
  fixed: "원안 고정",
  throughput: "처리량 우선",
  headroom: "예측 여유 우선",
};
export const purposeName = (tag: AttemptTag) =>
  ({ probe: "사전 시험", train: "본 실행", retry: "재시도", resume: "재개" })[
    tag.purpose
  ];
const state = (value: string | null) =>
  value ? (states[value] ?? label(value)) : "확인 중";
const duration = (value: number | null) =>
  value == null
    ? "미측정"
    : (value / 1000).toLocaleString("ko-KR", { maximumFractionDigits: 3 }) +
      "초";
const reason = (code: string) =>
  explain(code) === code ? reasonText(code) + " · " + code : explain(code);

function AttemptRow({ w, a }: { w: Workspace; a: Attempt }) {
  const s = a.selection,
    m = a.measurement;
  return (
    <section className="gpu-candidate">
      <div className="spread">
        <b>
          {a.ordinal}. {purposeName(a)} · {m.segments && "시작 "}
          {s.pair.join(" × ")}
        </b>
        <small>
          {label(a.state)} · {state(a.verdict)}
        </small>
      </div>
      {a.reason && <p>{reason(a.reason)}</p>}
      {a.retry_of && !a.resume_from_run_id && (
        <p>
          이전 실패 실행 <code>{a.retry_of}</code>
        </p>
      )}
      {a.resume_from_run_id && (
        <details>
          <summary>복원 원본 · {a.resume_from_run_id.slice(0, 8)}</summary>
          <p>
            원본 실행 <code>{a.resume_from_run_id}</code>
          </p>
          <p>
            완료 목록 SHA-256 <code>{a.manifest_hash}</code>
          </p>
        </details>
      )}
      {m.checkpoint && (
        <p>
          갱신 {m.first_update}~{m.updates}회 · 저장{" "}
          {m.checkpoint.bytes.toLocaleString("ko-KR")} B
        </p>
      )}
      {a.purpose === "resume" && a.verdict === "completed" && !m.combined && (
        <p>두 실행의 연결 근거를 확인할 수 없어 합산 처리량을 제외했습니다.</p>
      )}
      {m.combined && (
        <p>
          {source(m.combined.source)} · 두 실행 합산 · 연속 {m.combined.updates}
          회 갱신 · 총 {m.combined.tokens.toLocaleString("ko-KR")}토큰 · 1회차만
          제외 {m.combined.timed_units.toLocaleString("ko-KR")}토큰 /{" "}
          {duration(m.combined.timed_ms)} · {m.combined.throughput.toFixed(1)}
          &nbsp;tokens/s. 재개 직후 첫 갱신 시간도 포함합니다.
          {m.combined.resume_first_ms != null && (
            <>
              {" "}
              재개 첫 갱신{" "}
              {m.combined.resume_first_ms.toLocaleString("ko-KR", {
                maximumFractionDigits: 2,
              })}
              ms
            </>
          )}
        </p>
      )}
      {m.quality === "invalid" && (
        <p>관측 기록을 확인할 수 없어 측정값을 제외했습니다.</p>
      )}
      {s.fixed_reason === "no_smaller_probe" && (
        <p>통과한 더 작은 조합이 없어 처음 조합을 유지합니다.</p>
      )}
      {m.cuda_quality && (
        <p>
          {m.cuda_quality === "complete"
            ? "CUDA 작업 구간 확인"
            : "CUDA 단계 근거 부족"}{" "}
          · 전체 실행 {m.quality === "complete" ? "관측 완료" : "일부 결측"}
        </p>
      )}
      <ControlInfo data={m} />
      {s.control_probe && (
        <details>
          <summary>축소 후보의 사전 시험</summary>
          <code>{s.control_probe}</code>
        </details>
      )}
      <FailureInfo failure={m.failure} />
      <PressureInfo pressure={m.pressure} online={!!m.control} />
      <p>
        {state(s.reason)} ·{" "}
        {s.timeout_s ? s.timeout_s + "초 한도" : "시간 한도 없음"}
      </p>
      <small>
        {m.source ? source(m.source) : "미측정"} · 실행 본문{" "}
        {duration(m.duration_ms)}
        {m.tokens != null && <> · {m.tokens.toLocaleString("ko-KR")}토큰</>} ·
        피크 {memory(m.peak_b)}
        <br />
        {m.throughput != null && m.timed_ms != null && m.timed_units != null ? (
          <>
            {a.purpose === "resume" ? "재개 구간 첫 갱신 포함" : "첫 갱신 제외"}{" "}
            · {m.timed_units.toLocaleString("ko-KR")}토큰 /{" "}
            {m.timed_ms.toLocaleString("ko-KR", { maximumFractionDigits: 3 })}
            &nbsp;ms ·{" "}
            {m.throughput.toLocaleString("ko-KR", { maximumFractionDigits: 2 })}
            &nbsp;{m.unit}/s
          </>
        ) : (
          "처리량 미확정"
        )}
      </small>
      <details>
        <summary>배정 근거와 예측 오차</summary>
        <p>
          배정 가능 {memory(s.budget.capacity_b)} · 필요 {memory(s.required_b)}{" "}
          · 예측 상단 {memory(s.prediction.upper_b)} · 오차 {memory(m.error_b)}
        </p>
        {s.estimated_s && (
          <p>
            시험 처리량으로 예상한 갱신·검증·저장 시간{" "}
            {s.estimated_s.map((t) => duration(t * 1000)).join(" ~ ")}. 초기
            구동, 첫 갱신의 추가 비용, 단계 확인과 대기 시간은 제외합니다.
          </p>
        )}
        <pre>{JSON.stringify({ selection: s, measurement: m }, null, 2)}</pre>
      </details>
      <button
        type="button"
        onClick={() =>
          w.go({
            page: "experiments",
            project: w.route.project,
            history: w.route.history,
            id: a.run_id,
          })
        }
      >
        실행 상세 · {short(a.run_id)}
      </button>
    </section>
  );
}

function History({ w, plan: p }: { w: Workspace; plan: GPUPlan }) {
  const [data, show] = useState<GPUPlan & Read>();
  const [error, issue] = useState("");
  async function read() {
    try {
      const next = await w.readExtra<GPUPlan & Read>(
        "/gpu-plans/" + p.gpu_plan_id,
      );
      if (
        !currentRead(next, w.snap, w.snap.as_of_seq) ||
        next.version !== p.version ||
        next.consent_hash !== p.consent_hash ||
        next.project_id !== p.project_id
      ) {
        w.refresh();
        return;
      }
      show(next);
      issue("");
    } catch (e) {
      issue((e as Error).message);
    }
  }
  return (
    <>
      {data &&
      data.version === p.version &&
      data.generation === w.snap.generation ? (
        <ol>
          {data.history?.map((h) => (
            <li key={h.version}>
              {time(h.time)} · {state(h.state)} ·{" "}
              {h.actor_kind === "user" ? "사용자" : "시스템"}
              {h.reason && " · " + reason(h.reason)}
            </li>
          ))}
        </ol>
      ) : (
        <button type="button" onClick={() => void read()}>
          상태 이력 조회
        </button>
      )}
      {error && <p role="alert">{error}</p>}
    </>
  );
}
type PlanProps = { w: Workspace; reopen: (plan: GPUPlan) => void };
function Plan({ w, plan: p, reopen }: PlanProps & { plan: GPUPlan }) {
  const { policy, grant: g, cost: c } = p;
  const draft = p.state === "draft";
  const open = ["draft", "pending", "waiting", "active"].includes(p.state);
  const valid =
    !p.advice_unavailable &&
    w.snap.project?.state === "active" &&
    w.snap.project.gpu_control?.enabled &&
    w.snap.project.scope_hash === p.scope_hash &&
    Math.max(w.me.server_time, w.snap.server_time) < p.expires_at;
  const active = p.attempts.at(-1);
  const largest = maxProbed(p.attempts);
  const decide = (action: "accept" | "stop") =>
    w.write("/gpu-plans/" + p.gpu_plan_id + "/" + action, p.version, {
      consent_hash: p.consent_hash,
    });
  return (
    <details
      className="entry gpu-plan"
      aria-label={"GPU 계획 " + short(p.gpu_plan_id)}
    >
      <summary>
        <b>
          {state(p.state)} · {p.requested.name}
        </b>{" "}
        · {short(p.gpu_plan_id)}
        <span>
          {policy.mode === "reproduce" ? "원안 재현" : "자동 선택"} · 발급{" "}
          {p.issued} / {p.max_starts}건
          {active
            ? " · " + purposeName(active) + " " + label(active.state)
            : ""}
        </span>
      </summary>
      {p.reason && (
        <p role="status">
          {reason(p.reason)}{" "}
          {p.next_check_at &&
            (p.next_check_at > Math.max(w.snap.server_time, w.me.server_time)
              ? " · 다음 확인 " + time(p.next_check_at)
              : " · 작업자 재확인 대기")}
        </p>
      )}
      <p>
        시작 기한 {time(p.expires_at)} · {open ? "남은 한도" : "미사용 한도"}{" "}
        {p.remaining}건
      </p>
      <div className="gpu-values">
        <div>
          <small>시험 발급 / 한도</small>
          <strong>
            {c.probes_issued} / {policy.max_probes}건
          </strong>
        </div>
        <div>
          <small>본 실행</small>
          <strong>최대 1건</strong>
        </div>
        <div>
          <small>남은 추가 시작</small>
          <strong>{c.extra_left}건</strong>
        </div>
      </div>
      {Boolean(policy.max_probes) && (
        <p>
          시험 한 건 {policy.probe_timeout_s}초 · 대기 포함 전체{" "}
          {policy.probe_total_s}초 · 미측정 시험{" "}
          {policy.allow_unmeasured_probe ? "허용" : "금지"}
          {c.probe_time_left_ms != null &&
            " · 조회 시 잔여 " + duration(c.probe_time_left_ms)}
        </p>
      )}
      <p>
        {g.level} ·{" "}
        {policy.mode === "auto"
          ? policy.goal === "memory"
            ? "여유 우선"
            : "처리량 우선"
          : "원안 고정"}{" "}
        · 남길 여유 {policy.headroom_mib} MiB
      </p>
      <p>
        본 실행 제한 · 시간{" "}
        {g.limits.timeout_s == null
          ? "제한 없음"
          : String(g.limits.timeout_s) + "초"}{" "}
        · RAM{" "}
        {g.limits.memory_limit_mib == null
          ? "제한 없음"
          : String(g.limits.memory_limit_mib) + " MiB"}{" "}
        · VRAM{" "}
        {g.limits.vram_limit_mib == null
          ? "제한 없음"
          : String(g.limits.vram_limit_mib) + " MiB"}{" "}
        · 시작 하한 {String(g.limits.min_vram_mib)} MiB
      </p>
      {g.adapter === "t23-transformer-8-v1" && (
        <p>
          <strong>T23 가변 길이 Transformer</strong> · 시드 179, 유효 배치 32,
          FP32와 SGD를 유지합니다.{" "}
          {p.policy.mode === "auto" &&
            (p.policy.goal === "throughput"
              ? "후보마다 4회 갱신합니다. 안전 한도 안에서 처리량이 최고치의 95% 이상인 조합 중 여유가 큰 쪽을 우선합니다. "
              : "후보마다 4회 갱신하고 여유가 큰 조합을 우선합니다. ")}
          본 학습 8회 갱신 · 64,512토큰 · 검증 7,680토큰. 초기값과 입력 순서,
          갱신별 손실, 평가값이 기준과 맞아야 통과합니다.
        </p>
      )}
      {g.allocator_test && (
        <p>
          <strong>할당기 제한 시험</strong> · 후보 시험 한도 2,048 MiB, 본
          실행·복구 한도 128 MiB. 두 번째 입력에서 16×1의 256 MiB 요청이 거부될
          수 있습니다. 확인된 실패가 한 번일 때만 30초 이상 기다린 뒤 1×16으로
          처음부터 한 번 재시도합니다.
        </p>
      )}
      {g.cuda_trial && (
        <p>
          <strong>실제 CUDA 합성 시험</strong> · 각 시도 직전에 여유와 온도,
          외부 계산을 다시 확인합니다. 단계별 관측이 빠지면 다음 실행을
          보류합니다. 전체 기록이 부분 관측이면 장기 성공 이력에서 제외합니다.
        </p>
      )}
      <AdviceRecord link={g.advice} unavailable={p.advice_unavailable} />
      {g.online && (
        <p>
          <strong>
            {g.online.source === "measured" ? "실제 CUDA" : "모의"} 도중 조절
            최대 1회
          </strong>{" "}
          ·{" "}
          {g.online.cuda_control === "trial_reserve"
            ? "시험용 여유 기준 8,192 MiB를 사용합니다. 메모리가 충분해도 작동합니다. "
            : `조절 기준은 여유 메모리 ${memory(g.online.headroom_b)}입니다. `}
          여유가 기준 미만인 표본이 세 번 이어지면
          {g.online.action === "save_and_exit"
            ? " 4회 갱신 직후에만 저장하고 종료합니다. 요청 없이 계속되면 추가 실행은 없습니다."
            : " 1~9회 갱신 경계에서 같은 계획의 시험을 통과한 더 작은 조합으로 바꿉니다. 이용 가능한 조합이 없으면 유지합니다."}
        </p>
      )}
      {policy.reuse === "checkpoint" && g.checkpoint && (
        <p>
          <strong>저장 후 재개 최대 {policy.max_extra_runs}건</strong> ·{" "}
          {!g.online && (
            <>본 실행은 {g.checkpoint.pause_at}회 갱신 후 종료합니다. </>
          )}
          원본을 보존한 채 새 ID로 같은 조합을 {g.checkpoint.pause_at + 1}
          회차부터 재개합니다. 복원이 불가능하면 처음부터 시작하지 않습니다.
          복사 상한 {g.checkpoint.max_copy_b.toLocaleString("ko-KR")} B · 추가
          RAM {memory(g.checkpoint.additional_ram_b)} · 추가 VRAM{" "}
          {memory(g.checkpoint.additional_vram_b)}
        </p>
      )}
      {policy.reuse === "from_start" && (
        <p>
          <strong>처음부터 재시도 최대 {policy.max_extra_runs}건</strong> ·
          확인된 CUDA 메모리 부족에만 적용합니다. 정리 후 최소 30초 대기하고
          여유를 다시 측정합니다. 더 작은 허용 조합으로 시드와 유효 배치를
          유지합니다. 시험 실패는 시험 한도에서 처리합니다.
        </p>
      )}
      <p>허용 조합 {p.pairs.map((x) => x.join(" × ")).join(", ")}</p>
      <p>잠금 {g.locked.join(", ")}</p>
      {g.level === "L1" && <p>내부 학습 조건과 손실 분모는 미확인입니다.</p>}
      <details>
        <summary>원안 명령·변경 전후·승인 범위</summary>
        <p>
          {w.snap.project?.name} · 등록 버전 {g.project_version} · 시드{" "}
          {p.requested.seed}
        </p>
        <code>{g.gpu_uuid}</code>
        <pre>{JSON.stringify(g.argv, null, 2)}</pre>
        {g.candidates.map((candidate) => (
          <div key={candidate.candidate_id}>
            <b>{candidate.pair.join(" × ")}</b>
            {Object.entries(candidate.differences).map(([name, values]) => (
              <p key={name}>
                {name} {String(values[0])} → {String(values[1])}
              </p>
            ))}
          </div>
        ))}
        <pre>
          {JSON.stringify(
            {
              original: p.requested,
              limits: g.limits,
              policy,
              plan: p.gpu_plan_id,
              prior: p.prior_plan_id,
              project: p.project_id,
              scope: p.scope_hash,
              revision: p.revision_id,
              content: g.content_hash,
              environment: g.environment_hash,
              profile: p.profile_id,
              profile_hash: g.profile_hash,
              consent: p.consent_hash,
            },
            null,
            2,
          )}
        </pre>
      </details>
      {draft && (
        <>
          <p>
            이 기기에서 수락하면 작업자가 정해진 범위 안에서 실행합니다.
            시작하지 못한 시도도 차감됩니다.
          </p>
          {!valid && (
            <p role="alert">기한과 설정이 유효한지 다시 확인하세요.</p>
          )}
          <button
            type="button"
            className="primary"
            disabled={!valid || w.busy}
            onClick={() => void decide("accept")}
          >
            GPU 계획 수락
          </button>
        </>
      )}
      {open && (
        <>
          <p>
            추가 실행을 중지하면 새로 시작하지 않습니다. 이미 시작권을 쓴 실행은
            끝까지 추적합니다.
          </p>
          <button
            type="button"
            disabled={w.busy}
            onClick={() => void decide("stop")}
          >
            추가 실행 중지
          </button>
        </>
      )}
      {!!p.attempts.length && (
        <>
          <h4>시도별 기록과 비용</h4>
          {p.attempts.some((a) => a.measurement.source === "simulated") && (
            <small>
              모의 장치가 포함됐습니다. 모의 실행 시간과 실제 시계의 경과 시간은
              다를 수 있습니다.
            </small>
          )}
          <p>
            수락 후 대기 포함 경과 {duration(c.elapsed_ms)} · 시험{" "}
            {duration(c.observed_ms.probe)} · 성공한 본 실행{" "}
            {duration(c.observed_ms.successful_main)} · 실패·미확인{" "}
            {duration(c.observed_ms.failed_main)}
            {policy.reuse === "checkpoint" && (
              <> · 저장 후 종료 {duration(c.observed_ms.checkpoint ?? null)}</>
            )}
          </p>
          {c.effective && (
            <p>
              계획 전체 처리량{" "}
              {c.effective.tokens_per_second.toLocaleString("ko-KR", {
                maximumFractionDigits: 2,
              })}
              &nbsp;토큰/초 · 최종 학습{" "}
              {c.effective.tokens.toLocaleString("ko-KR")}
              토큰을 수락부터 종료까지의 시간으로 나눴습니다. 시험·실패·정리
              시간도 포함합니다.
            </p>
          )}
          <small>
            발급 후 준비·대기 {duration(c.prepare_ms)} · 정리{" "}
            {duration(c.cleanup_ms)} · 실행 시간 누락 {c.unmeasured_runs}건 ·
            준비/정리 미확정 {c.missing_phases.prepare_ms}/
            {c.missing_phases.cleanup_ms}건
          </small>
          {largest !== null && active && (
            <p>
              시험 통과 최대 배치 {largest}
              {active.purpose !== "probe" &&
                " · 선택 " + active.selection.pair.join(" × ")}
            </p>
          )}
          {p.attempts.map((a) => (
            <AttemptRow key={a.run_id} w={w} a={a} />
          ))}
        </>
      )}
      {c.closed &&
        w.snap.project?.state === "active" &&
        w.snap.project.scope_hash === p.scope_hash && (
          <button type="button" onClick={() => reopen(p)}>
            원안으로 새 조건 작성
          </button>
        )}
      <GPUComparison w={w} plan={p} />
      <History w={w} plan={p} />
    </details>
  );
}

export function GpuPlans({ w, reopen }: PlanProps) {
  const p = w.snap.project!,
    first = p.gpu_plans;
  const [more, set] = useState<PlanPage & Read>();
  const [error, issue] = useState("");
  const older =
    more?.as_of_seq === w.snap.as_of_seq &&
    more.generation === w.snap.generation
      ? more
      : undefined;
  if (!first?.plans.length) return null;
  const cursor = (older ?? first).next_cursor;
  async function load() {
    if (!cursor || document.hidden || !navigator.onLine) return;
    try {
      const next = await w.readExtra<PlanPage & Read>(
        "/projects/" +
          p.project_id +
          "/gpu-plans?cursor=" +
          encodeURIComponent(cursor),
      );
      if (
        !currentRead(next, w.snap, w.snap.as_of_seq) ||
        next.as_of_seq !== w.snap.as_of_seq ||
        next.plans.some((v) => v.project_id !== p.project_id)
      ) {
        w.refresh();
        return;
      }
      set({ ...next, plans: [...(older?.plans ?? []), ...next.plans] });
      issue("");
    } catch (e) {
      issue((e as Error).message);
    }
  }
  return (
    <section className="panel gpu-panel" aria-label="GPU 계획 목록">
      <h3>GPU 계획</h3>
      {[...first.plans, ...(older?.plans ?? [])].map((plan) => (
        <Plan key={plan.gpu_plan_id} plan={plan} w={w} reopen={reopen} />
      ))}
      {cursor && (
        <button type="button" onClick={() => void load()}>
          이전 GPU 계획 더 보기
        </button>
      )}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
