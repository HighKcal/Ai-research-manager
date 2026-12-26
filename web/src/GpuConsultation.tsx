import { useEffect, useRef, useState } from "react";
import { currentRead, validKey } from "./network";
import { short, time } from "./ui";
import { memory } from "./GpuObservation";
import {
  adviceLink,
  adviceStatus,
  type AdviceRef,
  type Consultation,
  type Preview,
} from "./gpu";
import type { Read, Workspace } from "./types";

const names: Record<string, string> = {
  unmeasured: "실측 근거 부족",
  static_only: "코드 위치는 정적 분석 후보",
  missing_samples: "관측 공백",
  batch_statistics: "배치별 통계 변화 가능",
  memory_pressure: "메모리 부족 위험",
  inspect_entry: "진입점 확인",
  check_peak: "최대 사용량 확인",
  check_valid_tokens: "유효 토큰 분모 확인",
  compare_fixed_work: "같은 작업량으로 비교",
  check_capacity: "필요한 메모리와 여유 비교",
  measure_first: "측정부터 진행",
  lower_peak: "최대 사용량 감소 가능성",
  measured: "실측",
  simulated: "모의",
  unknown_failure: "실패 원인 미확인",
  cuda_oom_confirmed: "CUDA 메모리 부족 확인",
  host_oom: "호스트 메모리 부족",
  policy_stop: "한도에 따른 중단",
  suspected_oom: "메모리 부족 의심",
  entry: "진입점",
  argument: "인자",
  model: "모델 생성",
  loop: "반복",
  loader: "데이터 로더",
  load: "불러오기",
  save: "저장",
  loss: "손실",
  update: "갱신",
  backward: "역전파",
  batch_norm: "배치 정규화",
  complete: "관측 기준 충족",
  partial: "일부 관측",
  missing: "미측정",
  invalid: "관측 검증 실패",
};
const name = (key?: string | null) => (key && names[key]) || "미확인";

export function AdviceRecord({
  link,
  unavailable,
}: {
  link?: AdviceRef;
  unavailable?: boolean;
}) {
  if (unavailable)
    return <p role="alert">조언 기록이 일치하지 않아 근거에서 제외했습니다.</p>;
  if (!link) return null;
  return (
    <details className="gpu-reference">
      <summary>모의 조언 근거 · {short(link.result_hash)}</summary>
      <p>검증한 제안을 참고했습니다. 실행 조건은 별도로 결정합니다.</p>
      {link.source_run_id && (
        <p>
          관측 실행 <code>{link.source_run_id}</code>
        </p>
      )}
      <p>
        대화 <code>{link.conversation_id}</code> · 작업{" "}
        <code>{link.task_id}</code>
      </p>
      <p>제안 후보 {link.candidate_ids.join(", ") || "없음"}</p>
      <p>위치 근거 {link.evidence_ids.join(", ") || "없음"}</p>
      <p>
        입력 <code>{link.input_hash}</code>
      </p>
      <p>
        답변 <code>{link.result_hash}</code>
      </p>
    </details>
  );
}

function Report({ info }: { info: Consultation }) {
  const answer = info.result;
  if (
    info.state !== "verified" ||
    !answer ||
    answer.input_hash !== info.input_hash ||
    answer.revision_id !== info.summary.revision_id
  )
    return null;
  const { candidates, locations } = info.summary;
  return (
    <>
      <p>
        <b>제안</b> ·{" "}
        {answer.candidate_ids
          .map((id) =>
            candidates
              .find((c) => c.candidate_id === id && c.eligible)
              ?.pair.join(" × "),
          )
          .filter(Boolean)
          .join(", ") || "후보 없음"}{" "}
        · {name(answer.expected_effect)}
      </p>
      <p>한계 · {answer.risks.map(name).join(", ")}</p>
      <p>확인 방법 · {answer.verification.map(name).join(", ")}</p>
      {answer.findings.length ? (
        <details>
          <summary>entry.py 위치 후보 {answer.findings.length}건</summary>
          <p>
            등록한 진입점을 가명으로 표시합니다. 실행 여부는 별도로 확인하세요.
          </p>
          <ul>
            {answer.findings.map((f) => {
              const site = locations.find(
                (s) => s.evidence_id === f.evidence_id,
              );
              return (
                <li key={f.evidence_id}>
                  {name(site?.kind)} · {f.lines[0]}행 · 신뢰{" "}
                  {f.confidence === "medium" ? "중간" : "낮음"} ·{" "}
                  <code>{short(f.evidence_id)}</code>
                </li>
              );
            })}
          </ul>
        </details>
      ) : (
        <p>entry.py에서 확인한 위치 없음</p>
      )}
      <small>
        코드와 실행 한도는 그대로 유지됩니다. 최종 선택에는 로컬 평가를
        사용합니다.
      </small>
    </>
  );
}

type Ticket = { id: string; input: string; seq: number };

export function GpuConsultation({
  w,
  view,
  profile,
  selected,
  select,
}: {
  w: Workspace;
  view?: Preview;
  profile?: string;
  selected?: string;
  select: (hash?: string) => void;
}) {
  const p = w.snap.project!;
  const [ticket, setTicket] = useState<Ticket | undefined>(() => {
    const a = view?.advisory;
    if (
      !view ||
      !a ||
      !("conversation_id" in a) ||
      a.project_id !== p.project_id ||
      !validKey(a.conversation_id)
    )
      return undefined;
    return { id: a.conversation_id, input: a.input_hash, seq: view.as_of_seq };
  });
  const [record, setRecord] = useState<Consultation & Read>();
  const [error, setError] = useState("");
  const [refresh, recheck] = useState(0);
  const posting = useRef(false);
  const [needsPreview, requirePreview] = useState(false);
  const { snap, readExtra } = w;
  const preview = view?.advisory;
  const input =
    preview && "input_hash" in preview ? preview.input_hash : undefined;
  const active =
    ticket && (!preview || input === ticket.input) ? ticket : undefined;
  const floor = Math.max(active?.seq ?? 0, snap.as_of_seq);
  const current =
    record &&
    record.conversation_id === active?.id &&
    currentRead(record, snap, floor)
      ? record
      : undefined;
  const fresh = view && currentRead(view, snap, floor) ? preview : undefined;
  const info =
    current && current.as_of_seq > (view?.as_of_seq ?? -1)
      ? current
      : (fresh ?? current);

  useEffect(() => {
    if (!active || document.hidden || !navigator.onLine) return;
    const request = new AbortController();
    const query = new URLSearchParams({
      mode: "gpu_simulation",
      project_id: p.project_id,
    });
    void readExtra<Consultation & Read>(
      "/conversations/" + active.id + "?" + query,
      request.signal,
    )
      .then((data) => {
        if (request.signal.aborted || document.hidden || !navigator.onLine)
          return;
        if (
          data.conversation_id !== active.id ||
          data.input_hash !== active.input ||
          data.project_id !== p.project_id ||
          !currentRead(data, snap, floor)
        )
          throw new Error("stale");
        setRecord(data);
        setError("");
      })
      .catch(() => {
        if (!request.signal.aborted) {
          setRecord(undefined);
          setError(
            "최신 상태를 확인하지 못했습니다. 다시 보내지 않고 기록만 조회합니다.",
          );
        }
      });
    return () => request.abort();
  }, [active, readExtra, p.project_id, floor, snap, refresh]);

  async function write(
    path: string,
    version: number,
    data: Record<string, unknown>,
    inputHash: string,
  ) {
    if (
      posting.current ||
      needsPreview ||
      w.busy ||
      document.hidden ||
      !navigator.onLine
    )
      return;
    posting.current = true;
    setError("");
    const operation = await w.write(path, version, {
      mode: "gpu_simulation",
      ...data,
    });
    posting.current = false;
    if (!operation || document.hidden || !navigator.onLine) {
      requirePreview(true);
      return;
    }
    if (
      operation.kind !== "gpu_advice" ||
      !validKey(operation.conversation_id) ||
      operation.input_hash !== inputHash ||
      operation.project_id !== p.project_id ||
      !Number.isSafeInteger(Number(operation.seq))
    ) {
      requirePreview(true);
      setError("접수 상태를 확인할 수 없습니다. 최신 요약을 다시 확인하세요.");
      return;
    }
    setRecord(undefined);
    setTicket({
      id: operation.conversation_id,
      input: inputHash,
      seq: Number(operation.seq),
    });
  }

  if (!info && !active && !error) return null;
  const server = Math.max(
    w.me.server_time,
    snap.server_time,
    current?.server_time ?? 0,
    view?.server_time ?? 0,
  );
  const live = info && "conversation_id" in info ? info : undefined;
  const expired = !!live && server >= live.expires_at;
  const waiting =
    !!live &&
    live.state === "requested" &&
    live.requested_at != null &&
    server - live.requested_at >= 60000;
  const attach = live && adviceLink(view, live.result_hash).advice_hash;
  return (
    <section aria-label="모의 조언" className="gpu-consult">
      <div className="spread">
        <strong>로컬 모의 조언</strong>
        <small>외부 전송 없음</small>
      </div>
      {error && <p role="alert">{error}</p>}
      {!info ? (
        <p role="status">요청 기록 확인 중</p>
      ) : !("summary" in info) ? (
        <p>조언을 사용할 수 없습니다. 로컬 추천과 실행은 계속할 수 있습니다.</p>
      ) : (
        <>
          <p role="status">
            {adviceStatus(
              expired && live?.state === "ready" ? "expired" : info.state,
            )}
          </p>
          {info.summary.observation && (
            <div className="gpu-prior">
              <b>
                관측 실행 {short(info.source_run_id)} ·{" "}
                {info.summary.observation.source === "unknown"
                  ? "출처 미확인"
                  : name(info.summary.observation.source)}
              </b>
              <p>
                최대 {memory(info.summary.observation.peak_b)} · 최소 여유{" "}
                {memory(info.summary.observation.free_min_b)}
              </p>
              <p>
                {name(info.summary.observation.quality)} · 표본{" "}
                {info.summary.observation.samples}건
              </p>
              <p>
                누락 {info.summary.observation.missing}건 · 최대 공백{" "}
                {info.summary.observation.gap_ns == null
                  ? "미측정"
                  : (info.summary.observation.gap_ns / 1e9).toFixed(2) + "초"}
              </p>
              {info.summary.observation.failure && (
                <p>{name(info.summary.observation.failure)}</p>
              )}
            </div>
          )}
          {(info.state === "available" || info.state === "ready") && (
            <>
              <p>
                대상 {info.limits.account} · {info.limits.model}
              </p>
              <p>
                작업 {info.limits.max_tasks}건 · 요청 {info.limits.max_requests}
                회 · 준비 후 {info.limits.valid_for_s}초 이내
              </p>
              <p>
                프로젝트 {short(p.project_id)} · 코드{" "}
                {short(info.summary.revision_id)} · 요약{" "}
                {info.bytes.toLocaleString("ko-KR")} B / 16 KiB
              </p>
            </>
          )}
          <details>
            <summary>전달할 요약 확인</summary>
            <p>
              수치와 위치 후보만 처리합니다. 원본 코드, 경로, 인자 값과 로그
              본문은 제외합니다.
            </p>
            {info.source_run_id && <p>관측 실행 · {info.source_run_id}</p>}
            {info.summary.truncated && (
              <p>한도에 맞춰 위치 일부를 생략했습니다.</p>
            )}
            <pre>{JSON.stringify(info.summary, null, 2)}</pre>
            <small>입력 해시 · {info.input_hash}</small>
          </details>
          {needsPreview &&
            (info.state === "available" || info.state === "ready") && (
              <p role="alert">다시 요청하려면 먼저 최신 요약을 계산하세요.</p>
            )}
          {!needsPreview && info.state === "available" && view && (
            <button
              type="button"
              disabled={w.busy || !!error}
              onClick={() =>
                void write(
                  "/projects/" + p.project_id + "/conversations",
                  p.version,
                  {
                    scope_hash: p.scope_hash,
                    condition: view.requested,
                    profile_id: profile,
                    policy: view.policy,
                    preview_hash: view.preview_hash,
                    source_run_id: info.source_run_id,
                    input_hash: info.input_hash,
                    limits: info.limits,
                  },
                  info.input_hash,
                )
              }
            >
              조언 대화 준비
            </button>
          )}
          {!needsPreview && live?.state === "ready" && !expired && (
            <>
              <p>
                요청 기한 {time(live.expires_at)} · 남은 요청{" "}
                {live.requests_left}회
              </p>
              {live.consent_hash && live.requests_left === 1 && (
                <button
                  type="button"
                  disabled={w.busy || !!error}
                  onClick={() =>
                    void write(
                      "/conversations/" + live.conversation_id + "/tasks",
                      live.version,
                      {
                        project_id: p.project_id,
                        epoch: live.epoch,
                        input_hash: live.input_hash,
                        consent_hash: live.consent_hash,
                      },
                      live.input_hash,
                    )
                  }
                >
                  동의하고 모의 조언 1회 요청
                </button>
              )}
            </>
          )}
          {live?.state === "verified" && (
            <>
              <Report info={live} />
              {attach ? (
                <div className="gpu-options">
                  <label>
                    <input
                      type="checkbox"
                      checked={selected === attach}
                      onChange={(e) =>
                        select(e.target.checked ? attach : undefined)
                      }
                    />
                    검증된 조언을 선택 근거로 기록
                  </label>
                </div>
              ) : (
                <p>
                  근거를 연결하려면 위에서 추천 또는 계획을 다시 계산하세요.
                </p>
              )}
            </>
          )}
          {live?.state === "requested" && (
            <p>
              {waiting ? "1분 넘게 응답을 기다리고 있습니다. " : ""}로컬 추천과
              실행을 계속할 수 있습니다. 요청은 자동으로 반복하지 않습니다.
            </p>
          )}
        </>
      )}
      {active && (!info || error || live?.state === "requested") && (
        <button
          type="button"
          disabled={w.busy}
          onClick={() => recheck((n) => n + 1)}
        >
          조언 상태 조회
        </button>
      )}
    </section>
  );
}
