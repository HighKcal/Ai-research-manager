import { useEffect, useRef, useState } from "react";
import { currentRead, explain, validKey } from "./network";
import { short, time } from "./ui";
import { adviceStatus, type GPUPlan } from "./gpu";
import type { Read, Workspace } from "./types";

type Target = {
  gpu_plan_id: string;
  revision_id: string;
  account_tag: string;
  plan_type: string;
  model: string;
  permit_expires_at: number;
};

type Consultation = {
  conversation_id: string;
  project_id: string;
  version: number;
  epoch: string;
  state: string;
  input_hash: string;
  consent_hash?: string;
  requests_left: number;
  contacts: number;
  refusal?: { stage: "account" | "model"; status: number } | null;
  expires_at: number;
  source_run_id: string;
  wire: string;
  summary: Target;
  result_hash?: string;
  result?: {
    candidate: "A" | "B";
    reason: "higher_throughput" | "lower_peak" | "tie";
    evidence: string[];
  };
};

type Review = Read & {
  project_id: string;
  project_version: number;
  revision_id: string;
  gpu_plan_id: string;
  scope_hash: string;
  candidates: {
    id: string;
    micro: number;
    accum: number;
    peak_mib: number;
    tokens_per_s: number;
  }[];
  reason: string | null;
  summary?: Target;
  wire?: string;
  input_hash?: string;
  advice?: Consultation;
};

const message = {
  higher_throughput: "같은 학습량 기준으로 시험 처리량이 더 높았습니다.",
  lower_peak: "시험에서 관측한 최대 메모리가 더 낮았습니다.",
  tie: "반올림한 처리량과 최대 메모리가 같았습니다.",
};

function comparisonStatus(record: Consultation) {
  if (record.state === "requested")
    return "조언 확인 중 · 다시 보내지 않습니다";
  if (record.state === "verified" && record.result)
    return "수치 근거 검증 완료";
  if (record.state === "stale")
    return "요청 조건 변경으로 제외 · 다시 보내지 않습니다";
  const refusal = record.refusal;
  if (!refusal) return adviceStatus(record.state);
  const stage =
    refusal.stage === "account" ? "계정 확인 요청" : "계정 확인 후 모델 요청";
  const reason = refusal.status === 429 ? "한도 도달" : "거절";
  return `${stage} ${reason} (HTTP ${refusal.status}) · 다시 보내지 않습니다`;
}

type Props = { w: Workspace; plan: GPUPlan };

function Inspector({ w, plan, close }: Props & { close: () => void }) {
  const { snap, readExtra } = w;
  const [data, show] = useState<Review>();
  const [error, issue] = useState("");
  const [revision, reload] = useState(0);
  const [receipt, track] = useState<{
    seq: number;
    input: string;
    id: string;
  }>();
  const [account, allowAccount] = useState(false);
  const [model, allowModel] = useState(false);
  const [cost, confirmCost] = useState(false);
  const posting = useRef(false);
  const key = plan.gpu_plan_id;
  const floor = Math.max(snap.as_of_seq, receipt?.seq ?? 0);
  const value = data && currentRead(data, snap, floor) ? data : undefined;
  const record = value?.advice;
  const target = record?.summary ?? value?.summary;
  const wire = record?.wire ?? value?.wire;
  const deadline = Math.min(
    record?.expires_at ?? Infinity,
    target?.permit_expires_at ?? 0,
  );
  const expired =
    Math.max(w.me.server_time, snap.server_time, value?.server_time ?? 0) >=
    deadline;

  useEffect(() => {
    if (document.hidden || !navigator.onLine) return;
    const controller = new AbortController();
    const { signal } = controller;
    void readExtra<Review>("/gpu-plans/" + key + "/advice", signal)
      .then((d) => {
        if (signal.aborted || document.hidden || !navigator.onLine) return;
        const r = d.advice;
        if (
          !currentRead(d, snap, floor) ||
          d.project_id !== plan.project_id ||
          d.revision_id !== plan.revision_id ||
          d.scope_hash !== plan.scope_hash ||
          d.gpu_plan_id !== key ||
          (receipt &&
            (r?.conversation_id !== receipt.id ||
              r.input_hash !== receipt.input)) ||
          (r &&
            (r.summary.gpu_plan_id !== key ||
              r.summary.revision_id !== d.revision_id ||
              r.project_id !== d.project_id ||
              r.source_run_id !== plan.attempts.at(-1)?.run_id ||
              (r.state === "ready" &&
                (d.wire !== r.wire || d.input_hash !== r.input_hash))))
        ) {
          throw new Error("이 계획의 최신 조언 기록을 확인할 수 없습니다.");
        }
        show(d);
        issue("");
      })
      .catch((err: Error) => {
        if (signal.aborted) return;
        show(undefined);
        issue(err.message);
      });
    return () => controller.abort();
  }, [floor, key, plan, readExtra, receipt, revision, snap]);

  useEffect(() => {
    allowAccount(false);
    allowModel(false);
    confirmCost(false);
  }, [record?.consent_hash]);

  async function submit() {
    if (
      !value ||
      !target ||
      !value.input_hash ||
      value.reason ||
      expired ||
      w.busy ||
      posting.current ||
      document.hidden ||
      !navigator.onLine
    )
      return;
    if (
      record &&
      (!record.consent_hash ||
        record.state !== "ready" ||
        record.requests_left !== 1 ||
        !account ||
        !model ||
        !cost)
    )
      return;
    posting.current = true;
    const mode = "gpu_metrics";
    const op = record
      ? await w.write(
          "/conversations/" + record.conversation_id + "/tasks",
          record.version,
          {
            mode,
            project_id: value.project_id,
            epoch: record.epoch,
            input_hash: record.input_hash,
            consent_hash: record.consent_hash,
            agree_account_check: account,
            agree_model: model,
            agree_existing_plan: cost,
          },
        )
      : await w.write(
          "/projects/" + value.project_id + "/conversations",
          value.project_version,
          {
            mode,
            scope_hash: value.scope_hash,
            gpu_plan_id: key,
            input_hash: value.input_hash,
          },
        );
    posting.current = false;
    show(undefined);
    allowAccount(false);
    allowModel(false);
    confirmCost(false);
    if (
      !op ||
      op.kind !== "gpu_advice" ||
      op.project_id !== value.project_id ||
      op.input_hash !== value.input_hash ||
      !validKey(op.conversation_id) ||
      !Number.isSafeInteger(Number(op.seq)) ||
      (record && record.conversation_id !== op.conversation_id)
    ) {
      issue("접수 확인이 필요합니다. 다시 보내지 않고 기록을 조회합니다.");
      reload((n) => n + 1);
      return;
    }
    track({
      seq: Number(op.seq),
      input: value.input_hash,
      id: op.conversation_id,
    });
  }

  const recorded = value?.reason === "gpu_advice_spent";
  const ready = !value?.reason && !!target && !expired;
  const result = record?.state === "verified" ? record.result : undefined;
  return (
    <section className="gpu-consult" aria-label="Codex 시험 비교">
      <strong>Codex 시험 비교 · PC 전용</strong>
      <p>
        조언으로 코드를 바꾸거나 계획을 수락하지 않습니다. 로컬 결과와 학습은
        그대로 유지됩니다.
      </p>
      {error && <p role="alert">{error}</p>}
      {!value && !error && <p role="status">기록 확인 중</p>}
      {value && (
        <>
          <p>
            합성 시험 두 건 · 배치 × 누적 · 관측 피크는 MiB 단위 올림, 첫 갱신
            이후 처리량은 정수 반올림
          </p>
          {value.candidates.map((v, i) => (
            <p key={v.id} className="gpu-prior">
              <b>
                {v.id} · {v.micro} × {v.accum}
              </b>{" "}
              · {v.peak_mib} MiB · {v.tokens_per_s.toLocaleString("ko-KR")}{" "}
              토큰/초
              <br />
              로컬 실행 {short(plan.attempts[i].run_id)}
            </p>
          ))}
          {value.reason && value.reason !== "gpu_advice_spent" && (
            <p role="status">전송 불가 · {explain(value.reason)}</p>
          )}
          {target && wire && (
            <>
              <p>
                OpenAI · {target.model} · 전용 계정 및 워크스페이스{" "}
                <code>{target.account_tag}</code> · {target.plan_type}
              </p>
              {recorded ? (
                <p>
                  접수한 요청의 기록입니다. 다시 조회해도 새 요청을 보내지
                  않습니다.
                </p>
              ) : (
                <p>
                  수치와 익명 근거 A·B를 보냅니다. 로컬 ID, 코드, 파일, 경로는
                  제외합니다. 인증과 계정 확인에는 전용 계정 정보가 사용됩니다.
                </p>
              )}
              <details>
                <summary>
                  {recorded
                    ? "요청 당시 본문과 전송 대상"
                    : "모델에 보낼 본문과 전송 대상"}
                </summary>
                <p>
                  chatgpt.com · GET /backend-api/wham/accounts/check · POST
                  /backend-api/codex/responses
                </p>
                <pre>{wire}</pre>
              </details>
              {!recorded && (
                <p>
                  분석 1건 · 계정 확인 1회 + 모델 요청 1회 · 확인 화면을 연 뒤
                  최대 5분 · 응답을 잃어도 재전송하지 않습니다.
                </p>
              )}
              {!record && ready && (
                <button
                  type="button"
                  disabled={w.busy}
                  onClick={() => void submit()}
                >
                  동의 화면 열기 · 전송 없음
                </button>
              )}
              {record?.state === "ready" && ready && (
                <>
                  <p>
                    동의 기한 {time(deadline)} · 작업 1건과 요청 2건을
                    차감합니다.
                  </p>
                  <div className="gpu-options">
                    <label>
                      <input
                        type="checkbox"
                        checked={account}
                        onChange={(e) => allowAccount(e.target.checked)}
                      />
                      전용 계정 확인 1회 허용
                    </label>
                    <label>
                      <input
                        type="checkbox"
                        checked={model}
                        onChange={(e) => allowModel(e.target.checked)}
                      />
                      표시된 합성 요약 전송 1회 허용
                    </label>
                    <label>
                      <input
                        type="checkbox"
                        checked={cost}
                        onChange={(e) => confirmCost(e.target.checked)}
                      />
                      기존 요금제 사용량만 차감되고 추가 결제가 없음을
                      확인했습니다.
                    </label>
                  </div>
                  <button
                    type="button"
                    className="primary"
                    disabled={
                      !account ||
                      !model ||
                      !cost ||
                      w.busy ||
                      !record.consent_hash ||
                      record.requests_left !== 1
                    }
                    onClick={() => void submit()}
                  >
                    동의하고 한 번 요청
                  </button>
                </>
              )}
              {expired && (!record || record.state === "ready") && (
                <p role="status">기한이 지났습니다. 전송하지 않았습니다.</p>
              )}
              {record && record.state !== "ready" && (
                <>
                  <p role="status">
                    <span className={record.refusal ? "error" : undefined}>
                      {comparisonStatus(record)}
                    </span>
                  </p>
                  <p>
                    전송 시도 기록 {record.contacts}/2회 ·{" "}
                    {record.refusal?.stage === "account"
                      ? "모델 요청은 보내지 않았습니다."
                      : record.refusal
                        ? "조언을 받지 못해 로컬 결과를 유지합니다."
                        : "도달과 응답 확인은 별도입니다."}
                  </p>
                  {result && (
                    <>
                      <p>
                        <b>제안 {result.candidate}</b> ·{" "}
                        {message[result.reason]} 근거{" "}
                        {result.evidence.join(" · ")}
                      </p>
                      <p>
                        한 번의 짧은 시험으로 메모리 여유와 전체 학습 성능을
                        보장할 수 없습니다.
                      </p>
                    </>
                  )}
                  <details>
                    <summary>조언 기록</summary>
                    <p>
                      대화 <code>{record.conversation_id}</code>
                    </p>
                    <p>
                      입력 <code>{record.input_hash}</code>
                    </p>
                    {record.result_hash && (
                      <p>
                        답변 <code>{record.result_hash}</code>
                      </p>
                    )}
                  </details>
                </>
              )}
            </>
          )}
        </>
      )}
      <button
        type="button"
        disabled={w.busy}
        onClick={() => reload((n) => n + 1)}
      >
        기록만 다시 조회
      </button>
      <button type="button" disabled={w.busy} onClick={close}>
        {record && record.state !== "ready" ? "비교 닫기" : "보내지 않고 닫기"}
      </button>
    </section>
  );
}

export function GPUComparison({ w, plan }: Props) {
  const [opened, toggle] = useState(false);
  if (
    w.me.role !== "admin" ||
    w.me.private ||
    w.snap.project?.state !== "active" ||
    plan.state !== "completed" ||
    plan.grant.level !== "L2" ||
    plan.grant.cuda_trial !== "bounded-v1" ||
    plan.policy.advice !== "off" ||
    String(plan.requested.seed) !== "123" ||
    plan.attempts.length !== 3 ||
    plan.attempts[2].purpose !== "train" ||
    plan.attempts[2].verdict !== "completed" ||
    !plan.attempts
      .slice(0, 2)
      .every(
        (a, i) =>
          a.purpose === "probe" &&
          a.verdict === "passed" &&
          a.selection.pair.join(",") === (i ? "16,1" : "1,16"),
      )
  )
    return null;
  return opened ? (
    <Inspector w={w} plan={plan} close={() => toggle(false)} />
  ) : (
    <button type="button" disabled={w.busy} onClick={() => toggle(true)}>
      Codex 비교 요약 확인 · 전송 없음
    </button>
  );
}
