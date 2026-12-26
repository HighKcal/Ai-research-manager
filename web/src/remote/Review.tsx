import { useState } from "react";
import { Check, KeyRound, X } from "lucide-react";
import { Badge, ID, label, requestNames, short, time } from "../ui";
import { completeFiles } from "../inspection";
import { Diff } from "../Review";
import type { Review } from "../types";
import type { Action, Pending, Plan } from "./ledger";
import type { ReviewView, Work } from "./work";
import { Facts, useRemaining, type Context } from "./shared";

function Target({ t }: { t: Review["target"] }) {
  const paths = t.files?.map((f) => f.path) ?? [];
  return (
    <>
      <Facts
        rows={[
          [
            "실행 환경",
            t.account === "simulation" ? "모의 Codex" : "실제 Codex",
          ],
          ["작업 폴더", <code>{t.params?.cwd ?? t.cwd}</code>],
          ["요청 이유", t.params?.reason || "별도 설명 없음"],
          ["허용 범위", t.scope === "once" ? "이번 요청 한 번" : "PC에서 확인"],
        ]}
      />
      {t.command && (
        <div>
          <h3>명령</h3>
          <pre dir="ltr">{t.command}</pre>
        </div>
      )}
      {t.network && (
        <div>
          <h3>네트워크 목적지</h3>
          <pre>{JSON.stringify(t.network, null, 2)}</pre>
        </div>
      )}
      {t.params?.permissions && (
        <div>
          <h3>요청 권한</h3>
          <pre>{JSON.stringify(t.params.permissions, null, 2)}</pre>
        </div>
      )}
      {t.blocked && (
        <p className="caution">
          현재 정책에서는 수락할 수 없습니다. PC에서 요청 범위를 확인하세요.
        </p>
      )}
      {t.files?.map((f, i) => (
        <Diff key={f.path} file={f} paths={paths} index={i} wrap />
      ))}
    </>
  );
}

export function ReviewPanel({
  work,
  at,
  row: r,
}: Context & { row: ReviewView }) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const seconds = useRemaining(work, r.expires_at);
  const t = r.target;
  const valid =
    r.complete &&
    !!t &&
    t.task_id === r.task_id &&
    t.epoch === r.epoch &&
    t.project_id === r.project_id &&
    r.project_id === at.pid &&
    t.item_id === r.item_id &&
    t.conversation_id === r.conversation_id &&
    r.request_id === at.id &&
    !!r.target_hash &&
    t.scope === "once";
  const canAccept =
    valid &&
    r.can_accept &&
    completeFiles({ target: t, can_accept: 1, kind: r.kind });
  const canAnswer =
    valid &&
    r.can_answer &&
    t.questions?.length &&
    t.questions.every((q) => q.options.some((o) => o.label === answers[q.id]));
  const input = {
    project_id: r.project_id,
    task_id: r.task_id,
    request_id: r.request_id,
    version: r.version,
    epoch: r.epoch,
    control_version: r.control_version,
    target_hash: r.target_hash,
  };
  return (
    <>
      <div className="spread">
        <h1>{requestNames[r.kind] ?? "요청"} 검토</h1>
        <Badge state={r.state} />
      </div>
      <p className="phone-text">{r.instruction}</p>
      <Facts
        rows={[
          ["요청", <ID value={r.request_id} />],
          ["작업", <ID value={r.task_id} />],
          [
            "기한",
            r.state === "pending"
              ? seconds
                ? time(r.expires_at) + " · " + seconds + "초 남음"
                : "만료"
              : time(r.expires_at),
          ],
        ]}
      />
      {valid ? (
        <Target t={t} />
      ) : (
        <p className="caution">
          대상을 온전히 확인할 수 없습니다. PC에서 검토하세요.
        </p>
      )}
      {valid &&
        t.questions?.map((q) => (
          <fieldset
            className="stack"
            key={q.id}
            disabled={!r.can_answer || !seconds}
          >
            <legend>
              {q.header} · {q.question}
            </legend>
            {q.options.map((o) => (
              <label className="phone-choice" key={o.label}>
                <input
                  type="radio"
                  name={q.id}
                  checked={answers[q.id] === o.label}
                  onChange={() => setAnswers({ ...answers, [q.id]: o.label })}
                />
                <span>
                  {o.label}
                  <small>{o.description}</small>
                </span>
              </label>
            ))}
          </fieldset>
        ))}
      {r.state === "pending" && seconds > 0 && (
        <div className="actions review-actions">
          {r.can_decline && (
            <button
              onClick={() =>
                work.write("review.decide", { ...input, decision: "decline" })
              }
            >
              <X />
              거절
            </button>
          )}
          {canAccept && (
            <button
              className="primary"
              onClick={() =>
                work.write("review.decide", { ...input, decision: "accept" })
              }
            >
              <Check />
              수락 검토
            </button>
          )}
          {r.can_answer && (
            <button
              className="primary"
              disabled={!canAnswer}
              onClick={() => work.write("review.answer", { ...input, answers })}
            >
              답변 검토
            </button>
          )}
          {!r.can_decline && !r.can_answer && !canAccept && (
            <small>조회만 가능합니다. PC에서 권한과 작업자를 확인하세요.</small>
          )}
        </div>
      )}
      <section className="panel">
        <h2>처리 기록</h2>
        <Facts
          rows={[
            [
              "결정",
              <>
                {label(r.state)} · {time(r.decided_at)}
              </>,
            ],
            [
              "작업자 전달",
              <>
                {label(r.delivery)} · {time(r.written_at ?? r.attempted_at)}
              </>,
            ],
            ["Codex 처리", r.closed_at ? time(r.closed_at) : "미확인"],
            [
              "실행 결과",
              r.item_state
                ? label(r.item_state) +
                  (r.exit_code != null ? " · 종료 코드 " + r.exit_code : "")
                : "미확인",
            ],
            ["결과 검증", label(r.effect)],
          ]}
        />
        <button
          onClick={() =>
            work.go({
              page: "task",
              id: r.task_id,
              pid: r.project_id,
              history: at.history,
            })
          }
        >
          작업 기록 열기
        </button>
      </section>
    </>
  );
}

function Conditions({ plan: p, index }: { plan: Plan; index: number }) {
  return (
    <section className="panel">
      <h3>
        {index + 1}. {p.name}
      </h3>
      <Facts
        rows={[
          ["코드", <ID value={p.revision_id} />],
          ["사본", <code>{short(p.content_hash)}</code>],
          [
            "장치",
            p.device.toUpperCase() + (p.gpu_uuid ? " · " + p.gpu_uuid : ""),
          ],
          ["시드", String(p.seed)],
          ["조건", JSON.stringify(p.parameters)],
          ["기준", p.baseline],
          ["선행 조건", p.depends_on],
          [
            "평가",
            p.evaluation.dataset +
              " · " +
              p.evaluation.split +
              " · " +
              p.evaluation.metric +
              " (" +
              p.evaluation.unit +
              ")",
          ],
          [
            "시간 제한",
            p.limits.timeout_s ? p.limits.timeout_s + "초" : "미설정",
          ],
          [
            "메모리 한도",
            p.limits.memory_limit_mib
              ? p.limits.memory_limit_mib + " MiB"
              : "미설정",
          ],
          ...(p.device === "gpu"
            ? ([
                ["VRAM 최소", p.min_vram_mib + " MiB"],
                [
                  "VRAM 한도",
                  p.limits.vram_limit_mib
                    ? p.limits.vram_limit_mib + " MiB"
                    : "미설정",
                ],
                ["GPU 사용", p.limits.sharing ?? "기본 정책"],
              ] as [string, string][])
            : []),
          ["작업 폴더", <code>{p.cwd}</code>],
          ["필수 산출물", p.required_outputs.join(", ") || "없음"],
        ]}
      />
      <strong>실행 인수</strong>
      <pre dir="ltr">{JSON.stringify(p.argv, null, 2)}</pre>
    </section>
  );
}
const effects: Partial<Record<Action, string>> = {
  "conversation.open": "지정한 코드 버전으로 대화 한 개를 엽니다.",
  "task.start": "이 지시로 새 작업을 시작합니다.",
  "task.steer": "진행 중인 작업에 지시를 추가합니다.",
  "review.answer": "선택한 답변을 이 질문에 한 번 보냅니다.",
  "review.decide": "이 파일 변경을 작업 사본에 한 번 허용합니다.",
  "batch.create": "아래 조건을 대기열에 등록합니다.",
  "run.retry": "기존 실행에 연결된 새 실행 한 건을 등록합니다.",
};
export function Confirmation({
  work,
  pending,
}: {
  work: Work;
  pending: Pending;
}) {
  const {
    challenge: { preview: p, expires_at },
    action,
    input,
  } = pending;
  const remaining = useRemaining(work, expires_at);
  const answers = input.answers as Record<string, string> | undefined;
  const target = p.target;
  const exact =
    !action.startsWith("review.") ||
    (!!target &&
      p.request_id === input.request_id &&
      target.task_id === input.task_id &&
      target.project_id === input.project_id &&
      target.epoch === input.epoch &&
      p.input.target_hash === input.target_hash &&
      p.input.version === input.version &&
      p.input.control_version === input.control_version &&
      (action === "review.answer"
        ? !!target.questions?.length &&
          target.questions.every((q) =>
            q.options.some((o) => o.label === answers?.[q.id]),
          )
        : completeFiles({ kind: "file", can_accept: 1, target })));
  return (
    <div className="surface">
      <div>
        <small>
          {p.project} · {short(p.project_id)}
        </small>
        <h1>한 번 더 확인</h1>
      </div>
      <strong>{effects[action]}</strong>
      {p.mode && (
        <Facts
          rows={[
            [
              "전송",
              p.mode === "simulation"
                ? "모의 작업자 · 외부 전송 없음"
                : "실제 Codex · PC 허용 범위",
            ],
            ["대화", String(p.title ?? input.title ?? "")],
            ["코드", <ID value={p.revision_id!} />],
            ...(p.request_id
              ? ([["요청", <ID value={p.request_id} />]] as [
                  string,
                  React.ReactNode,
                ][])
              : []),
            ...(p.codex
              ? ([
                  ["모델", p.codex.model],
                  [
                    "남은 한도",
                    p.codex.remaining +
                      " 작업 · " +
                      p.codex.requests_left +
                      " 요청",
                  ],
                  ["허가 기한", time(p.codex.expires_at)],
                ] as [string, string][])
              : []),
          ]}
        />
      )}
      {typeof p.input.text === "string" && <pre>{p.input.text}</pre>}
      {target && exact && <Target t={target} />}
      {target?.questions?.map((q) => (
        <div key={q.id}>
          <small>{q.question}</small>
          <strong>{answers?.[q.id]}</strong>
        </div>
      ))}
      {p.plans && (
        <>
          <h2>
            {p.run_id ? "재시도" : "실험 묶음"} · 예상 {p.count}회
          </h2>
          {p.run_id && <ID name="원래 실행" value={p.run_id} />}
          {p.plans.map((plan, index) => (
            <Conditions key={index} plan={plan} index={index} />
          ))}
        </>
      )}
      <div className="panel">
        <p>
          {!remaining
            ? "기한이 지났습니다. 돌아가서 다시 검토하세요."
            : !exact
              ? "확인 대상이 달라졌습니다. 다시 검토하세요."
              : "패스키로 본인 확인 후 한 번만 제출합니다. " +
                remaining +
                "초 남음"}
        </p>
        <div className="actions review-actions">
          <button onClick={work.cancel}>돌아가기</button>
          <button
            className="primary"
            disabled={!remaining || !exact}
            onClick={work.confirm}
          >
            <KeyRound />
            패스키로 확인
          </button>
        </div>
      </div>
    </div>
  );
}
