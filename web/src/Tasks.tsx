import { useState } from "react";
import {
  ArrowRight,
  CodeXml,
  FileDiff,
  MessageCircleQuestion,
  Plus,
  Send,
  Square,
} from "lucide-react";
import type { RequestRow, TaskDetail, Workspace } from "./types";
import {
  Badge,
  Diagnostic,
  Empty,
  ID,
  label,
  moment,
  requestNames,
  short,
  time,
  Title,
} from "./ui";
import { ReviewPanel } from "./Review";

const kinds: Record<string, string> = {
  agentMessage: "답변",
  fileChange: "파일 변경",
  commandExecution: "명령 실행",
  userMessage: "지시",
  reasoning: "처리 과정",
  plan: "계획",
};
const actions: Record<string, string> = {
  begin: "지시",
  steer: "추가 지시",
  interrupt: "중단",
};
function RequestLink({
  r,
  w,
}: {
  r: RequestRow | TaskDetail["requests"][number];
  w: Workspace;
}) {
  const info =
    "project_id" in r
      ? r
      : w.snap.requests.find((x) => x.request_id === r.request_id);
  const project = info?.project_id ?? w.route.project;
  const entry = w.snap.projects.find((p) => p.project_id === project);
  return (
    <button
      className="list-link request-row"
      id={"open-" + r.request_id}
      onClick={() =>
        w.go({
          page: "inbox",
          project,
          id: r.request_id,
          history: w.route.history,
        })
      }
    >
      <span className="type-icon">
        {r.kind === "question" ? <MessageCircleQuestion /> : <FileDiff />}
      </span>
      <span>
        <b>
          {requestNames[r.kind]} · {entry?.name || short(project)}
          {entry?.state === "archived" && " · 보관"}
        </b>
        {info && w.route.page === "inbox" && (
          <span className="excerpt">{info.instruction}</span>
        )}
        <small>
          {info &&
            (r.state === "pending" ? (
              <span className="deadline">
                {moment(info.expires_at, w.me.server_time)} 만료 ·{" "}
              </span>
            ) : (
              time(info.created_at) + " · "
            ))}
          <code>{short(r.request_id)}</code>
        </small>
      </span>
      <Badge state={r.state} />
      <ArrowRight />
    </button>
  );
}

export function InboxView({ w }: { w: Workspace }) {
  const { review, requests } = w.snap;
  if (review) return <ReviewPanel key={review.request_id} r={review} w={w} />;
  const waiting = requests
    .filter((r) => r.state === "pending")
    .sort((a, b) => a.expires_at - b.expires_at);
  const past = requests.filter((r) => r.state !== "pending");
  return (
    <>
      <Title
        title={"응답 대기 " + waiting.length + "건"}
        detail="같은 요청은 어느 기기에서든 한 번만 결정할 수 있습니다."
      />
      {waiting.length ? (
        <div className="inbox">
          {waiting.map((r) => (
            <RequestLink key={r.request_id} r={r} w={w} />
          ))}
        </div>
      ) : (
        <Empty title="대기 중인 요청이 없습니다" />
      )}
      {past.length > 0 && (
        <>
          <Title title="처리 이력" />
          {past.map((r) => (
            <RequestLink key={r.request_id} r={r} w={w} />
          ))}
        </>
      )}
    </>
  );
}

function Progress({ w, t }: { w: Workspace; t: TaskDetail }) {
  const [extra, setExtra] = useState("");
  const waiting = t.requests.some((r) => !r.closed_at);
  const trial = w.snap.conversations
    .find((c) => c.conversation_id === t.conversation_id)
    ?.account.startsWith("trial-");
  const supplement = trial ? (w.snap.project?.codex?.trial_steer ?? "") : extra;
  return (
    <section className="panel progress">
      <div className="spread">
        <div>
          <h3>작업 기록</h3>
          <small>{time(t.created_at)}</small>
        </div>
        <div className="actions">
          <ID value={t.task_id} name="작업" />
          <Badge state={t.state} />
        </div>
      </div>
      <div className="bubble">{t.instruction}</div>
      {t.intents.map((i) => (
        <div key={i.intent_id} className="spread">
          <div>
            <small>
              {actions[i.action]}
              {i.action === "steer" && " · " + i.text}
            </small>
            {i.action === "begin" && i.text && i.text !== t.instruction && (
              <details>
                <summary>지시와 선택한 사본 내용</summary>
                <pre>{i.text}</pre>
              </details>
            )}
            {i.reason && <Diagnostic code={i.reason} />}
          </div>
          <Badge state={i.state} />
        </div>
      ))}
      {t.requests.map((r) => (
        <RequestLink key={r.request_id} w={w} r={r} />
      ))}
      {t.items.map((i) => (
        <div key={i.item_id} className="entry">
          <div className="spread">
            <small>
              {kinds[i.item_type] ?? i.item_type} · {label(i.state)}
            </small>
            <ID value={i.item_id} name="항목" />
          </div>
          {i.output && <pre>{i.output}</pre>}
        </div>
      ))}
      {t.diff && (
        <details>
          <summary>누적 diff</summary>
          <pre>{t.diff}</pre>
        </details>
      )}
      {t.result && (
        <details>
          <summary>최종 메시지</summary>
          <pre>{t.result}</pre>
        </details>
      )}
      {t.reason && <Diagnostic code={t.reason} />}
      {(!trial || w.me.role === "admin") &&
        ["running", "queued", "starting"].includes(t.state) && (
          <>
            {t.state === "running" && !waiting && (
              <label>
                추가 지시
                <textarea
                  value={supplement}
                  readOnly={trial}
                  onChange={(e) => setExtra(e.target.value)}
                  placeholder="같은 작업에 보충할 내용을 적으세요."
                />
              </label>
            )}
            <div className="spread">
              <button
                className="warning"
                onClick={() =>
                  confirm(
                    "‘" +
                      t.instruction +
                      "’ 작업을 중단할까요? 처리 중인 요청도 영향을 받습니다.",
                  ) &&
                  void w.write(
                    "/tasks/" + t.task_id + "/interrupt",
                    t.control_version,
                    { project_id: t.project_id },
                  )
                }
              >
                <Square />
                작업 중단
              </button>
              {t.state === "running" && !waiting && (
                <button
                  className="primary"
                  disabled={!supplement.trim()}
                  onClick={() =>
                    void w.write(
                      "/tasks/" + t.task_id + "/steer",
                      t.control_version,
                      { project_id: t.project_id, text: supplement },
                    )
                  }
                >
                  <Send />
                  추가 지시 보내기
                </button>
              )}
            </div>
          </>
        )}
    </section>
  );
}
export function Tasks({ w }: { w: Workspace }) {
  const { snap, go, write } = w;
  const p = snap.project!;
  const revs = snap.revisions || [];
  const [revision, setRevision] = useState(() => revs[0]?.revision_id ?? "");
  const [title, setTitle] = useState("");
  const [draft, setDraft] = useState<{
    key: string;
    text: string;
    files: string[];
  }>();
  const t = snap.currentTask;
  const c =
    snap.conversations.find(
      (x) => x.conversation_id === (t?.conversation_id ?? w.route.dialog),
    ) ?? snap.conversations[0];
  const active = p.state === "active";
  const live = p.codex;
  const chosen = revision || revs[0]?.revision_id;
  const canOpenLive = Boolean(
    live?.permit &&
    (!live.trial || w.me.role === "admin") &&
    !live.reason &&
    chosen === live.revision_id,
  );
  const isTrial = c?.account.startsWith("trial-");
  const mayControl = !isTrial || w.me.role === "admin";
  const key = c?.conversation_id + "/" + c?.version;
  const current = draft?.key === key ? draft : { key, text: "", files: [] };
  const instruction = isTrial ? (live?.trial_request ?? "") : current.text;
  const sources = c?.source_files;
  const canSubmit =
    c?.account === "simulation" ||
    (live?.permit === c?.account && !live?.reason);
  const trialUsed =
    isTrial && snap.tasks.some((x) => x.conversation_id === c.conversation_id);
  const create = async (mode: "simulation" | "codex") => {
    if (
      await write("/projects/" + p.project_id + "/conversations", p.version, {
        title,
        revision_id: chosen,
        mode,
        ...(mode === "codex" ? { permit: live?.permit } : {}),
        scope_hash: p.scope_hash,
      })
    )
      go({ ...w.route, id: undefined, dialog: undefined });
  };
  const submit = async () => {
    const result = await write(
      "/conversations/" + c.conversation_id + "/tasks",
      c.version,
      {
        project_id: p.project_id,
        text: instruction,
        ...(sources && current.files.length
          ? {
              source_files: Object.fromEntries(
                current.files.map((name) => [name, sources[name]]),
              ),
            }
          : {}),
      },
    );
    if (result) {
      setDraft(undefined);
      go({ ...w.route, id: result.task_id });
    }
  };
  return (
    <>
      <Title
        title="Codex 대화"
        detail={
          live && !live.reason
            ? "실제 Codex · " +
              live.model +
              (live.trial ? " · 격리 시험 전용" : "")
            : "실제 Codex 꺼짐"
        }
      />
      {[...new Set([live?.reason, w.me.codex_failure])].map(
        (code) =>
          code &&
          code !== "codex_disabled" && (
            <div className="alert" key={code}>
              <Diagnostic code={code} />
            </div>
          ),
      )}
      {active &&
        (!c || (c.state === "closed" && c === snap.conversations[0])) &&
        (!p.spec.simulation && !live?.permit ? (
          <Empty title="모의 작업이 꺼져 있습니다">
            <p>작업용 코드 버전과 계정 범위를 PC에서 지정하세요.</p>
          </Empty>
        ) : !revs.length ? (
          <Empty title="등록한 코드가 필요합니다">
            <button onClick={() => go({ page: "code", project: p.project_id })}>
              <CodeXml />
              코드로 이동
            </button>
          </Empty>
        ) : (
          <section className="panel">
            <label>
              대화 제목
              <input
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                maxLength={100}
              />
            </label>
            <label>
              사본으로 쓸 코드
              <select
                value={revision || revs[0].revision_id}
                onChange={(e) => setRevision(e.target.value)}
              >
                {revs.map((r) => (
                  <option key={r.revision_id} value={r.revision_id}>
                    {time(r.created_at)} · {short(r.revision_id)}
                  </option>
                ))}
              </select>
            </label>
            <small>
              읽기 범위 · {p.spec.files.join(", ")}{" "}
              {Object.keys(p.proof.instructions).join(", ")}
              <br />
              {p.spec.simulation &&
                "모의 응답기는 line.txt 한 줄 변경만 제안합니다."}
            </small>
            {p.spec.simulation && (
              <button
                className="primary"
                disabled={!title.trim()}
                onClick={() => void create("simulation")}
              >
                <Plus />
                모의 대화 열기
              </button>
            )}
            {live?.permit && (
              <>
                <h3>실제 Codex {live.trial ? "격리 시험" : ""}</h3>
                <p>
                  PC에서 허용한 {live.model}로 지시, 위 파일·지침, 변경분과 도구
                  출력이 전송됩니다. 기존 사용 한도가 차감될 수 있습니다.
                </p>
                <ID name="허용 코드" value={live.revision_id!} />
                <small>
                  남은 작업 {live.remaining}건 · 요청 {live.requests_left}회 ·{" "}
                  {time(live.expires_at)} 만료
                </small>
                {!canOpenLive && (
                  <p className="alert">
                    {live.trial && w.me.role !== "admin"
                      ? "격리 시험은 PC 관리자만 진행할 수 있습니다."
                      : live.reason
                        ? "연동 상태를 확인하세요."
                        : "허용된 코드 버전을 선택하세요."}
                  </p>
                )}
                <button
                  disabled={!canOpenLive || !title.trim()}
                  onClick={() => void create("codex")}
                >
                  <Plus />
                  실제 Codex 대화 열기
                </button>
              </>
            )}
          </section>
        ))}
      {snap.conversations.length > 1 && (
        <label>
          대화 이력
          <select
            value={c?.conversation_id}
            onChange={(e) =>
              go({ ...w.route, dialog: e.target.value, id: undefined })
            }
          >
            {snap.conversations.map((row) => (
              <option key={row.conversation_id} value={row.conversation_id}>
                {label(row.state)} · {row.title} · {short(row.conversation_id)}
              </option>
            ))}
          </select>
        </label>
      )}
      {c && (
        <section className="panel">
          <div className="spread">
            <h3>{c.title}</h3>
            <Badge state={c.state} />
          </div>
          <div className="actions conversation-ids">
            <ID value={c.conversation_id} name="대화" />
            {c.account !== "simulation" && (
              <ID value={c.account} name={isTrial ? "시험 허용 ID" : "계정"} />
            )}
            <ID value={c.revision_id} name="버전" />
            <small>
              {c.cwd} · 격리된 사본 ·{" "}
              {c.account === "simulation"
                ? "모의 작업"
                : c.account.startsWith("trial-")
                  ? "실제 Codex 시험"
                  : "실제 Codex"}
            </small>
          </div>
          {isTrial &&
            (mayControl ? (
              <small>
                한 대화에서 한 번만 시험합니다. 고정 지시와 보충 내용만 전송할
                수 있습니다.
              </small>
            ) : (
              <p>실제 연동 시험은 PC 관리자만 진행할 수 있습니다.</p>
            ))}
          {trialUsed && c.state === "idle" && (
            <p>다음 시험은 이 대화를 닫고 새 사본에서 진행하세요.</p>
          )}
          {c.reason && (
            <div className="alert">
              <Diagnostic code={c.reason} />
              기존 응답은 다시 전송하지 않습니다.
            </div>
          )}
          {active && mayControl && c.state === "idle" && !trialUsed && (
            <label>
              작업 지시
              <textarea
                readOnly={isTrial}
                value={instruction}
                onChange={(e) => setDraft({ ...current, text: e.target.value })}
                placeholder={
                  c.account === "simulation"
                    ? "파일 한 줄 변경 요청 · /question 질문 · /wait 보충 지시 대기"
                    : "외부 전송 범위 내에서 입력하세요."
                }
              />
            </label>
          )}
          {active && canSubmit && sources && (
            <details key={key}>
              <summary>코드 첨부 · {current.files.length}개 선택</summary>
              <p>
                작업 시작 시 선택한 사본의 전체 내용과 경로를 모델로 보냅니다.
                이전 대화 내용은 같은 대화에 남습니다. 비밀값이 있는 파일은
                선택하지 마세요.
              </p>
              {p.spec.files
                .filter((name) => Object.hasOwn(sources, name))
                .map((name) => (
                  <label key={name} className="check">
                    <input
                      type="checkbox"
                      aria-label={"코드 첨부 " + name}
                      checked={current.files.includes(name)}
                      onChange={(e) =>
                        setDraft({
                          ...current,
                          files: e.target.checked
                            ? [...current.files, name]
                            : current.files.filter((x) => x !== name),
                        })
                      }
                    />
                    <span className="mono">
                      {name} · {short(sources[name])}
                    </span>
                  </label>
                ))}
            </details>
          )}
          <div className="spread">
            {active &&
              mayControl &&
              (c.state === "idle" ||
                (c.state === "blocked" && w.me.role === "admin")) && (
                <button
                  onClick={() =>
                    void write(
                      "/conversations/" + c.conversation_id + "/close",
                      c.version,
                      { project_id: p.project_id },
                    )
                  }
                >
                  {c.state === "blocked" ? "종료 확인 후 봉인" : "대화 닫기"}
                </button>
              )}
            {active && mayControl && c.state === "idle" && !trialUsed && (
              <button
                className="primary"
                disabled={!canSubmit || !instruction.trim()}
                onClick={() => void submit()}
              >
                <Send />
                작업 시작
              </button>
            )}
          </div>
        </section>
      )}
      {snap.tasks.some((row) => row.conversation_id === c?.conversation_id) && (
        <label>
          작업 이력
          <select
            value={t?.task_id || ""}
            onChange={(e) => go({ ...w.route, id: e.target.value })}
          >
            {!t && <option value="">지난 작업 선택</option>}
            {snap.tasks
              .filter((row) => row.conversation_id === c.conversation_id)
              .map((row) => (
                <option key={row.task_id} value={row.task_id}>
                  {label(row.state)} · {short(row.task_id)} · {row.instruction}
                </option>
              ))}
          </select>
        </label>
      )}
      {t && <Progress key={t.task_id} w={w} t={t} />}
    </>
  );
}
