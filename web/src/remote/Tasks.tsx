import { useState } from "react";
import { MessageSquarePlus, Send, Square } from "lucide-react";
import { Badge, ID, label, requestNames, short, time } from "../ui";
import {
  Facts,
  field,
  Pages,
  RevisionField,
  Row,
  type Context,
} from "./shared";
import type { Project, Revision, TaskView, Thread, Work } from "./work";

export function NewThread({
  work,
  p,
  rows,
}: {
  work: Work;
  p: Project;
  rows: Revision[];
}) {
  const [real, setReal] = useState(!p.simulation);
  if (!p.can_open || !rows.length) return null;
  const revision = p.codex.revision_id;
  return (
    <details className="phone-form">
      <summary>
        <MessageSquarePlus />
        대화 시작
      </summary>
      <form
        className="stack"
        onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const title = field(form, "title");
          if (title)
            work.write("conversation.open", {
              version: p.version,
              project_id: p.project_id,
              scope_hash: p.scope_hash,
              title,
              mode: real ? "codex" : "simulation",
              revision_id: real ? revision : field(form, "revision"),
            });
        }}
      >
        <label>
          대화 제목
          <input required name="title" maxLength={100} autoComplete="off" />
        </label>
        <label>
          실행 환경
          <select
            value={real ? "codex" : "simulation"}
            onChange={(e) => setReal(e.target.value === "codex")}
          >
            {p.simulation && <option value="simulation">모의 Codex</option>}
            {revision && (
              <option value="codex">실제 Codex · {p.codex.model}</option>
            )}
          </select>
        </label>
        {real ? (
          <small>
            PC에서 허용한 코드 {short(revision)} · {time(p.codex.expires_at)}
            까지
          </small>
        ) : (
          <RevisionField rows={rows} />
        )}
        <button className="primary" disabled={real ? !revision : !p.simulation}>
          대화 시작 검토
        </button>
      </form>
    </details>
  );
}

function Instructions({
  work,
  action,
  owner,
}: {
  work: Work;
  action: "task.start" | "task.steer";
  owner: {
    project_id: string;
    version: number;
    task_id?: string;
    conversation_id?: string;
  };
}) {
  const title = action === "task.start" ? "작업 지시" : "추가 지시";
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        const text = field(e.currentTarget, "text");
        if (text) work.write(action, { ...owner, text });
      }}
    >
      <label>
        {title}
        <textarea
          name="text"
          maxLength={8000}
          required
          rows={3}
          autoComplete="off"
          spellCheck={false}
        />
      </label>
      <button className="primary">
        <Send />
        {title} 검토
      </button>
    </form>
  );
}

export function Conversation({
  work,
  at,
  thread: c,
}: Context & { thread: Thread }) {
  const owner = {
    project_id: at.pid!,
    conversation_id: c.conversation_id,
    version: c.version,
  };
  return (
    <section className="panel">
      <div className="spread">
        <h3>{c.title}</h3>
        <Badge state={c.state} />
      </div>
      <small>
        {c.mode === "simulation" ? "모의" : "실제"} Codex · 코드{" "}
        {short(c.revision_id)} · {time(c.created_at)}
      </small>
      {c.can_start && (
        <Instructions work={work} action="task.start" owner={owner} />
      )}
      <div className="actions">
        <button
          onClick={() =>
            work.go({ page: "tasks", pid: at.pid, history: at.history })
          }
        >
          작업 목록
        </button>
        {c.can_close && (
          <button onClick={() => work.write("conversation.close", owner)}>
            대화 종료
          </button>
        )}
      </div>
    </section>
  );
}
export function TaskPanel({ work, at, row: t }: Context & { row: TaskView }) {
  const owner = {
    project_id: t.project_id,
    task_id: t.task_id,
    version: t.control_version,
  };
  const next = t.requests.next ?? t.items.next ?? t.intents.next;
  return (
    <>
      <div className="spread">
        <h1>작업 기록</h1>
        <Badge state={t.state} />
      </div>
      <p className="phone-text">{t.instruction}</p>
      <Facts
        rows={[
          ["작업", <ID value={t.task_id} />],
          ["접수", time(t.created_at)],
          ["종료", time(t.ended_at)],
          ["상태 사유", t.reason && label(t.reason)],
        ]}
      />
      {t.requests.rows.map((r) => (
        <Row
          key={r.request_id}
          open={() =>
            work.go({
              page: "review",
              pid: at.pid,
              id: r.request_id,
              history: at.history,
            })
          }
        >
          <strong>{requestNames[r.kind]} 검토</strong> <Badge state={r.state} />
          <small>
            {short(r.request_id)} · 전달 {label(r.delivery)} · 검증{" "}
            {label(r.effect)}
          </small>
        </Row>
      ))}
      {t.can_steer && (
        <Instructions work={work} action="task.steer" owner={owner} />
      )}
      {t.can_stop && (
        <button
          className="danger"
          onClick={() => work.write("task.stop", owner)}
        >
          <Square />이 작업 중단
        </button>
      )}
      {t.result && (
        <section className="stack">
          <h2>응답</h2>
          <pre>{t.result}</pre>
        </section>
      )}
      <section className="panel">
        <h2>작업자 전달</h2>
        {t.intents.rows.map((i) => (
          <div key={i.intent_id}>
            <strong>{label(i.action)}</strong> <Badge state={i.state} />
            {i.text && <p className="phone-text">{i.text}</p>}
            {i.reason && <small>{label(i.reason)}</small>}
          </div>
        ))}
        {t.items.rows.map((i) => (
          <div key={i.item_id}>
            <strong>{label(i.item_type)}</strong> <Badge state={i.state} />
            {i.text && <p className="phone-text">{i.text}</p>}
          </div>
        ))}
      </section>
      {t.diff && (
        <details>
          <summary>작업 사본의 차이</summary>
          <pre>{t.diff}</pre>
        </details>
      )}
      <Pages work={work} at={at} next={next} />
    </>
  );
}
