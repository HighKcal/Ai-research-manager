import { useSyncExternalStore } from "react";
import {
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  CircleCheck,
  CodeXml,
  FlaskConical,
  Folder,
  Inbox,
  LockKeyhole,
  MessageSquare,
  RefreshCw,
  Smartphone,
} from "lucide-react";
import {
  Badge,
  clock,
  ID,
  label,
  Mark,
  requestNames,
  short,
  time,
} from "../ui";
import { DevicePanel, runtime } from "./Device";
import {
  BatchEditor,
  ComparePanel,
  Logs,
  RunPanel,
  RunRow,
} from "./Experiments";
import { CitationPanel, CodePanel } from "./Papers";
import { Confirmation, ReviewPanel } from "./Review";
import { Conversation, NewThread, TaskPanel } from "./Tasks";
import { Facts, locationText, Pages, Row, type Context } from "./shared";
import type { Entry, Loaded, Place, Project, Snapshot, Work } from "./work";
import type { Receipt } from "./ledger";

function projectAccess(p: Entry) {
  return [
    "조회",
    p.permissions.notes && "메모",
    p.permissions.codex && "Codex",
    p.permissions.experiments && "실험",
    p.permissions.logs && "로그",
  ]
    .filter(Boolean)
    .join(" · ");
}
function ProjectList({ work, entries }: { work: Work; entries: Entry[] }) {
  return (
    <div>
      {entries.map((p) => (
        <Row
          key={p.project_id}
          open={() =>
            work.go({
              page: "project",
              pid: p.project_id,
              history: p.state === "archived",
            })
          }
        >
          <strong>{p.name}</strong>{" "}
          {p.state === "archived" && <Badge state={p.state} />}
          <small>{projectAccess(p)}</small>
        </Row>
      ))}
      {!entries.length && (
        <p>표시할 프로젝트가 없습니다. PC에서 허용 범위를 확인하세요.</p>
      )}
    </div>
  );
}
function Received({ work, data }: { work: Work; data: Loaded }) {
  const { inbox, at } = data;
  return (
    <>
      <div className="spread">
        <h1>받은함</h1>
        <div className="actions">
          <button
            aria-pressed={!at.all}
            onClick={() => work.go({ page: "inbox" })}
          >
            대기 중
          </button>
          <button
            aria-pressed={!!at.all}
            onClick={() => work.go({ page: "inbox", all: true, history: true })}
          >
            전체 기록
          </button>
        </div>
      </div>
      {inbox.rows.length ? (
        <div>
          {inbox.rows.map((r) => (
            <Row
              key={r.request_id}
              open={() =>
                work.go({
                  page: "review",
                  pid: r.project_id,
                  id: r.request_id,
                  history: at.history,
                })
              }
            >
              <small>
                {
                  inbox.projects.find((p) => p.project_id === r.project_id)
                    ?.name
                }{" "}
                · {time(r.created_at)}
              </small>
              <span className="spread">
                <strong>{requestNames[r.kind]} 검토</strong>
                <Badge state={r.state} />
              </span>
              <span>{r.instruction}</span>
              <small>
                {short(r.request_id)} ·{" "}
                {r.state === "pending"
                  ? "기한 " + time(r.expires_at)
                  : "전달 " + label(r.delivery)}
              </small>
            </Row>
          ))}
        </div>
      ) : (
        <div className="phone-clear">
          <CircleCheck />
          <strong>
            {at.all ? "요청 기록이 없습니다" : "대기 중인 요청이 없습니다"}
          </strong>
          <small>PC에서 허용한 프로젝트의 요청만 표시합니다.</small>
        </div>
      )}
      <Pages work={work} at={at} next={inbox.next} />
      <section className="panel">
        <h2>내 프로젝트</h2>
        <ProjectList work={work} entries={inbox.projects} />
      </section>
    </>
  );
}

const names: Partial<Record<Place["page"], string>> = {
  project: "프로젝트",
  tasks: "작업",
  conversations: "대화",
  runs: "실험",
  citations: "인용",
  revisions: "코드 버전",
};
function Menus({ work, at, p, s }: Context & { p: Project; s: Snapshot }) {
  const go = (page: Place["page"]) =>
    work.go({ page, pid: p.project_id, history: at.history });
  const summary = at.page === "project";
  const show = (name: Place["page"]) => summary || at.page === name;
  const nested = { pid: p.project_id, history: at.history };
  const section = (page: Place["page"], next: number | null) =>
    summary ? (
      <button className="plain" onClick={() => go(page)}>
        {names[page]} 전체 보기
      </button>
    ) : (
      <Pages work={work} at={at} next={next} />
    );
  return (
    <>
      {summary ? (
        <div>
          <small>
            {p.branch ?? "등록한 코드"} · {short(p.project_id)}
          </small>
          <h1>{p.name}</h1>
          <p>{projectAccess(p)}</p>
        </div>
      ) : (
        <h1>{names[at.page]}</h1>
      )}
      {summary && (
        <>
          <Facts
            rows={[
              ["PC 작업자", runtime(p.worker)],
              [
                "실제 Codex",
                p.codex.model
                  ? p.codex.model + " · 남은 작업 " + p.codex.remaining + "건"
                  : "실행 허가 없음",
              ],
              ["모의 Codex", p.simulation ? "사용 가능" : "사용 불가"],
              [
                "GPU",
                p.form?.gpu
                  ? "등록됨 · 실행 전 PC에서 장치 확인"
                  : "원격 선택 불가",
              ],
            ]}
          />
          {p.worker !== "present" && (
            <p className="caution">
              새 작업을 시작하려면 PC에서 격리 검사와 작업자 상태를 확인하세요.
            </p>
          )}
          {p.state === "archived" && (
            <p>보관한 프로젝트의 읽기 전용 기록입니다.</p>
          )}
          <div className="phone-shortcuts">
            <button onClick={() => go("tasks")}>
              <MessageSquare />
              작업
            </button>
            <button onClick={() => go("runs")}>
              <FlaskConical />
              실험
            </button>
            <button onClick={() => go("citations")}>
              <BookOpen />
              인용
            </button>
            <button onClick={() => go("revisions")}>
              <CodeXml />
              코드 버전
            </button>
          </div>
        </>
      )}
      {s.revisions && <NewThread work={work} p={p} rows={s.revisions.rows} />}
      {s.revisions && <BatchEditor work={work} p={p} rows={s.revisions.rows} />}
      {show("conversations") && (
        <section className="stack">
          {summary && <h2>대화</h2>}
          {!s.conversations.rows.length && (
            <small>표시할 대화가 없습니다.</small>
          )}
          {s.conversations.rows.map((c) => (
            <Conversation
              key={c.conversation_id}
              at={at}
              work={work}
              thread={c}
            />
          ))}
          {section("conversations", s.conversations.next)}
        </section>
      )}
      {show("tasks") && (
        <section className="panel">
          {summary ? (
            <h2>최근 작업</h2>
          ) : (
            <button onClick={() => go("conversations")}>대화 보기</button>
          )}
          {!s.tasks.rows.length && <small>등록한 작업이 없습니다.</small>}
          {s.tasks.rows.map((t) => (
            <Row
              key={t.task_id}
              open={() => work.go({ ...nested, page: "task", id: t.task_id })}
            >
              <small>
                {time(t.created_at)} · {short(t.task_id)}
              </small>
              <strong>{t.instruction}</strong> <Badge state={t.state} />
            </Row>
          ))}
          {section("tasks", s.tasks.next)}
        </section>
      )}
      {show("runs") && (
        <section className="panel">
          {summary && <h2>실험</h2>}
          {!s.runs.rows.some((r) => r.run_id !== at.id) && (
            <small>표시할 실행이 없습니다.</small>
          )}
          {at.id && (
            <>
              <h2>비교할 기준 선택</h2>
              <small>
                대상 실행 {short(at.id)}과 비교합니다. 저장된 기준은 유지됩니다.
              </small>
              <button
                onClick={() => work.go({ ...nested, page: "run", id: at.id })}
              >
                대상 실행으로 돌아가기
              </button>
            </>
          )}
          {!summary && !at.id && p.can_submit && (
            <button onClick={() => go("revisions")}>
              코드 버전에서 실험 만들기
            </button>
          )}
          <div>
            {s.runs.rows.map((r) => (
              <RunRow key={r.run_id} r={r} at={at} work={work} />
            ))}
          </div>
          {section("runs", s.runs.next)}
        </section>
      )}
      {show("citations") && (
        <section className="panel">
          {summary && <h2>논문 인용</h2>}
          {!s.citations.rows.length && <small>연결한 인용이 없습니다.</small>}
          {s.citations.rows.map((c) => (
            <Row
              key={c.citation_id}
              open={() =>
                work.go({ ...nested, page: "citation", id: c.citation_id })
              }
            >
              <strong>{c.title}</strong>
              <small>
                {c.label || short(c.edition_id)} · {locationText(c.location)}
              </small>
            </Row>
          ))}
          {section("citations", s.citations.next)}
        </section>
      )}
      {show("revisions") && (
        <section className="panel">
          {summary && <h2>코드 버전</h2>}
          {!s.revisions.rows.length && (
            <small>PC에서 첫 코드 사본을 등록하세요.</small>
          )}
          {s.revisions.rows.map((r) => (
            <Row
              key={r.revision_id}
              open={() =>
                work.go({ ...nested, page: "code", id: r.revision_id })
              }
            >
              <strong>
                {short(r.commit_id ?? r.revision_id)} · {time(r.created_at)}
              </strong>
              <small>논문 근거 보기 · 사본 {short(r.content_hash)}</small>
            </Row>
          ))}
          {section("revisions", s.revisions.next)}
        </section>
      )}
    </>
  );
}

function Body({ work, data }: { work: Work; data: Loaded }) {
  const { detail: d, project: p, at } = data;
  const ctx = { work, at };
  if (at.page === "device") return <DevicePanel work={work} me={data.me} />;
  if (at.page === "projects")
    return (
      <>
        <h1>프로젝트</h1>
        <label className="phone-choice">
          <input
            type="checkbox"
            checked={!!at.history}
            onChange={(e) => work.go({ ...at, history: e.target.checked })}
          />
          보관한 프로젝트 포함
        </label>
        <ProjectList work={work} entries={data.inbox.projects} />
      </>
    );
  if (!p || !d) return <Received work={work} data={data} />;
  switch (d.kind) {
    case "summary":
      return <Menus {...ctx} p={p} s={d.snapshot} />;
    case "review":
      if (at.page === "notice")
        return (
          <>
            <h1>알림에서 연 요청</h1>
            <Facts
              rows={[
                ["프로젝트", p.name],
                ["대상", requestNames[d.review.kind]],
                ["요청", <ID value={d.review.request_id} />],
                ["상태", <Badge state={d.review.state} />],
                ["전달", label(d.review.delivery)],
              ]}
            />
            <button
              className="primary"
              onClick={() => work.go({ ...at, page: "review" })}
            >
              받은함에서 검토
            </button>
          </>
        );
      return <ReviewPanel {...ctx} row={d.review} />;
    case "task":
      return <TaskPanel {...ctx} row={d.task} />;
    case "citation":
      return <CitationPanel {...ctx} row={d.citation} project={p} />;
    case "code":
      return <CodePanel {...ctx} code={d.code} />;
    case "compare":
      return <ComparePanel {...ctx} pair={d.pair} />;
    case "run":
      return <RunPanel {...ctx} row={d.run} p={p} />;
    case "log":
      return <Logs {...ctx} log={d.log} />;
  }
}

function Outcome({ r }: { r: Receipt }) {
  return (
    <div className="phone-feedback" role="status">
      <CheckCircle2 />
      <div>
        {r.kind === "restricted"
          ? "기록은 있으나 현재 권한으로는 내용을 볼 수 없습니다."
          : r.operation === "closed"
            ? "미접수 작업을 닫았습니다."
            : "PC 기록 확인 · " + label(r.state)}
        <small>
          조작 {short(r.op_id)}
          {r.kind === "request"
            ? " · 전달과 실행 결과는 아래 기록에서 확인하세요."
            : ""}
        </small>
      </div>
    </div>
  );
}

export function Desk({ work }: { work: Work }) {
  const { data, pending, missing, issue, feedback, busy } =
    useSyncExternalStore(work.subscribe, work.current);
  const at = data?.at;
  const top =
    at?.page === "device"
      ? "device"
      : at?.page === "inbox"
        ? "inbox"
        : "projects";
  return (
    <div className="phone-desk" aria-busy={busy}>
      <div className="phone-head">
        <span className="brand">
          <Mark />
          AIRM
        </span>
        <small>
          <LockKeyhole />
          {data ? "PC 연결됨" : "연결 확인 중"}
        </small>
        {!pending && (
          <button
            className="plain"
            disabled={busy}
            onClick={work.refresh}
            aria-label="최신 상태 조회"
          >
            {data && <time>{clock(data.updated)}</time>}
            <RefreshCw />
          </button>
        )}
      </div>
      <main className="phone-body surface" key={JSON.stringify(at)}>
        {issue && (
          <p role="alert" className="caution">
            {issue}
          </p>
        )}
        {missing ? (
          <section className="stack">
            <h1>접수 여부 확인</h1>
            <p>
              아직 PC에 접수 기록이 없습니다. 원래 조작을 닫으면 늦게 도착한
              제출이 차단됩니다. 먼저 기록된 경우 그 결과를 조회합니다.
            </p>
            <ID name="원래 조작" value={missing} />
            <button
              className="primary"
              onClick={work.closeMissing}
              disabled={busy}
            >
              미접수 작업 닫기
            </button>
            <button onClick={work.refresh} disabled={busy}>
              처리 기록 다시 조회
            </button>
          </section>
        ) : pending ? (
          <Confirmation work={work} pending={pending} />
        ) : data ? (
          <>
            {data.project && (
              <button
                className="plain phone-back"
                onClick={() =>
                  work.go(
                    at?.page === "project"
                      ? { page: "projects", history: at.history }
                      : {
                          page: "project",
                          pid: data.project?.project_id,
                          history: at?.history,
                        },
                  )
                }
              >
                <ArrowLeft />
                {at?.page === "project" ? "프로젝트 목록" : data.project.name}
              </button>
            )}
            {feedback && <Outcome r={feedback} />}
            <Body work={work} data={data} />
          </>
        ) : busy ? (
          <p role="status">PC에서 최신 상태를 확인하고 있습니다.</p>
        ) : (
          <button onClick={work.refresh}>받은함 다시 조회</button>
        )}
      </main>
      {!pending && !missing && data && (
        <nav className="phone-nav" aria-label="홈 앱">
          {(["inbox", "projects", "device"] as const).map((page, i) => {
            const Icon = [Inbox, Folder, Smartphone][i];
            return (
              <button
                key={page}
                onClick={() => work.go({ page })}
                aria-current={top === page ? "page" : undefined}
              >
                <Icon />
                {["받은함", "프로젝트", "내 기기"][i]}
              </button>
            );
          })}
        </nav>
      )}
    </div>
  );
}
