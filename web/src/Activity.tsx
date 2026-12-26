import { useMemo } from "react";
import {
  ArrowRight,
  ChevronRight,
  CircleAlert,
  Clock3,
  FilePenLine,
  FlaskConical,
  Inbox,
  MessagesSquare,
  ListChecks,
} from "lucide-react";
import type { Workspace, Run, Comparison } from "./types";
import { Badge, label, moment, requestNames, short, time } from "./ui";
import { signed } from "./conditions";
import {
  comparisonReason,
  metricName,
  reading,
  reasonText,
  source,
  useComparisons,
} from "./comparison";

function Result({ c }: { c: Comparison }) {
  const { base, target, direction, delta } = c;
  const e = base.evaluation;
  return (
    <span className="result-preview">
      {delta === null || !base.metrics || !target.metrics ? (
        <strong>비교 불가 · {comparisonReason(c)}</strong>
      ) : (
        <strong>
          {metricName(e)}
          <span className="numbers">
            {reading(base.metrics.value)} <ArrowRight />{" "}
            {reading(target.metrics.value)}
          </span>
          <b className={direction ?? ""}>
            {signed(delta)}
            {e.unit !== c.unit ? " " + c.unit : ""}{" "}
            {direction && label(direction)}
          </b>
        </strong>
      )}
      <small>
        기준 {base.name} <ArrowRight /> {target.name} · {e.unit} ·{" "}
        {source(e.source)}
      </small>
    </span>
  );
}

export function Activity({ w }: { w: Workspace }) {
  const { snap: s } = w;
  const pending = s.requests
    .filter((r) => r.state === "pending")
    .sort((a, b) => a.expires_at - b.expires_at);
  const request = pending[0];
  const pendingTasks = new Set(pending.map((r) => r.task_id));
  const projects = new Map(s.projects.map((p) => [p.project_id, p]));
  const history = (id: string) => projects.get(id)?.state === "archived";
  const name = (id: string) => projects.get(id)?.name ?? short(id);
  const now = w.me.server_time;
  const queue = s.batches.flatMap((b) => b.runs);
  const issues = queue.filter((r) =>
    ["failed", "interrupted", "skipped"].includes(r.state),
  );
  const issue = issues.find((r) => r.state === "failed") ?? issues[0];
  const similar = issues.filter(
    (r) => r.state === issue?.state && r.project_id === issue.project_id,
  ).length;
  const running = queue.find((r) =>
    ["running", "starting", "finalizing", "unknown"].includes(r.state),
  );
  const waiting = new Map<
    string,
    { queued: number; held: number; first: Run }
  >();
  for (const r of queue) {
    if (r.state !== "queued" && r.state !== "held") continue;
    const group = waiting.get(r.project_id) ?? { queued: 0, held: 0, first: r };
    group[r.state]++;
    waiting.set(r.project_id, group);
  }
  const candidates = useMemo(() => {
    const rows = s.batches
      .flatMap((b) => b.runs)
      .filter((r) => r.gpu_attempt?.purpose !== "probe");
    const lookup = new Map(rows.map((r) => [r.run_id, r]));
    return rows.flatMap((target) => {
      const base = target.baseline_id && lookup.get(target.baseline_id);
      return base &&
        base !== target &&
        base.project_id === target.project_id &&
        base.state === "succeeded" &&
        target.state === "succeeded"
        ? [{ base, target }]
        : [];
    });
  }, [s.batches]);
  const pairs = useMemo(() => candidates.slice(0, 8), [candidates]);
  const results = useComparisons(w, pairs);
  const choices = pairs.map((p) => results.get(p.target.run_id));
  const settled = choices.every((c) => c !== undefined);
  const preview =
    choices.find(
      (c, i) =>
        c?.direction === "improved" &&
        choices.slice(0, i).every((x) => x !== undefined),
    ) ??
    (settled
      ? (choices.find((c) => c && c.delta !== null) ?? choices.find(Boolean))
      : undefined);
  const run = (r: Run) =>
    w.go({
      page: "experiments",
      project: r.project_id,
      id: r.run_id,
      history: history(r.project_id),
    });
  const target = preview?.target ?? pairs[0]?.target;
  const entries = [
    ...s.tasks
      .filter((t) => !pendingTasks.has(t.task_id))
      .map((t) => ({
        key: t.task_id,
        project: t.project_id,
        title: t.instruction,
        status: t.state,
        at: t.ended_at ?? t.created_at,
        task: true,
        detail: "",
      })),
    ...s.batches.map((b) => ({
      key: b.batch_id,
      project: b.project_id,
      title: b.title,
      status: b.state,
      at: b.runs.reduce(
        (latest, r) =>
          Math.max(latest, r.ended_at ?? r.started_at ?? r.created_at),
        b.created_at,
      ),
      task: false,
      detail:
        b.runs[0]?.gpu_attempt?.purpose === "probe"
          ? "사전 시험 · 성능 비교 제외"
          : b.runs.length + "개 조건",
    })),
  ]
    .sort((a, b) => b.at - a.at)
    .slice(0, 7);
  const activeTasks = s.tasks.filter((t) =>
    ["queued", "starting", "running", "interrupting"].includes(t.state),
  ).length;
  const showRuns = !!(issue || running || target || waiting.size);
  const hasActivity = pending.length || entries.length;
  if (!hasActivity)
    return (
      <p className="quiet">
        새 요청이나 실행 기록이 없습니다.{" "}
        {s.project
          ? "작업이나 실험을 시작하면 여기에 표시됩니다."
          : "프로젝트를 선택해 작업이나 실험을 시작하세요."}
      </p>
    );
  return (
    <>
      <section className="priorities">
        <div className="spread">
          <h2>
            응답 대기 <span className="total">{pending.length}</span>
          </h2>
          <button
            className="plain jump"
            onClick={() =>
              w.go({
                page: "inbox",
                project: w.route.project,
                history: w.route.history,
              })
            }
          >
            받은함 <ChevronRight />
          </button>
        </div>
        {request ? (
          <button
            className="focus-request"
            id={"request-" + request.request_id}
            onClick={() =>
              w.go({
                page: "inbox",
                project: request.project_id,
                id: request.request_id,
                history: history(request.project_id),
              })
            }
          >
            <span className="request-kind">
              {request.kind === "file" ? <FilePenLine /> : <Inbox />}
              {requestNames[request.kind] || "요청"}
              <span>·</span>
              {name(request.project_id)}
            </span>
            <strong>{request.instruction}</strong>
            <span className="deadline" title={time(request.expires_at)}>
              <Clock3 />
              {moment(request.expires_at, now)}{" "}
              {request.expires_at > now ? "만료" : "기한 지남"}
            </span>
            <span className="cta">
              검토 <ChevronRight />
            </span>
          </button>
        ) : (
          <p className="quiet">지금 응답할 요청이 없습니다.</p>
        )}
        {pending.slice(1, 3).map((r) => (
          <button
            key={r.request_id}
            id={"request-" + r.request_id}
            className="additional"
            onClick={() =>
              w.go({
                page: "inbox",
                project: r.project_id,
                id: r.request_id,
                history: history(r.project_id),
              })
            }
          >
            <span>{moment(r.expires_at, now)} 만료</span>
            <strong>{r.instruction}</strong>
            <small>
              {name(r.project_id)} · {requestNames[r.kind]}
            </small>
            <ChevronRight />
          </button>
        ))}
        {pending.length > 3 && (
          <button
            className="plain jump"
            onClick={() =>
              w.go({
                page: "inbox",
                project: w.route.project,
                history: w.route.history,
              })
            }
          >
            나머지 {pending.length - 3}건 확인 <ArrowRight />
          </button>
        )}
      </section>
      {showRuns && (
        <section className="observations">
          <div className="spread">
            <h2>실험 결과</h2>
            <button
              className="plain jump"
              onClick={() =>
                w.go({
                  page: "experiments",
                  project:
                    w.route.project ??
                    (issue || target || running)?.project_id ??
                    waiting.values().next().value?.first.project_id,
                  history: w.route.history,
                })
              }
            >
              실험 보기 <ChevronRight />
            </button>
          </div>
          {(issue || target) && (
            <div className="findings">
              {issue && (
                <button
                  className="finding issue"
                  id={"issue-" + issue.run_id}
                  onClick={() => run(issue)}
                >
                  <CircleAlert />
                  <span>
                    <strong>
                      {issue.name} <b>{label(issue.state)}</b>
                    </strong>
                    <small>
                      {name(issue.project_id)} ·{" "}
                      {issue.reason
                        ? reasonText(issue.reason)
                        : "실행 기록 확인"}
                      {similar > 1
                        ? " · 이 프로젝트 " +
                          label(issue.state) +
                          " 총 " +
                          similar +
                          "건"
                        : ""}
                    </small>
                  </span>
                  <ChevronRight />
                </button>
              )}
              {target && (
                <button
                  className="finding"
                  id={"reading-" + target.run_id}
                  disabled={!preview && !settled}
                  onClick={() => run(target)}
                >
                  <FlaskConical />
                  <span>
                    {preview ? (
                      <Result c={preview} />
                    ) : (
                      <strong>
                        {results.size < pairs.length
                          ? "비교값 조회 중…"
                          : "비교값을 가져오지 못했습니다. 상세에서 다시 확인하세요."}
                      </strong>
                    )}
                    <small>
                      {!s.project && name(target.project_id)}
                      {candidates.length > pairs.length &&
                        " · 최근 묶음에서 " + pairs.length + "쌍 조회"}
                    </small>
                  </span>
                  <ChevronRight />
                </button>
              )}
            </div>
          )}
          {running && (
            <button
              id={"current-" + running.run_id}
              className="additional"
              onClick={() => run(running)}
            >
              <ListChecks />
              <span>
                <strong>
                  {running.name} · {running.device.toUpperCase()}
                </strong>
                <small>
                  {name(running.project_id)}
                  {running.reason && " · " + reasonText(running.reason)}
                </small>
              </span>
              <Badge state={running.state} />
              <ChevronRight />
            </button>
          )}
          {[...waiting].map(([project, group]) => (
            <button
              key={project}
              className="additional"
              id={"waiting-" + project}
              data-destination={"batch-" + group.first.batch_id}
              onClick={() =>
                w.go({
                  page: "experiments",
                  project,
                  history: history(project),
                })
              }
            >
              <Clock3 />
              <span>
                <strong>{name(project)}</strong>
                {group.first.reason && (
                  <small>{reasonText(group.first.reason)}</small>
                )}
              </span>
              <span>
                {[
                  group.queued && "대기 " + group.queued + "건",
                  group.held && "보류 " + group.held + "건",
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
              <ChevronRight />
            </button>
          ))}
        </section>
      )}
      {entries.length > 0 && (
        <section className="recent">
          <div className="spread">
            <h2>최근 변경</h2>
            <small>진행 중인 작업 {activeTasks}건</small>
          </div>
          {entries.map((row) => (
            <button
              className="activity-link"
              key={row.key}
              id={"activity-" + row.key}
              data-destination={row.task ? undefined : "batch-" + row.key}
              onClick={() =>
                w.go({
                  page: row.task ? "tasks" : "experiments",
                  project: row.project,
                  id: row.task ? row.key : undefined,
                  history: history(row.project),
                })
              }
            >
              <time title={time(row.at)}>{moment(row.at, now)}</time>
              {row.task ? <MessagesSquare /> : <FlaskConical />}
              <strong>{row.title}</strong>
              <small>
                {!s.project ? name(row.project) : short(row.key)}{" "}
                {row.detail && " · " + row.detail}
              </small>
              <Badge state={row.status} />
              <ChevronRight />
            </button>
          ))}
        </section>
      )}
    </>
  );
}
