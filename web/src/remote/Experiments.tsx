import { useState } from "react";
import { ChevronLeft, ChevronRight, Plus, RotateCcw, X } from "lucide-react";
import type { Comparison, Condition, Log, Read, Run } from "../types";
import { metricName, reading, reasonText, source } from "../comparison";
import { Badge, ID, label, short, time } from "../ui";
import { Facts, field, RevisionField, Row, type Context } from "./shared";
import type { Project, Revision, RunView, Work } from "./work";

function conditions(form: HTMLFormElement, p: Project, count: number) {
  const spec = p.form!;
  const values = new FormData(form);
  const read = (k: string) => String(values.get(k) ?? "").trim();
  return Array.from({ length: count }, (_, i): Condition => {
    const seed = read("seed" + i);
    const params = Object.fromEntries(
      Object.entries(spec.parameters).map(([k, options], index) => [
        k,
        options[Number(read("value" + i + "-" + index))],
      ]),
    );
    const baseline = read("base" + i);
    return {
      name: read("name" + i),
      revision_id: read("revision"),
      form_version: 1,
      parameters: { ...params, ...spec.defaults },
      seed:
        spec.research &&
        (!Number.isSafeInteger(Number(seed)) || String(Number(seed)) !== seed)
          ? seed
          : Number(seed),
      baseline: baseline ? Number(baseline) : null,
      depends_on: Number(read("dependency" + i)) || null,
      device: read("device" + i) === "gpu" ? "gpu" : "cpu",
      hypothesis: null,
    };
  });
}

export function BatchEditor({
  work,
  p,
  rows,
}: {
  work: Work;
  p: Project;
  rows: Revision[];
}) {
  const [count, setCount] = useState(1);
  const form = p.form;
  if (!p.can_submit || !form || !rows.length) return null;
  return (
    <details className="phone-form">
      <summary>
        <Plus />
        실험 묶음 만들기
      </summary>
      <form
        className="stack"
        onSubmit={(e) => {
          e.preventDefault();
          const node = e.currentTarget;
          const title = field(node, "title");
          if (title)
            work.write("batch.create", {
              project_id: p.project_id,
              version: p.version,
              title,
              scope_hash: p.scope_hash,
              conditions: conditions(node, p, count),
            });
        }}
      >
        <label>
          묶음 이름
          <input name="title" maxLength={100} required autoComplete="off" />
        </label>
        <RevisionField rows={rows} />
        <small>
          {form.entry} · {form.dataset} · {form.split} ·{" "}
          {form.evaluation.metric} ({form.evaluation.unit})
        </small>
        {Object.keys(form.defaults).length > 0 && (
          <small>고정값 {JSON.stringify(form.defaults)}</small>
        )}
        {Array.from({ length: count }, (_, i) => (
          <fieldset key={i} className="stack">
            <legend>조건 {i + 1}</legend>
            <label>
              조건 이름
              <input
                name={"name" + i}
                aria-label={"조건 " + (i + 1) + " 이름"}
                defaultValue={"조건 " + (i + 1)}
                required
                maxLength={100}
              />
            </label>
            <div className="fields">
              <label>
                시드
                <input
                  name={"seed" + i}
                  aria-label={"조건 " + (i + 1) + " 시드"}
                  inputMode="numeric"
                  pattern={form.research ? "-?[0-9]+" : "[0-9]+"}
                  defaultValue={form.seed}
                  readOnly={!!form.training}
                  required
                />
              </label>
              <label>
                장치
                <select
                  name={"device" + i}
                  aria-label={"조건 " + (i + 1) + " 장치"}
                >
                  <option value="cpu">CPU</option>
                  {form.gpu && <option value="gpu">PC 지정 GPU</option>}
                </select>
              </label>
            </div>
            {Object.entries(form.parameters).map(([k, options], j) => (
              <label key={k}>
                {k}
                <select
                  name={"value" + i + "-" + j}
                  aria-label={"조건 " + (i + 1) + " " + k}
                  defaultValue={i % options.length}
                >
                  {options.map((v, n) => (
                    <option key={n} value={n}>
                      {String(v)}
                    </option>
                  ))}
                </select>
              </label>
            ))}
            <label>
              비교 기준
              <select name={"base" + i} defaultValue="1">
                <option value="">선택 안 함</option>
                {Array.from({ length: count }, (_, j) => (
                  <option key={j} value={j + 1}>
                    조건 {j + 1}
                  </option>
                ))}
              </select>
            </label>
            {i > 0 && (
              <label>
                선행 조건
                <select name={"dependency" + i}>
                  <option value="">독립 실행</option>
                  {Array.from({ length: i }, (_, j) => (
                    <option key={j} value={j + 1}>
                      조건 {j + 1} 성공 후
                    </option>
                  ))}
                </select>
              </label>
            )}
          </fieldset>
        ))}
        <div className="actions">
          <button
            type="button"
            disabled={!form.research && count >= 100}
            onClick={() => setCount(count + 1)}
          >
            <Plus />
            조건 추가
          </button>
          {count > 1 && (
            <button type="button" onClick={() => setCount(count - 1)}>
              마지막 조건 삭제
            </button>
          )}
        </div>
        <button className="primary">실행 {count}건 검토</button>
      </form>
    </details>
  );
}

function value(run: Run) {
  if (!run.metrics || run.collection !== "valid") return "결측";
  return reading(run.metrics.value) + (run.partial ? " (부분 결과)" : "");
}
export function RunRow({ work, at, r }: Context & { r: Run }) {
  const comparing = at.page === "runs" && at.id;
  if (comparing && r.run_id === at.id) return null;
  return (
    <Row
      open={() =>
        work.go(
          comparing
            ? {
                page: "compare",
                pid: r.project_id,
                id: at.id,
                history: at.history,
                baseline: r.run_id,
                metric: r.evaluation.metric,
              }
            : {
                page: "run",
                pid: r.project_id,
                id: r.run_id,
                history: at.history,
              },
        )
      }
    >
      <small>
        묶음 {short(r.batch_id)} · {r.position}번 · {r.device.toUpperCase()}
      </small>
      <strong>{r.name}</strong> <Badge state={r.state} />
      <span className="spread">
        <span>
          {metricName(r.evaluation)} · {value(r)}
        </span>
        <small>{short(r.run_id)}</small>
      </span>
    </Row>
  );
}
function Evaluation({ run: r }: { run: Run }) {
  const e = r.evaluation;
  return (
    <Facts
      rows={[
        ["평가 대상", e.dataset + " · " + e.split],
        ["지표", e.metric + " · " + e.definition + " (" + e.unit + ")"],
        [
          "집계",
          e.aggregation + " · " + e.interval + " · 분모 " + e.denominator,
        ],
        [
          "개선 방향",
          e.direction === "lower" ? "낮을수록 개선" : "높을수록 개선",
        ],
        ["출처", source(e.source)],
      ]}
    />
  );
}
export function RunPanel({
  work,
  at,
  row: r,
  p,
}: Context & { row: RunView; p: Project }) {
  const owner = {
    project_id: r.project_id,
    run_id: r.run_id,
    version: r.version,
  };
  const base = r.baseline_id;
  return (
    <>
      <div>
        <small>
          실험 {short(r.batch_id)} · 조건 {r.position}
        </small>
        <div className="spread">
          <h1>{r.name}</h1>
          <Badge state={r.state} />
        </div>
      </div>
      <div className="measure">
        <small>
          {metricName(r.evaluation)} · {source(r.evaluation.source)}
        </small>
        <strong>{value(r)}</strong> {r.evaluation.unit}
      </div>
      {base && base !== r.run_id && (
        <button
          className="primary"
          onClick={() =>
            work.go({
              page: "compare",
              pid: r.project_id,
              id: r.run_id,
              history: at.history,
              metric: r.evaluation.metric,
              baseline: base,
            })
          }
        >
          기준과 비교
        </button>
      )}
      <button
        onClick={() =>
          work.go({
            page: "runs",
            pid: r.project_id,
            id: r.run_id,
            history: at.history,
          })
        }
      >
        비교할 기준 선택
      </button>
      <Facts
        rows={[
          ["실행 ID", <ID value={r.run_id} />],
          ["장치", r.device.toUpperCase()],
          ["조건", JSON.stringify(r.parameters)],
          ["시드", String(r.seed)],
          ["시작", time(r.started_at)],
          ["종료", time(r.ended_at)],
          ["종료 코드", r.exit_code],
          ["지표 수집", r.collection ? label(r.collection) : "미확인"],
          [
            "사유",
            r.reason
              ? reasonText(r.reason)
              : r.collection_reason
                ? reasonText(r.collection_reason)
                : null,
          ],
          ["코드", <ID value={r.revision_id} />],
          ["기준 실행", short(base)],
          ["재시도 원본", short(r.retry_of)],
          ["선행 실행", short(r.dependency_id)],
        ]}
      />
      <Evaluation run={r} />
      {r.plan && (
        <details>
          <summary>실행 계획</summary>
          <code>{r.plan.cwd}</code>
          <pre>{JSON.stringify(r.plan.argv, null, 2)}</pre>
          <small>
            필수 산출물 · {r.plan.required_outputs.join(", ") || "없음"}
          </small>
        </details>
      )}
      <div className="actions">
        {p.permissions.logs && (
          <button
            onClick={() =>
              work.go({ page: "log", pid: r.project_id, id: r.run_id })
            }
          >
            상세 로그
          </button>
        )}
        {r.can_retry && (
          <button
            onClick={() =>
              work.write("run.retry", {
                ...owner,
                project_version: r.project_version,
                plan_hash: r.plan_hash,
              })
            }
          >
            <RotateCcw />
            재실행 검토
          </button>
        )}
        {r.can_cancel && (
          <button
            className="danger"
            onClick={() => work.write("run.cancel", owner)}
          >
            <X />이 실행만 취소
          </button>
        )}
      </div>
      {r.evidence.map((e) => (
        <Row
          key={e.application_id}
          open={() =>
            work.go({
              page: "citation",
              id: e.citation_id,
              pid: r.project_id,
              history: at.history,
            })
          }
        >
          <strong>인용 근거 · {e.path}</strong>
          <small>{e.observation}</small>
          <small>{e.limitations}</small>
        </Row>
      ))}
    </>
  );
}

type Pair = Omit<Comparison, keyof Read> & { private_changes: string[] };
function why(pair: Pair) {
  if (pair.reason === "missing_or_invalid")
    return "지표가 없거나 수집에 실패했습니다.";
  if (pair.reason === "different_evaluation")
    return "평가 조건이 다릅니다. " + pair.incompatible.join(", ");
  if (pair.reason === "partial")
    return "부분 결과로는 개선을 판단하지 않습니다.";
  return "차이를 계산할 수 없습니다.";
}
export function ComparePanel({ work, at, pair }: Context & { pair: Pair }) {
  const rows = [pair.base, pair.target];
  return (
    <>
      <div>
        <small>대상 − 기준</small>
        <h1>조건별 비교</h1>
      </div>
      <div className="phone-pair">
        {rows.map((r, i) => (
          <button
            key={i}
            onClick={() =>
              work.go({
                page: "run",
                pid: r.project_id,
                id: r.run_id,
                history: at.history,
              })
            }
          >
            <small>
              {i ? "대상" : "기준"} · {short(r.run_id)}
            </small>
            <span>{r.name}</span>
            <strong>{value(r)}</strong>
            <small>
              {r.evaluation.unit} · {source(r.evaluation.source)}
            </small>
          </button>
        ))}
      </div>
      {pair.delta === null ? (
        <p className="caution">{why(pair)}</p>
      ) : (
        <div className="measure">
          <strong>
            {pair.delta > 0 ? "+" : ""}
            {reading(pair.delta)}
          </strong>{" "}
          {pair.unit}
          <span>
            {" "}
            ·{" "}
            {pair.direction === "improved"
              ? "개선"
              : pair.direction === "worse"
                ? "악화"
                : "동일"}
          </span>
        </div>
      )}
      <p>
        가설 ·{" "}
        {pair.hypothesis === "supported"
          ? "지지"
          : pair.hypothesis === "unjudged"
            ? "미판정"
            : "지지하지 않음"}
      </p>
      <h2>달라진 조건</h2>
      {pair.private_changes.map((name) => (
        <p key={name}>
          {name === "research.arguments" ? "실행 인자" : "장치 공유 앱"} 변경 ·
          PC에서 상세 확인
        </p>
      ))}
      {Object.keys(pair.changed).length ? (
        <Facts
          rows={Object.entries(pair.changed).map(([k, v]) => [
            k.replace(/^parameters\./, ""),
            v.map((x) => JSON.stringify(x)).join(" → "),
          ])}
        />
      ) : (
        !pair.private_changes.length && <small>기록된 조건이 같습니다.</small>
      )}
      {rows.map((r, i) => (
        <section key={i} className="panel">
          <h3>
            {i ? "대상" : "기준"} · {r.name}
          </h3>
          <Evaluation run={r} />
          <Facts
            rows={[
              ["실행", <ID value={r.run_id} />],
              ["종료 코드", r.exit_code],
              ["지표 수집", label(r.collection ?? "미확인")],
            ]}
          />
        </section>
      ))}
    </>
  );
}

export function Logs({
  work,
  at,
  log,
}: Context & { log: Omit<Log, keyof Read> }) {
  return (
    <>
      <h1>상세 로그</h1>
      <div className="actions">
        {(["stdout", "stderr"] as const).map((stream) => (
          <button
            key={stream}
            aria-pressed={stream === log.stream}
            onClick={() => work.go({ ...at, stream, offset: undefined })}
          >
            {stream === "stdout" ? "표준 출력" : "오류 출력"}
          </button>
        ))}
      </div>
      <small>허용된 숫자 진행 기록만 표시합니다. 나머지 행은 가립니다.</small>
      <pre className="console" tabIndex={0}>
        {log.missing ? "기록 없음" : log.text || "표시할 행 없음"}
      </pre>
      {!log.missing && (
        <div className="spread">
          <button
            disabled={!log.offset}
            onClick={() =>
              work.go({ ...at, offset: Math.max(0, log.offset - 8192) })
            }
          >
            <ChevronLeft />
            이전
          </button>
          <small>
            {log.offset}–{log.next} / {log.size} B
          </small>
          <button
            disabled={log.next >= log.size}
            onClick={() => work.go({ ...at, offset: log.next })}
          >
            다음
            <ChevronRight />
          </button>
        </div>
      )}
    </>
  );
}
