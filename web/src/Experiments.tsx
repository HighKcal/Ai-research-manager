import { Backlinks } from "./Papers";
import { useMemo, useState } from "react";
import {
  ArrowRight,
  ChevronRight,
  Download,
  FlaskConical,
  Plus,
  RotateCcw,
} from "lucide-react";
import { BatchEditor } from "./BatchEditor";
import { Training } from "./Training";
import { GpuObservation, PressureInfo } from "./GpuObservation";
import { ProfileManager, ChoiceRecord, ControlDifferences } from "./GpuAdvisor";
import { grade, isProbe, type GPUPlan } from "./gpu";
import { GpuPlans, purposeName } from "./GpuPlans";
import {
  gpuStart,
  gpuWarning,
  limits,
  literalText,
  resourceSummary,
  runVram,
  sharingText,
  signed,
} from "./conditions";
import type { Batch, Run, Workspace, Log, Comparison } from "./types";
import {
  Back,
  Badge,
  Diagnostic,
  Empty,
  ID,
  label,
  short,
  time,
  Title,
} from "./ui";

import {
  type Readings,
  comparisonReason,
  metricName,
  reading,
  reasonText,
  source,
  useComparisons,
} from "./comparison";
function metric(r: Run) {
  if (!r.metrics) return r.collection ? label(r.collection) : "—";
  return reading(r.metrics.value);
}
const scope = (w: Workspace) =>
  "project_id=" + w.route.project + "&history=" + !!w.route.history;
function description(r: Run) {
  return r.name + " · " + short(r.run_id);
}

function shown(v: unknown) {
  return v == null
    ? "없음"
    : typeof v === "object"
      ? literalText(v)
      : String(v);
}
const settingsNames: Record<string, string> = {
  "research.arguments": "인자",
  "research.sharing": "GPU 배정",
  "research.exclusive": "엄격한 단독 실행",
  "research.timeout_s": "시간 한도 (초)",
  "research.memory_limit_mib": "RAM 한도 (MiB)",
  "research.vram_limit_mib": "VRAM 한도 (MiB)",
  "research.min_vram_mib": "여유 VRAM (MiB)",
};
function difference(c: Comparison) {
  return Object.entries(c.changed).map(([key, [before, after]]) => {
    const k =
      key === "seed"
        ? "시드"
        : key === "device"
          ? "장치"
          : key === "revision_id"
            ? "코드 버전"
            : (settingsNames[key] ?? key.replace(/^parameters\./, ""));
    const format = key.startsWith("parameters.") ? literalText : shown;
    return (
      <span className="change" key={key}>
        <code>{k}</code> <span>{format(before)}</span>
        <ArrowRight aria-label="에서" />
        <span>{format(after)}</span>
      </span>
    );
  });
}

function RowDelta({
  base,
  r,
  c,
}: {
  base?: Run;
  r: Run;
  c: Comparison | null | undefined;
}) {
  if (!base) return <>기준 없음</>;
  if (base.run_id === r.run_id)
    return <strong className="reference">기준</strong>;
  if (r.state !== "succeeded" || base.state !== "succeeded") {
    return (
      <>{r.partial || base.partial ? "부분값 · 비교 불가" : "정상 종료 필요"}</>
    );
  }
  if (c === null) return <>조회 실패 · 상세 확인</>;
  if (!c) return <>상세에서 비교</>;
  if (c.delta === null) return <>{comparisonReason(c)}</>;
  return (
    <>
      <b className={c.direction ?? ""}>
        {signed(c.delta)} {c.unit}
      </b>
      <small className={c.direction ?? ""}>
        {c.direction && label(c.direction)}
        {c.comparability && " · " + grade(c.comparability)}
      </small>
    </>
  );
}

function Results({
  b,
  w,
  lookup,
  readings,
}: {
  b: Batch;
  w: Workspace;
  lookup: Map<string, Run>;
  readings: Readings;
}) {
  const filter = w.runFilters[b.batch_id] ?? "all";
  const rows = b.runs.filter((r) => filter === "all" || r.state === filter);
  return (
    <section className="batch" id={"batch-" + b.batch_id} tabIndex={-1}>
      <div className="spread">
        <div>
          <h3>{b.title}</h3>
          <small>
            {time(b.created_at)} · {b.runs.length}건
          </small>
        </div>
        <ID value={b.batch_id} name="묶음" />
      </div>
      <div className="spread filters">
        <div className="actions">
          {Object.entries(b.counts).map(([state, n]) => (
            <span key={state}>
              <Badge state={state} /> {n}
            </span>
          ))}
        </div>
        <select
          className="fit"
          aria-label="실행 상태 필터"
          value={filter}
          onChange={(e) => w.filterRuns(b.batch_id, e.target.value)}
        >
          <option value="all">모든 상태</option>
          {[
            ...new Set([
              ...Object.keys(b.counts),
              ...(filter === "all" ? [] : [filter]),
            ]),
          ].map((x) => (
            <option value={x} key={x}>
              {label(x)}
            </option>
          ))}
        </select>
      </div>
      <div className="runs">
        <div className="run-head">
          <span>조건 / 실행</span>
          <span>장치 · 시드</span>
          <span>프로세스</span>
          <span>지표 수집</span>
          <span>기준 값</span>
          <span>대상 값</span>
          <span>차이</span>
        </div>
        {!rows.length && <p>해당 상태의 실행이 없습니다.</p>}
        {rows.map((r) => {
          const base = isProbe(r)
            ? undefined
            : lookup.get(w.route.baseline || r.baseline_id || "");
          const c = readings.get(r.run_id);
          return (
            <button
              id={"run-" + r.run_id}
              key={r.run_id}
              className={"run-row" + (base === r ? " base" : "")}
              onClick={() => w.go({ ...w.route, id: r.run_id })}
            >
              <span className="condition">
                <strong>
                  {r.gpu_attempt
                    ? purposeName(r.gpu_attempt) + " · "
                    : r.position + ". "}
                  {r.name}
                </strong>
                <small className="mono">{short(r.run_id)}</small>
                {c && Object.keys(c.changed).length > 0 && (
                  <span className="changes">{difference(c)}</span>
                )}
              </span>
              <span className="machine">
                {r.device.toUpperCase()} · <span className="narrow">시드 </span>
                {r.seed}
              </span>
              <span className="process">
                <Badge state={r.state} />
                {r.reason && <small>{reasonText(r.reason)}</small>}
              </span>
              <span className="collection">
                {isProbe(r) ? (
                  <small>비교 제외</small>
                ) : r.collection ? (
                  <Badge state={r.collection} />
                ) : (
                  <small>수집 전</small>
                )}
              </span>
              <span className="base-value">
                <small className="narrow">기준 값</small>
                {base && base !== r ? (
                  <>
                    {base.partial && <small>부분값</small>}
                    <b>{metric(base)}</b>
                    <small>
                      {base.evaluation.unit} · {source(base.evaluation.source)}
                    </small>
                    <code>{short(base.run_id)}</code>
                  </>
                ) : (
                  "—"
                )}
              </span>
              <span className="value">
                <small className="narrow">대상 값</small>
                {r.partial && <small>부분값</small>}
                <b>{metric(r)}</b>
                <small>
                  {r.evaluation.unit} · {source(r.evaluation.source)}
                </small>
              </span>
              <span className="delta">
                <small className="narrow">차이</small>
                {isProbe(r) ? "—" : <RowDelta base={base} r={r} c={c} />}
              </span>
              <ChevronRight />
            </button>
          );
        })}
      </div>
    </section>
  );
}

function RunList({ w }: { w: Workspace }) {
  const [limit, setLimit] = useState(16);
  const { snap, route } = w;
  const rows = useMemo(
    () => snap.batches.flatMap((b) => b.runs),
    [snap.batches],
  );
  const comparable = useMemo(() => rows.filter((r) => !isProbe(r)), [rows]);
  const lookup = useMemo(
    () => new Map(comparable.map((r) => [r.run_id, r])),
    [comparable],
  );
  const allPairs = useMemo(
    () =>
      comparable.flatMap((target) => {
        const base = lookup.get(route.baseline || target.baseline_id || "");
        return base &&
          base !== target &&
          base.state === "succeeded" &&
          target.state === "succeeded" &&
          base.project_id === target.project_id
          ? [{ base, target }]
          : [];
      }),
    [comparable, lookup, route.baseline],
  );
  const pairs = useMemo(() => allPairs.slice(0, limit), [allPairs, limit]);
  const values = useComparisons(w, pairs);
  const pinned = lookup.get(route.baseline ?? "");
  if (!rows.length) return null;
  return (
    <>
      <div className="reference-bar">
        <label>
          비교 기준
          <select
            value={route.baseline ?? ""}
            onChange={(e) =>
              w.go({ ...route, baseline: e.target.value || undefined })
            }
          >
            <option value="">각 조건에 등록한 기준</option>
            {route.baseline && !pinned && (
              <option value={route.baseline}>
                기준 실행을 찾을 수 없습니다
              </option>
            )}
            {comparable.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {description(r)} · {label(r.state)}
              </option>
            ))}
          </select>
        </label>
        <span>
          {pinned ? (
            <>
              <strong>
                {metricName(pinned.evaluation)} · {pinned.partial && "부분값 "}
                {metric(pinned)} {pinned.evaluation.unit}
              </strong>{" "}
              · {source(pinned.evaluation.source)}
            </>
          ) : (
            "모든 조건에 같은 기준을 고정할 수 있습니다."
          )}
          <small>차이 = 대상 − 기준 · 등록된 조건은 유지됩니다.</small>
        </span>
      </div>
      {allPairs.length > limit && (
        <button onClick={() => setLimit((n) => n + 16)}>
          비교값 더 불러오기 · {limit} / {allPairs.length}
        </button>
      )}
      {snap.batches.map((b) => (
        <Results
          b={b}
          key={b.batch_id}
          w={w}
          lookup={lookup}
          readings={values}
        />
      ))}
    </>
  );
}

function Pair({ w }: { w: Workspace }) {
  const comparison = w.snap.comparison!;
  const { base, target, delta } = comparison;
  const runs = w.snap.batches.flatMap((b) => b.runs).filter((r) => !isProbe(r));
  const same = base.run_id === target.run_id;
  const rows: [string, (r: Run) => string][] = [
    ["실행 ID", (r) => r.run_id],
    ["상태", (r) => label(r.state)],
    ["지표", (r) => r.evaluation.metric + " · " + source(r.evaluation.source)],
    [
      "측정값",
      (r) => (r.partial ? "부분값 " : "") + metric(r) + " " + r.evaluation.unit,
    ],
    ["장치 · 시드", (r) => r.device.toUpperCase() + " · " + r.seed],
    ["변수", (r) => literalText(r.parameters)],
    ["평가 데이터", (r) => r.evaluation.dataset + " · " + r.evaluation.split],
    ["분모", (r) => String(r.evaluation.denominator)],
    ["집계", (r) => r.evaluation.aggregation + " · " + r.evaluation.interval],
    [
      "정의",
      (r) =>
        r.evaluation.definition +
        " · " +
        (r.evaluation.direction === "lower"
          ? "낮을수록 좋음"
          : "높을수록 좋음"),
    ],
    ["코드", (r) => r.actual_revision_id || "미시작"],
  ];
  if (base.research || target.research)
    rows.push(
      ["인자", (r) => shown(r.research?.arguments)],
      [
        "실행 한도",
        (r) => (r.research ? limits(r.research, r.device === "gpu") : "없음"),
      ],
    );
  return (
    <section className="pair">
      <Title
        title="기준과 비교"
        detail="대상을 바꿔도 선택한 기준을 유지합니다."
      />
      <div className="pair-fields">
        {[base, target].map((r, i) => (
          <div key={i}>
            <label>
              {i ? "대상 실행" : "기준 실행"}
              <select
                value={r.run_id}
                onChange={(e) =>
                  w.go({
                    ...w.route,
                    baseline: i ? base.run_id : e.target.value,
                    id: i ? e.target.value : target.run_id,
                  })
                }
              >
                {runs.map((x) => (
                  <option key={x.run_id} value={x.run_id}>
                    {description(x)}
                  </option>
                ))}
              </select>
            </label>
            <small>
              {r.device.toUpperCase()} · 시드 {r.seed} ·{" "}
              {source(r.evaluation.source)} · {label(r.state)}
            </small>
          </div>
        ))}
      </div>
      <div className="metric-strip">
        {[base, target].map((r, i) => (
          <div key={i}>
            <small>
              {i ? "대상" : "기준"} · {metricName(r.evaluation)}
              {r.partial && " · 부분값"}
            </small>
            <div>
              <b>{metric(r)}</b> {r.evaluation.unit}
            </div>
          </div>
        ))}
        <div className="verdict">
          <small>차이 · 대상 − 기준</small>
          {same ? (
            <strong>같은 실행입니다. 다른 조건을 선택하세요.</strong>
          ) : delta === null ? (
            <strong>비교 불가 · {comparisonReason(comparison)}</strong>
          ) : (
            <div className={comparison.direction ?? ""}>
              <b>{signed(delta)}</b> {comparison.unit}{" "}
              {comparison.direction && <Badge state={comparison.direction} />}
            </div>
          )}
        </div>
      </div>
      {!same && (
        <div className="changes">
          <span>바꾼 조건</span>
          {difference(comparison)}
          {!Object.keys(comparison.changed).length && "기록된 차이 없음"}
        </div>
      )}
      <ControlDifferences c={comparison} />
      <div className="hypothesis">
        <span>가설 · {target.hypothesis?.statement || "등록하지 않음"}</span>
        <Badge state={comparison.hypothesis} />
        {target.hypothesis && (
          <small>
            {target.hypothesis.direction === "lower" ? "감소" : "증가"} ≥{" "}
            {target.hypothesis.threshold}
            {target.baseline_id !== base.run_id &&
              " · 등록 기준으로만 판정합니다."}
          </small>
        )}
      </div>
      <details>
        <summary>두 실행의 전체 평가 조건</summary>
        <table className="compare-table">
          <thead>
            <tr>
              <th>항목</th>
              <th>기준</th>
              <th>대상</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, value]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{value(base)}</td>
                <td>{value(target)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}

function Output({ log, w }: { log: Log; w: Workspace }) {
  const [older, set] = useState<Log>();
  const [failed, error] = useState(false);
  const current = older ?? log;
  const earlier = async () => {
    const limit = Math.min(16384, current.offset);
    try {
      const slice = await w.readExtra<Log>(
        "/runs/" +
          w.route.id +
          "/log?stream=" +
          log.stream +
          "&offset=" +
          (current.offset - limit) +
          "&limit=" +
          limit +
          "&" +
          scope(w),
      );
      if (
        slice.generation !== w.snap.generation ||
        slice.as_of_seq < w.snap.as_of_seq ||
        slice.next !== current.offset
      )
        throw new Error();
      set(slice);
      error(false);
    } catch {
      error(true);
    }
  };
  return (
    <div className="stack">
      <div className="spread">
        <b className="mono">{log.stream}</b>
        <small>
          {current.offset}–{current.next} / {log.size} B{" "}
          {current.truncated ? "· 일부만 표시" : ""}
        </small>
      </div>
      {failed && (
        <p className="error">
          로그가 바뀌었거나 읽는 데 실패했습니다. 다시 조회하세요.
        </p>
      )}
      <pre tabIndex={0} className="console" aria-label={log.stream + " 로그"}>
        {current.missing ? "수집 전" : current.text || "출력 없음"}
      </pre>
      {current.truncated && (
        <div className="actions">
          <button disabled={!current.offset} onClick={() => void earlier()}>
            이전 구간
          </button>
          <button
            onClick={() => {
              set(undefined);
              error(false);
            }}
          >
            마지막 구간
          </button>
        </div>
      )}
    </div>
  );
}

function RunView({ w }: { w: Workspace }) {
  const r = w.snap.run!;
  const tag = r.plan.gpu,
    probe = tag?.purpose === "probe";
  const verdict =
    r.probe_status === "passed"
      ? "시험 통과"
      : r.probe_status === "failed"
        ? "시험 실패"
        : r.probe_status
          ? "검증 미완료"
          : "판정 없음";
  const vram = r.resources.map((s) => runVram(s.gpu));
  const samples = vram.filter((v) => v !== null);
  const p = w.snap.project!;
  const live = p.state === "active";
  const final = [
    "succeeded",
    "failed",
    "interrupted",
    "cancelled",
    "skipped",
  ].includes(r.state);
  const retry = async () => {
    if (
      !confirm(
        "‘" +
          r.name +
          "’ 실행 조건을 확인했나요? 새 묶음과 실행 ID를 발급합니다.",
      )
    )
      return;
    const result = await w.write("/runs/" + r.run_id + "/retry", r.version, {
      plan_hash: r.plan_hash,
      project_version: p.version,
    });
    if (result) w.go({ page: "experiments", project: r.project_id });
  };
  return (
    <>
      <div className="spread links">
        <Back w={w} to={{ ...w.route, id: undefined }}>
          전체 실험
        </Back>
        <nav aria-label="실행 세부 정보" className="actions">
          {[
            ["facts", "명령"],
            ["logs", "로그"],
            ["resources", "자원"],
            ["artifacts", "산출물"],
          ].map(([id, title]) => (
            <button
              className="plain"
              key={id}
              onClick={() => {
                const section = document.getElementById(id);
                section?.focus({ preventScroll: true });
                section?.scrollIntoView({ block: "start" });
              }}
            >
              {title}
            </button>
          ))}
        </nav>
      </div>
      <section className="run-title">
        <Title title={r.name} detail={time(r.created_at)}>
          <ID value={r.run_id} name="실행" />
        </Title>
        {r.state === "unknown" && (
          <p className="alert">
            실행 또는 종료 근거를 확인하는 중입니다. 다음 실행을 보류합니다.
            PC의 근거 재검사도 슬롯을 강제로 비우지 않습니다.
          </p>
        )}
        <div className="run-outcome">
          <span>
            실행 · <Badge state={r.state} />
            {r.reason &&
              r.reason !== "exit_" + r.exit_code &&
              " · " + reasonText(r.reason)}
          </span>
          {r.exit_code !== null && <span>종료 코드 {r.exit_code}</span>}
          <span>
            {probe
              ? verdict
              : "지표 · " + (r.collection ? label(r.collection) : "수집 전")}
          </span>
        </div>
        {r.plan.research && (
          <>
            <p>{limits(r.plan.research, r.device === "gpu")}</p>
            {r.state === "held" &&
              r.device === "gpu" &&
              [
                "busy",
                "gpu_load",
                "insufficient_memory",
                "probe_error",
                "absent",
              ].includes(r.reason ?? "") && (
                <p className="alert">
                  작업자가 장치를 다시 확인합니다.{" "}
                  {sharingText[r.plan.research.sharing]} 다시 등록할 필요가
                  없습니다.
                </p>
              )}
            {r.device === "gpu" && !!r.actual?.device && (
              <>
                <p>{gpuStart(r.actual.device as Record<string, unknown>)}</p>
                {gpuWarning(r.actual.device as Record<string, unknown>) && (
                  <p className="alert" role="status">
                    시작 시 참고 ·{" "}
                    {gpuWarning(r.actual.device as Record<string, unknown>)}
                  </p>
                )}
              </>
            )}
          </>
        )}
        {!r.plan.research &&
          r.state === "held" &&
          r.device === "gpu" &&
          r.reason === "busy" && (
            <p className="alert">
              GPU 사용률이 낮아도 다른 계산 프로세스가 있으면 기다립니다.
              작업자는 계산 프로세스가 0개이고 여유 VRAM이 {r.plan.min_vram_mib}{" "}
              MiB 이상일 때만 이 실행을 배정합니다. 다시 등록할 필요가 없습니다.
            </p>
          )}
      </section>
      {r.gpu_choice && <ChoiceRecord choice={r.gpu_choice} />}
      {tag && (
        <section className="panel gpu-panel">
          <b>
            {purposeName(tag)} · {tag.ordinal}번째 시도
          </b>
          <p>
            GPU 계획 <code>{tag.gpu_plan_id}</code>
          </p>
          <p>
            실행 조합 <code>{JSON.stringify(r.plan.parameters)}</code>
          </p>
          {probe && <p>사전 시험은 성능 비교와 가설 판정에서 제외됩니다.</p>}
          <details>
            <summary>적용 계획과 단계별 검증</summary>
            <pre>
              {JSON.stringify(
                { tag, details: r.gpu_summary?.details },
                null,
                2,
              )}
            </pre>
          </details>
        </section>
      )}
      {probe ? null : w.snap.comparison ? (
        <Pair w={w} />
      ) : (
        <div className="spread alert" role="status">
          실행 기록이 바뀌어 최신 비교값을 확인하고 있습니다.
          <button onClick={w.refresh}>다시 조회</button>
        </div>
      )}
      {r.training && (
        <Training
          key={r.run_id}
          result={r.training}
          simulated={r.metrics?.source === "simulated"}
        />
      )}
      <section className="panel" id="facts" tabIndex={-1}>
        <h3>실행 기록과 명령</h3>
        <dl>
          <dt>시작</dt>
          <dd>{time(r.started_at)}</dd>
          <dt>종료</dt>
          <dd>
            {time(r.ended_at)} · 종료 코드 {r.exit_code ?? "—"}{" "}
            {r.signal && "신호 " + r.signal}
          </dd>
          <dt>지표 수집</dt>
          <dd>
            {probe
              ? "시험 · " + verdict
              : r.collection
                ? label(r.collection)
                : "확정 전"}{" "}
            {r.collection_reason && (
              <Diagnostic
                code={r.collection_reason}
                message={reasonText(r.collection_reason)}
              />
            )}
          </dd>
          <dt>의존 조건</dt>
          <dd className="mono">{r.dependency_id || "독립 실행"}</dd>
          <dt>실제 코드</dt>
          <dd className="mono">{r.actual_revision_id || "미확인"}</dd>
          {r.retry_of && (
            <>
              <dt>원래 실행</dt>
              <dd className="mono">{r.retry_of}</dd>
            </>
          )}
          {r.reason && (
            <>
              <dt>사유</dt>
              <dd>
                <Diagnostic code={r.reason} message={reasonText(r.reason)} />
              </dd>
            </>
          )}
        </dl>
        {r.history.map((h) =>
          h.drift?.length ? (
            <details key={h.version} open={h.version === r.version}>
              <summary>
                입력 차이 · {time(h.occurred_at)} · {h.drift.length}건
              </summary>
              {h.drift.map((d) => (
                <div key={d.name}>
                  <strong>{d.name}</strong>
                  <dl>
                    <dt>계획</dt>
                    <dd>{shown(d.expected)}</dd>
                    <dt>관측</dt>
                    <dd>{shown(d.observed)}</dd>
                  </dl>
                </div>
              ))}
              {r.state === "held" && (
                <p>
                  PC에서 등록한 입력을 복원하고 재검사하거나, 이 실행을 취소한
                  뒤 새 조건으로 등록하세요.
                </p>
              )}
            </details>
          ) : null,
        )}
        <pre>
          {r.plan.research
            ? JSON.stringify(r.plan.argv)
            : r.plan.argv.join(" ")}
        </pre>
        <details>
          <summary>계획과 실제 명세</summary>
          <pre>
            {JSON.stringify(
              {
                plan: r.plan,
                actual: r.actual,
                pid: r.pid,
                unit: r.unit,
                invocation: r.invocation,
                outputs: r.observations,
              },
              null,
              2,
            )}
          </pre>
        </details>
        <details>
          <summary>상태 변경 이력</summary>
          {r.history.map((h) => (
            <div key={h.version} className="spread">
              <small>
                v{h.version} · {time(h.occurred_at)}
              </small>
              <Badge state={h.state} />
              {h.reason && (
                <Diagnostic code={h.reason} message={reasonText(h.reason)} />
              )}
            </div>
          ))}
        </details>
        {live && (
          <div className="actions">
            {["held", "queued"].includes(r.state) && (
              <button
                className="warning"
                onClick={() => {
                  if (
                    confirm(
                      tag
                        ? "‘" +
                            r.name +
                            "’ 실행을 취소하면 GPU 계획 " +
                            short(tag.gpu_plan_id) +
                            "의 남은 시험과 본 실행도 중지됩니다. 중지할까요?"
                        : "아직 시작하지 않은 ‘" +
                            r.name +
                            "’ 실행을 취소할까요?",
                    )
                  )
                    void w.write("/runs/" + r.run_id + "/cancel", r.version);
                }}
              >
                {tag ? "실행 취소 및 GPU 계획 중지" : "실행 취소"}
              </button>
            )}
            {w.me.role === "admin" && ["held", "unknown"].includes(r.state) && (
              <button
                onClick={() =>
                  void w.write("/runs/" + r.run_id + "/reconcile", r.version)
                }
              >
                근거 재검사
              </button>
            )}
            {final &&
              !tag &&
              r.plan.training !== "cuda" &&
              (r.state !== "cancelled" || w.me.role === "admin") && (
                <button onClick={() => void retry()}>
                  <RotateCcw />새 ID로 재실행
                </button>
              )}
          </div>
        )}
      </section>
      <Backlinks w={w} rows={r.citations} />
      {r.actual_revision_id && (
        <button
          onClick={() =>
            w.go({
              page: "code",
              id: r.actual_revision_id!,
              project: r.project_id,
              history: w.route.history,
            })
          }
        >
          실제 코드 버전 {short(r.actual_revision_id)} 열기
        </button>
      )}
      <section className="panel" id="resources" tabIndex={-1}>
        <Title
          title="자원 사용량"
          detail={"실행 서비스 전체 · " + resourceSummary(r.resources)}
        />
        {r.gpu_summary && <GpuObservation summary={r.gpu_summary} />}
        <PressureInfo pressure={r.recent_pressure} live />
        {r.resource_error && (
          <p role="alert">
            최근 자원 기록의 형식이나 실행 ID를 확인할 수 없습니다.
          </p>
        )}
        {r.plan.research && r.device === "gpu" && (
          <h3>최근 관측 · 최대 500행</h3>
        )}
        {r.device === "gpu" && (
          <p>
            실행 VRAM ·{" "}
            {samples.length
              ? "표본 최대 " + Math.max(...samples).toFixed(1) + " MiB"
              : "결측"}{" "}
            · {samples.length}/{vram.length}개 관측
            {(r.resource_source ?? r.metrics?.source) === "simulated" &&
              " · 모의"}
          </p>
        )}
        {r.resources.length < 3 && (
          <small>
            짧은 실행이거나 표본이 부족해 중간 변화는 알 수 없습니다.
          </small>
        )}
        <div
          className="table-wrap"
          tabIndex={0}
          role="region"
          aria-label="자원 사용량 표"
        >
          <table>
            <thead>
              <tr>
                <th>시각</th>
                <th>CPU 누적</th>
                <th>메모리</th>
                <th>GPU</th>
              </tr>
            </thead>
            <tbody>
              {r.resources.map((s, i) => (
                <tr key={s.at + "-" + i}>
                  <td>{time(s.at)}</td>
                  <td>
                    {s.cpu_usec === null
                      ? "결측"
                      : (s.cpu_usec / 1e6).toFixed(3) + " s"}
                  </td>
                  <td>
                    {s.memory_bytes === null
                      ? "결측"
                      : (s.memory_bytes / 2 ** 20).toFixed(1) + " MiB"}
                  </td>
                  <td>
                    {s.gpu ? (
                      <details>
                        <summary>
                          실행{" "}
                          {vram[i] === null
                            ? "결측"
                            : vram[i]?.toFixed(1) + " MiB"}{" "}
                          · 장치 전체{" "}
                          {String(s.gpu.utilization_percent ?? "결측")}%
                        </summary>
                        <pre>{JSON.stringify(s.gpu, null, 2)}</pre>
                      </details>
                    ) : (
                      "해당 없음"
                    )}{" "}
                    {gpuWarning(s.gpu)} {s.errors.join(", ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="panel" id="logs" tabIndex={-1}>
        <h3>로그</h3>
        {w.snap.logs?.map((l) => (
          <Output w={w} log={l} key={l.stream} />
        ))}
      </section>
      <section className="panel" id="artifacts" tabIndex={-1}>
        <h3>산출물</h3>
        {!r.artifacts.length && <small>확정된 산출물이 없습니다.</small>}
        {r.artifacts.map((a) => (
          <div key={a.artifact_id} className="row">
            <div>
              <strong>{a.name}</strong>
              <small className="mono">
                {a.size} B · {a.sha256}
              </small>
            </div>
            <a
              href={
                "/api/v1/runs/" +
                r.run_id +
                "/artifacts/" +
                a.artifact_id +
                "?" +
                scope(w)
              }
              download={a.name.split("/").pop()}
            >
              <Download /> 내려받기
            </a>
          </div>
        ))}
      </section>
    </>
  );
}

export function Experiments({ w }: { w: Workspace }) {
  const p = w.snap.project!;
  const [creating, set] = useState<boolean | GPUPlan>(false);
  if (w.snap.run) return <RunView key={w.snap.run.run_id} w={w} />;
  if (creating && p.state === "active")
    return (
      <BatchEditor
        w={w}
        done={() => set(false)}
        prior={creating === true ? undefined : creating}
      />
    );
  const runs = w.snap.batches.flatMap((b) => b.runs);
  return (
    <>
      <Title
        title="실험 대기열"
        detail={"전체 " + runs.length + "건 · 이 PC에서 한 번에 1건 실행"}
      >
        {p.state === "active" && p.spec.entry && !!w.snap.revisions?.length && (
          <button className="primary" onClick={() => set(true)}>
            <Plus />새 묶음
          </button>
        )}
      </Title>
      <ProfileManager w={w} />
      <GpuPlans key={p.project_id} w={w} reopen={set} />
      {!w.snap.batches.length && (
        <Empty title="등록된 실험이 없습니다">
          {!p.spec.entry ? (
            <p>PC에서 실행 양식이 있는 프로젝트를 먼저 등록하세요.</p>
          ) : !w.snap.revisions?.length ? (
            <button onClick={() => w.go({ ...w.route, page: "code" })}>
              코드 등록하기
            </button>
          ) : (
            <p>
              <FlaskConical /> 새 묶음에서 비교할 조건을 추가하세요.
            </p>
          )}
        </Empty>
      )}
      <RunList w={w} />
    </>
  );
}
