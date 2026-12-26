import { useCallback, useState } from "react";
import { currentRead } from "./network";
import { Applied, GpuAdvisor } from "./GpuAdvisor";
import {
  finalRun,
  activeChoice,
  choicePayload,
  commonChoices,
  type BatchReview,
  type Selection,
  isProbe,
  type Policy,
} from "./gpu";
import { Check, Copy, Plus, Trash2 } from "lucide-react";
import type {
  Condition,
  DeviceKind,
  Read,
  ResearchOptions,
  Specification,
  Workspace,
} from "./types";
import { Title, short, time } from "./ui";
import {
  initialCondition,
  commandPreview,
  limits,
  literalText,
  missingArguments,
  parameterChoices,
  sharingText,
  removeCondition,
} from "./conditions";

export function ResearchScope({ spec }: { spec: Specification }) {
  const f = spec.research,
    env = spec.research_environment;
  if (!f || !env) return null;
  const inputs = Array.isArray(f.inputs) ? f.inputs : Object.keys(f.inputs);
  return (
    <>
      <dt>연구 환경</dt>
      <dd className="mono">
        {env.python} ·{" "}
        {env.versions.torch
          ? "PyTorch " + env.versions.torch
          : f.venv
            ? "가상환경"
            : "표준 라이브러리"}
      </dd>
      {typeof f.venv === "string" && (
        <>
          <dt>환경 위치</dt>
          <dd className="mono">{f.venv}</dd>
        </>
      )}
      <dt>패키지와 버전</dt>
      <dd>
        <details>
          <summary>
            {env.file_count}개 파일 · {short(env.site_hash)}
          </summary>
          <pre>{JSON.stringify(env, null, 2)}</pre>
        </details>
      </dd>
      {inputs.length > 0 && (
        <>
          <dt>외부 입력 사본</dt>
          <dd>
            {inputs.map((k) => (
              <div key={k} className="mono">
                /data/{k}
                {Array.isArray(f.inputs) ? "" : " ← " + f.inputs[k]}
              </div>
            ))}
          </dd>
        </>
      )}
      {spec.gpu_uuid && (
        <>
          <dt>GPU 기본 배정</dt>
          <dd>{sharingText[f.sharing]} AIRM은 한 번에 한 건씩 실행합니다.</dd>
        </>
      )}
    </>
  );
}

function LiteralField({
  label,
  value,
  readOnly,
  onChange,
}: {
  label: string;
  value: string;
  readOnly?: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <textarea
      className="literal-value mono"
      aria-label={label}
      rows={Math.min(6, value.split(/\r\n?|\n/).length)}
      autoCapitalize="none"
      autoCorrect="off"
      autoComplete="off"
      spellCheck={false}
      readOnly={readOnly}
      value={value}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}

function ResearchFields({
  spec,
  row,
  change,
}: {
  spec: Specification;
  row: Condition;
  change: (fields: Partial<Condition>) => void;
}) {
  const f = spec.research,
    o = row.research;
  if (!f || !o) return null;
  const update = (patch: Partial<ResearchOptions>) =>
    change({ research: { ...o, ...patch } });
  const missing = missingArguments(row);
  function amount(
    name: string,
    key: Exclude<keyof ResearchOptions, "arguments" | "exclusive">,
    min = 1,
  ) {
    return (
      <label>
        {name}
        <input
          type="number"
          step="1"
          min={min}
          max={Number.MAX_SAFE_INTEGER}
          required={min === 0}
          value={o![key] ?? ""}
          placeholder={min === 0 ? "0" : "제한 없음"}
          onChange={(e) =>
            update({
              [key]: e.target.value === "" ? null : Number(e.target.value),
            })
          }
        />
      </label>
    );
  }
  return (
    <>
      <div className="fields">
        {Object.keys(f.defaults).map((k) => (
          <label key={k}>
            {k}
            <LiteralField
              label={k}
              value={String(row.parameters[k])}
              onChange={(value) =>
                change({
                  parameters: { ...row.parameters, [k]: value },
                })
              }
            />
          </label>
        ))}
      </div>
      <details
        className="research-args"
        open={missing.length ? true : undefined}
      >
        <summary>명령 인자 · {o.arguments.length}개</summary>
        <p>
          한 칸이 인자 하나입니다. 공백과 줄바꿈도 인자에 포함됩니다. 시드는
          AIRM_SEED로 전달되며 {"{seed}"}를 인자에도 쓸 수 있습니다.
        </p>
        <div className="stack">
          {o.arguments.map((arg, j) => (
            <div className="literal-arg" key={j}>
              <LiteralField
                label={"인자 " + (j + 1)}
                readOnly={!f.editable_arguments}
                value={arg}
                onChange={(value) =>
                  update({
                    arguments: o.arguments.map((v, n) => (n === j ? value : v)),
                  })
                }
              />
              {f.editable_arguments && (
                <button
                  type="button"
                  aria-label={"인자 " + (j + 1) + " 삭제"}
                  onClick={() =>
                    update({ arguments: o.arguments.filter((_, n) => n !== j) })
                  }
                >
                  <Trash2 />
                </button>
              )}
            </div>
          ))}
          {f.editable_arguments && (
            <div className="actions">
              <button
                type="button"
                onClick={() => update({ arguments: [...o.arguments, ""] })}
              >
                <Plus />
                인자 추가
              </button>
              <button
                type="button"
                onClick={() => update({ arguments: [...f.arguments] })}
              >
                등록 인자로 복원
              </button>
            </div>
          )}
        </div>
      </details>
      {missing.length > 0 && (
        <p role="alert">
          명령 인자에 {missing.map((k) => "{" + k + "}").join(", ")}를
          포함하세요.
        </p>
      )}
      <div className="fields">
        {amount("시간 한도 (초)", "timeout_s")}
        {amount("RAM 한도 (MiB)", "memory_limit_mib")}
        {row.device === "gpu" && (
          <>
            {amount("시작 시 여유 VRAM (MiB)", "min_vram_mib", 0)}
            {amount("VRAM 한도 (MiB)", "vram_limit_mib")}
          </>
        )}
      </div>
      {row.device === "gpu" && f.sharing !== "exclusive" && (
        <label className="check">
          <input
            type="checkbox"
            checked={o.exclusive}
            onChange={(e) => update({ exclusive: e.target.checked })}
          />
          엄격한 단독 실행 · {sharingText.exclusive}
        </label>
      )}
      <small>
        한도는 비워 둘 수 있습니다. RAM은 실행 서비스 전체, VRAM은 실행 프로세스
        합계를 감시합니다. 표본 사이에는 잠시 초과할 수 있습니다.
      </small>
    </>
  );
}

export function BatchEditor({
  w,
  done,
  prior,
}: {
  w: Workspace;
  done: () => void;
  prior?: import("./gpu").GPUPlan;
}) {
  const p = w.snap.project!;
  const spec = p.spec;
  const selectors = parameterChoices(p);
  const revisions = w.snap.revisions!;
  const pair = spec.training === "cuda";
  const research = spec.research;
  const runs = w.snap.batches.flatMap((b) => b.runs).filter((r) => !isProbe(r));
  const [mode, setMode] = useState<Policy["mode"]>("recommend");
  const delegated = mode !== "recommend";
  const [title, name] = useState("");
  const [rows, set] = useState<Condition[]>(() => [
    prior
      ? {
          ...prior.requested,
          research: {
            ...initialCondition(p, prior.revision_id, 1).research!,
            ...prior.requested.research,
          },
        }
      : initialCondition(p, revisions[0].revision_id, 1),
    ...(spec.training
      ? [initialCondition(p, revisions[0].revision_id, 2)]
      : []),
  ]);
  const [rowKeys, keys] = useState(() => rows.map(() => crypto.randomUUID()));
  const [originalKey] = useState(rowKeys[0]);
  function append(row: Condition) {
    keys([...rowKeys, crypto.randomUUID()]);
    set([...rows, row]);
  }
  const [confirmed, review] = useState<number>();
  const [selected, select] = useState(new Map<Condition, Selection>());
  const [reviews, setReviews] = useState(new Map<Condition, BatchReview>());
  // Removing or changing the newest row must not revive older previews.
  const [latestReview, mark] = useState<Read>();
  const observe = useCallback(
    ({ generation, as_of_seq, server_time }: Read) => {
      mark((old) =>
        old?.generation === generation && old.as_of_seq >= as_of_seq
          ? old
          : { generation, as_of_seq, server_time },
      );
    },
    [],
  );
  const latest =
    latestReview && currentRead(latestReview, w.snap, w.snap.as_of_seq)
      ? latestReview
      : w.snap;
  const share = useCallback((row: Condition, item: BatchReview) => {
    setReviews((old) => new Map(old).set(row, item));
    return () =>
      setReviews((old) => {
        if (old.get(row) !== item) return old;
        const next = new Map(old);
        next.delete(row);
        return next;
      });
  }, []);
  const together =
    research &&
    !delegated &&
    !selected.size &&
    rows.filter((r) => r.device === "gpu").length > 1;
  const common = together
    ? commonChoices(rows, reviews, latest, p.version)
    : undefined;
  const choicesValid = rows.every((r) => {
    const choice = selected.get(r);
    return (
      !choice ||
      activeChoice(
        choice,
        p.version,
        (p.gpu_profiles ?? []).map((g) => g.profile_id),
      )
    );
  });
  const valid = !delegated && choicesValid;
  function apply(i: number, row: Condition, decision?: Selection) {
    if (
      row.device !== rows[i].device ||
      row.revision_id !== rows[i].revision_id
    )
      setMode("recommend");
    const next = rows.map((r, k) => (i === k ? row : r));
    const choices = new Map([...selected].filter(([r]) => next.includes(r)));
    if (decision) choices.set(row, decision);
    select(choices);
    set(next);
  }
  const update = (i: number, fields: Partial<Condition>) =>
    apply(i, { ...rows[i], ...fields });
  const submit = async () => {
    if (confirmed === undefined || !valid) return;
    if (
      await w.write("/projects/" + p.project_id + "/batches", confirmed, {
        title,
        scope_hash: p.scope_hash,
        conditions: rows,
        ...choicePayload(rows, selected),
      })
    )
      done();
  };
  if (confirmed !== undefined)
    return (
      <section className="panel">
        <Title
          title={title}
          detail={"제출 전 확인 · " + rows.length + "건을 한 번에 등록합니다"}
        />
        <dl>
          <ResearchScope spec={spec} />
          {spec.training_environment && (
            <>
              <dt>학습 환경</dt>
              <dd>
                PyTorch {spec.training_environment.torch} · 24단계 · 실행당 60초
                {pair ? " · VRAM 1 GiB 감시" : ""}
              </dd>
              <dt>잠금 해시</dt>
              <dd className="mono">{spec.training_environment.lock}</dd>
            </>
          )}
          <dt>입력</dt>
          <dd>
            {spec.dataset} · {spec.split}
          </dd>
          <dt>평가</dt>
          <dd>{JSON.stringify(spec.evaluation)}</dd>
          <dt>작업 폴더</dt>
          <dd>{spec.cwd}</dd>
        </dl>
        {rows.map((r, i) => (
          <div key={i} className="entry">
            <h3>
              {i + 1}. {r.name}
            </h3>
            <p>
              {r.device.toUpperCase()} · 시드 {r.seed} · 버전{" "}
              {short(r.revision_id)} ·{" "}
              {r.depends_on ? r.depends_on + "번 성공 필요" : "독립 실행"} ·
              기준 {r.baseline ?? "없음"}
            </p>
            {r.hypothesis && (
              <small>
                {r.hypothesis.statement} ·{" "}
                {r.hypothesis.direction === "lower" ? "감소" : "증가"} ≥{" "}
                {r.hypothesis.threshold}
              </small>
            )}
            {r.research && <p>{limits(r.research, r.device === "gpu")}</p>}
            {selected.has(r) && <Applied selected={selected.get(r)!} row={r} />}
            <pre>{commandPreview(p, r)}</pre>
          </div>
        ))}
        <p>
          브라우저를 닫거나 로그아웃해도 등록한 실행은 유지됩니다. 시작한 실행은
          강제로 중단할 수 없습니다.
        </p>
        {spec.training && w.busy && (
          <p role="status">등록한 학습 환경과 파일을 확인하고 있습니다.</p>
        )}
        {(!valid || confirmed !== p.version) && (
          <div className="alert">
            등록 상태가 변경되었습니다. 최신 조건을 다시 확인하세요.
          </div>
        )}
        <div className="spread">
          <button onClick={() => review(undefined)}>조건 수정</button>
          <button
            className="primary"
            disabled={!valid || confirmed !== p.version}
            onClick={() => void submit()}
          >
            <Check />
            {rows.length}건 등록
          </button>
        </div>
      </section>
    );
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid && !rows.some((r) => missingArguments(r).length))
          review(p.version);
      }}
    >
      <Title
        title="새 실험 묶음"
        detail={spec.entry + " · " + spec.dataset + " / " + spec.split}
      >
        <button type="button" onClick={done}>
          작성 취소
        </button>
      </Title>
      {prior && (
        <div className="alert">
          계획 {short(prior.gpu_plan_id)}의 원안을 불러왔습니다. 이전 시험과
          시작 권한은 이어지지 않습니다. 실행 방식을 새로 선택하세요.
        </div>
      )}
      {research && (
        <div className="panel">
          <b>연구용 실행 · {spec.entry}</b>
          <p>
            등록한 환경과 읽기 전용 입력으로 순차 실행합니다. 결과는 실행마다
            별도 폴더에 남습니다.
          </p>
          {Object.values(spec.parameters).some((options) =>
            options.some((value) => typeof value === "string"),
          ) && (
            <p>
              선택 목록에서 문자열의 바깥 따옴표는 전달되지 않습니다.{" "}
              <code>\n</code>은 줄바꿈, <code>\u0020</code>은 공백 한 칸입니다.
            </p>
          )}
          <dl>
            <ResearchScope spec={spec} />
          </dl>
        </div>
      )}
      {spec.training && (
        <p className="panel">
          <b>합성 선형 회귀 · PyTorch {spec.training_environment?.torch}</b>
          <br />
          고정 시드 17로 24단계를 학습합니다. 검증 표본 32개의 평균제곱오차를
          비교합니다.{" "}
          {pair &&
            "두 조건은 PC에서 이 묶음 ID로 실행을 허용한 뒤 유휴 GPU에서 순서대로 시작합니다. CPU 대체 실행은 없습니다."}
        </p>
      )}
      {!choicesValid && (
        <p role="alert">
          등록한 코드나 프로필이 변경되었습니다. 추천 연결을 해제한 뒤 다시
          확인하세요.
        </p>
      )}
      <label>
        묶음 이름
        <input
          required
          maxLength={100}
          value={title}
          placeholder="예: 학습률 비교"
          onChange={(e) => name(e.target.value)}
        />
      </label>
      {rows.map((r, i) => (
        <section className="panel" key={rowKeys[i]}>
          <div className="spread">
            <h3>조건 {i + 1}</h3>
            <div className="actions">
              <button
                type="button"
                onClick={() =>
                  append({ ...r, name: "조건 " + (rows.length + 1) })
                }
                disabled={
                  delegated || pair || (!research && rows.length >= 100)
                }
              >
                <Copy />
                복제
              </button>
              <button
                type="button"
                aria-label={"조건 " + (i + 1) + " 삭제"}
                disabled={pair || rows.length === 1}
                onClick={() => {
                  const next = removeCondition(rows, i);
                  keys(rowKeys.filter((_, k) => i !== k));
                  select(
                    new Map([...selected].filter(([r]) => next.includes(r))),
                  );
                  set(next);
                }}
              >
                <Trash2 />
              </button>
            </div>
          </div>
          <div className="fields">
            <label>
              조건 이름
              <input
                required
                value={r.name}
                maxLength={100}
                onChange={(e) => update(i, { name: e.target.value })}
              />
            </label>
            <label>
              시드
              <input
                type={research ? "text" : "number"}
                inputMode={research ? "numeric" : undefined}
                pattern={research ? "-?[0-9]+" : undefined}
                required
                min={research ? undefined : "0"}
                max={research ? undefined : "4294967295"}
                readOnly={!!spec.training}
                value={r.seed}
                onChange={(e) => {
                  const v = e.target.value;
                  update(i, {
                    seed:
                      research &&
                      (!Number.isSafeInteger(Number(v)) ||
                        String(Number(v)) !== v)
                        ? v
                        : Number(v),
                  });
                }}
              />
            </label>
            <label>
              코드 버전
              <select
                disabled={pair && i !== 0}
                value={r.revision_id}
                onChange={(e) =>
                  pair
                    ? set(
                        rows.map((row) => ({
                          ...row,
                          revision_id: e.target.value,
                        })),
                      )
                    : update(i, { revision_id: e.target.value })
                }
              >
                {revisions.map((v) => (
                  <option key={v.revision_id} value={v.revision_id}>
                    {short(v.revision_id)} · {time(v.created_at)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              장치
              <select
                disabled={!!spec.training}
                value={r.device}
                onChange={(e) =>
                  update(i, { device: e.target.value as DeviceKind })
                }
              >
                {!pair && <option value="cpu">CPU</option>}
                {spec.gpu_uuid && (
                  <option value="gpu" disabled={!pair && !research}>
                    {research
                      ? "GPU · 연구용"
                      : pair
                        ? "GPU · CUDA 13.2"
                        : "GPU · 일반 실행 미검증"}
                  </option>
                )}
              </select>
            </label>
            {selectors.map(({ key: k, options, values }) => (
              <label key={k}>
                {k}
                <select
                  disabled={pair}
                  aria-label={k}
                  value={values[options.indexOf(r.parameters[k])]}
                  onChange={(e) => {
                    const selected = options[e.currentTarget.selectedIndex];
                    if (selected === undefined) return;
                    update(i, {
                      ...(spec.training &&
                      r.name === "학습률 " + r.parameters.lr
                        ? { name: "학습률 " + selected }
                        : {}),
                      parameters: { ...r.parameters, [k]: selected },
                    });
                  }}
                >
                  {options.map((option, index) => (
                    <option key={values[index]} value={values[index]}>
                      {typeof option === "number"
                        ? p.arguments[k][index]
                        : literalText(option)}
                    </option>
                  ))}
                </select>
              </label>
            ))}
            <label>
              비교 기준
              <select
                disabled={pair}
                value={r.baseline ?? ""}
                onChange={(e) => {
                  const x = e.target.value;
                  update(i, {
                    baseline: x.length === 32 ? x : x ? Number(x) : null,
                    hypothesis: null,
                  });
                }}
              >
                <option value="">없음</option>
                {rows.map((other, j) => (
                  <option key={j} value={j + 1} disabled={delegated}>
                    {j + 1}번 · {other.name}
                  </option>
                ))}
                {runs.map((other) => (
                  <option
                    key={other.run_id}
                    value={other.run_id}
                    disabled={delegated && !finalRun(other)}
                  >
                    {other.name} · {short(other.run_id)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              실행 의존성
              <select
                disabled={pair}
                value={r.depends_on ?? ""}
                onChange={(e) =>
                  update(i, { depends_on: Number(e.target.value) || null })
                }
              >
                <option value="">독립 실행</option>
                {rows.slice(0, i).map((other, j) => (
                  <option key={j} value={j + 1} disabled={delegated}>
                    {j + 1}번 · {other.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <ResearchFields
            spec={spec}
            row={r}
            change={(fields) => update(i, fields)}
          />
          {r.device === "gpu" && research && (
            <GpuAdvisor
              key={r.revision_id}
              w={w}
              row={r}
              selected={selected.get(r)}
              share={together ? share : undefined}
              observe={observe}
              floor={latest.as_of_seq}
              mode={mode}
              changeMode={setMode}
              prior={
                prior &&
                prior.revision_id === r.revision_id &&
                rowKeys[i] === originalKey
                  ? prior
                  : undefined
              }
              single={rows.length === 1}
              done={done}
              apply={(row, decision) => apply(i, row, decision)}
            />
          )}
          {r.device === "gpu" && !research && (
            <div className="alert">
              확인된 장치와 실행 범위가 없거나 GPU가 사용 중이면 배정을
              보류합니다.
            </div>
          )}
          {r.baseline && r.baseline !== i + 1 && (
            <label>
              <input
                type="checkbox"
                checked={!!r.hypothesis}
                onChange={(e) =>
                  update(i, {
                    hypothesis: e.target.checked
                      ? {
                          statement: "",
                          threshold: 0,
                          direction: spec.evaluation.direction as
                            "lower" | "higher",
                        }
                      : null,
                  })
                }
              />
              가설 판정 기준 기록
            </label>
          )}
          {r.hypothesis && (
            <div className="fields">
              <label>
                가설
                <input
                  required
                  value={r.hypothesis.statement}
                  onChange={(e) =>
                    update(i, {
                      hypothesis: {
                        ...r.hypothesis!,
                        statement: e.target.value,
                      },
                    })
                  }
                />
              </label>
              <label>
                예상 방향
                <select
                  value={r.hypothesis.direction}
                  onChange={(e) =>
                    update(i, {
                      hypothesis: {
                        ...r.hypothesis!,
                        direction: e.target.value as "higher" | "lower",
                      },
                    })
                  }
                >
                  <option value="lower">감소</option>
                  <option value="higher">증가</option>
                </select>
              </label>
              <label>
                최소 변화량
                <input
                  type="number"
                  min="0"
                  step="any"
                  required
                  value={r.hypothesis.threshold}
                  onChange={(e) =>
                    update(i, {
                      hypothesis: {
                        ...r.hypothesis!,
                        threshold: Number(e.target.value),
                      },
                    })
                  }
                />
              </label>
            </div>
          )}
        </section>
      ))}
      {together && (
        <section className="panel stack" aria-label="GPU 조건 공통 조합">
          <h3>GPU 조건 공통 조합</h3>
          {!common ? (
            <p>
              각 GPU 조건의 추천을 계산하면 함께 허용한 조합을 확인할 수
              있습니다.
            </p>
          ) : !common.length ? (
            <p>
              공통으로 허용된 조합이 없습니다. 조건별 잠금과 예산을 확인하세요.
            </p>
          ) : (
            <>
              <p>
                전체 GPU 조건의 마이크로배치와 누적 횟수를 맞춥니다. 그 밖의
                설정은 각 조건에 유지됩니다. 다음 화면에서 차이와 명령을 확인한
                뒤 등록하세요.
              </p>
              {common.map((option) => (
                <div className="spread" key={option.pair.join("×")}>
                  <small>
                    {option.unanimous
                      ? "모든 조건에서 추천"
                      : "모든 조건에서 허용"}
                  </small>
                  <button
                    type="button"
                    disabled={
                      w.busy || rows.some((r) => missingArguments(r).length > 0)
                    }
                    onClick={(e) => {
                      if (
                        w.busy ||
                        document.hidden ||
                        !navigator.onLine ||
                        !e.currentTarget.form?.reportValidity()
                      )
                        return;
                      select(option.selected);
                      set(option.rows);
                      review(p.version);
                    }}
                  >
                    {option.pair.join(" × ")}로 맞추고 명령 확인
                  </button>
                </div>
              ))}
            </>
          )}
        </section>
      )}
      {delegated && (
        <div className="alert">
          GPU 계획을 작성하고 있습니다. 실험 등록은 초안을 수락한 뒤에
          시작됩니다.
          <button type="button" onClick={() => setMode("recommend")}>
            계획 작성 취소
          </button>
        </div>
      )}
      <div className="spread">
        <button
          type="button"
          onClick={() =>
            append(
              initialCondition(p, revisions[0].revision_id, rows.length + 1),
            )
          }
          disabled={delegated || pair || (!research && rows.length >= 100)}
        >
          <Plus />
          조건 추가
        </button>
        <button
          className="primary"
          type="submit"
          disabled={!valid || rows.some((r) => missingArguments(r).length > 0)}
        >
          순서와 명령 확인
        </button>
      </div>
    </form>
  );
}
